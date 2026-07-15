"""Decision-focused training loops built around ED/RD differentiable layers."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from utils.forecast_data import ContextWindowDataset
from utils.forecast_model import ContextForecastNet
from utils.optimization_layers import TorchGridConstants, recompute_rd_cost, recompute_ed_cost

import copy
from tqdm import tqdm
from utils.train_utils import (AccuracyMetrics, move_batch_to_device, TimeMetrics, 
                            DecisionMetrics, DecisionMetricsCounterfactual, 
                            ResourceUsageSampler, 
                            ResourceMetrics,
                            cpu_stats_from_sampler,
                            memory_stats_from_sampler
                            )

from time import time


def backward_through_opt_and_model(
    loss: torch.Tensor,
    forecast_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    sample_start_hour_index = None, # for storing the gradients through the opt layer(s)
    grad_metrics = None,
) -> tuple[float, float]:
    # First differentiate the optimization/value loss with respect to the
    # forecast inputs; then propagate those forecast gradients through the NN.
    start_time = time()
    forecast_grads = torch.autograd.grad(
        loss,
        forecast_tensors,
        retain_graph=True,
        allow_unused=True,
    )
    backward_pass_opt_time = time() - start_time
    
    if grad_metrics is not None and sample_start_hour_index is not None:
        indices = sample_start_hour_index.detach().cpu().tolist()
        load_grad, solar_grad, wind_grad = forecast_grads

        for row, idx in enumerate(indices):
            grad_metrics["load_grad"][int(idx)] = load_grad[row].detach().cpu()
            grad_metrics["solar_grad"][int(idx)] = solar_grad[row].detach().cpu()
            grad_metrics["wind_grad"][int(idx)] = wind_grad[row].detach().cpu()

    safe_forecast_grads = tuple(
        torch.zeros_like(forecast) if grad is None else grad
        for forecast, grad in zip(forecast_tensors, forecast_grads)
    )

    start_time = time()
    # propagates those gradients backward through the NN
    torch.autograd.backward(forecast_tensors, safe_forecast_grads)
    backward_pass_nn_time = time() - start_time

    return backward_pass_opt_time, backward_pass_nn_time


def pre_opt_forward_pass(
    model, batch, accuracy_metrics, mw_accuracy_metrics, dataset
):
    # forward pass the forecaster
    load_pred_norm, solar_pred_norm, wind_pred_norm = model(batch["context"])
    
    
    # Training uses the raw normalized outputs, avoiding clamp-induced zero
    # gradients. These metrics therefore describe the outputs used by the loss.
    accuracy_metrics.update(
        predicted_dict={
            "load": load_pred_norm,
            "solar": solar_pred_norm,
            "wind": wind_pred_norm,
        },
        true_dict={
            "load": batch["load_normalized"],
            "solar": batch["solar_normalized"],
            "wind": batch["wind_normalized"],
        },
        mape_ignore_threshold=1e-6,
        with_backward=False,
    )
    
    # Keep a differentiable MW forecast path for ED/RD loss.
    load_pred_mw_opt, solar_pred_mw_opt, wind_pred_mw_opt = dataset.denormalize_forecasts(
        load_pred_norm,
        solar_pred_norm,
        wind_pred_norm,
    )
    # Metrics should stay detached from the optimization graph.
    load_pred_mw, solar_pred_mw, wind_pred_mw = dataset.denormalize_forecasts(
        load_pred_norm.detach(),
        solar_pred_norm.detach(),
        wind_pred_norm.detach(),
    )

    mw_accuracy_metrics.update(
        predicted_dict={
            "load": load_pred_mw,
            "solar": solar_pred_mw,
            "wind": wind_pred_mw,
        },
        true_dict={
            "load": batch["load"],
            "solar": batch["solar"],
            "wind": batch["wind"],
        },
        mape_ignore_threshold=1e-3,
    )
    
    return load_pred_mw_opt, solar_pred_mw_opt, wind_pred_mw_opt
    

def forward_pass_cvxpylayers(
    model: ContextForecastNet,
    batch: dict[str, torch.Tensor],
    time_metrics: TimeMetrics,
    accuracy_metrics: AccuracyMetrics,
    mw_accuracy_metrics: AccuracyMetrics,
    decision_metrics: DecisionMetrics,              # closed-loop or counterfactual mode
    dataset: ContextWindowDataset,
    constants: TorchGridConstants,                  # cost constants per p.u.
    ed_layer,                                 
    rd_layer,
    solver_args_value: dict[str, object],      
    dfl_loss_scale: float,
    base_mva: float,
    dfl_mode: str = "closed-loop",                  # choose from "closed-loop", "counterfactual"
    with_backward: bool = False,
    true_ed_cost_list: list[float] = None,          # ! The sequence must be in the same order as the batch
    # The following are never used for cvxpylayers
    value_layer = None,
    diffapqp_extra_forward_args: dict[str, object] = None, # include backward pass mode and args
    gradient_metrics = None,
):
    
    # Forward pass for cvxpylayers with both closed-loop and counterfactual mode
    # return the complete trajectory for all epochs
    
    if dfl_mode == "counterfactual":
        assert true_ed_cost_list is not None, "true_ed_cost_list must be provided for counterfactual mode"
        assert len(true_ed_cost_list) == batch["sample_start_hour_index"].shape[0], "true_ed_cost_list must have the same length as the batch"
    
    """
    Pre-optimization forward pass
    """
    
    # foreward pass the forecaster
    start_time = time()
    load_pred_mw_opt, solar_pred_mw_opt, wind_pred_mw_opt = pre_opt_forward_pass(
        model, batch, accuracy_metrics, mw_accuracy_metrics, dataset
    )
    forward_pass_nn_time = time() - start_time
    
    # pass the mw forecasts to the ED
    load_pred = load_pred_mw_opt / base_mva  # into p.u.
    solar_pred = solar_pred_mw_opt / base_mva
    wind_pred = wind_pred_mw_opt / base_mva

    """
    Optimization forward pass
    """
    start_time = time()
    # cvxpylayers do not accept dictionary inputs
    (pg_ed, pg_ls, pg_solarc, 
    pg_windc, pg_pf, pg_es) = ed_layer(load_pred, solar_pred, wind_pred, 
                                    solver_args=solver_args_value)
    
    # RD sees the actual realized powers and the ED dispatch induced by forecasts.
    if dfl_mode == "closed-loop":
        delta_pg_rd, delta_pg_up_rd, delta_pg_down_rd, rd_ls_rd, rd_solarc_rd, rd_windc_rd, _, rd_es_rd = rd_layer(
            batch["load"] / base_mva,
            batch["solar"] / base_mva,
            batch["wind"] / base_mva,
            pg_ed,
            solver_args=solver_args_value,
        )
        # this is the actual RD cost
        rd_cost = recompute_rd_cost(
            constants,
            pg_ed, delta_pg_rd, delta_pg_up_rd, delta_pg_down_rd,
            rd_ls_rd, rd_solarc_rd, rd_windc_rd, rd_es_rd,
        )
    elif dfl_mode == "counterfactual":
        # this is the actual ED cost
        ed_cost = recompute_ed_cost(
            constants,
            pg_ed, pg_ls, pg_solarc, pg_windc, pg_es,
        )
        true_cost_tensor = torch.as_tensor(true_ed_cost_list, dtype=ed_cost.dtype, device=ed_cost.device)
    forward_pass_opt_time = time() - start_time
    
    """
    Backward pass
    """
    # Decision-cost construction above is counted as forward time; backward time
    # starts at the metric update because that is where cost.backward() happens.
    start_time = time()
    # everything passed here is not scaled
    if dfl_mode == "closed-loop":
        loss = decision_metrics.update(rd_cost, with_backward=False, dfl_loss_scale=dfl_loss_scale)
    elif dfl_mode == "counterfactual":
        loss = decision_metrics.update(ed_cost, true_cost=true_cost_tensor, with_backward=False, 
                                       dfl_loss_scale=dfl_loss_scale)
    if with_backward:
        backward_pass_opt_time, backward_pass_nn_time = backward_through_opt_and_model(
            loss,
            (load_pred, solar_pred, wind_pred),
            sample_start_hour_index=batch["sample_start_hour_index"],
            grad_metrics=gradient_metrics,
        )
    else:
        backward_pass_opt_time = 0.0
        backward_pass_nn_time = 0.0
    backward_pass_time = time() - start_time
    
    time_metrics.update(
        forward_pass_nn_time,
        forward_pass_opt_time,
        backward_pass_time if with_backward else 0.0,
        backward_pass_opt_time if with_backward else 0.0,
        backward_pass_nn_time if with_backward else 0.0,
    )
    
    
def forward_pass_diffapqp(
    model: ContextForecastNet,
    batch: dict[str, torch.Tensor],
    time_metrics: TimeMetrics,
    accuracy_metrics: AccuracyMetrics,
    mw_accuracy_metrics: AccuracyMetrics,
    decision_metrics: DecisionMetrics,
    dataset: ContextWindowDataset,
    constants: TorchGridConstants,            # cost constants per p.u.
    ed_layer,                                 
    rd_layer,
    solver_args_value: dict[str, object],     # 
    dfl_loss_scale: float,
    base_mva: float,
    dfl_mode: str = "closed-loop",    # choose from "closed-loop", "counterfactual"
    with_backward: bool = False,
    true_ed_cost_list: list[float] = None,          # ! The sequence must be in the same order as the batch
    value_layer = None,
    diffapqp_extra_forward_args: dict[str, object] = None, # include backward pass mode and args
    gradient_metrics = None,  # store the gradients through the opt layers
) -> None:
    diffapqp_extra_forward_args = diffapqp_extra_forward_args or {}
    common_diffapqp_args = {
        key: diffapqp_extra_forward_args[key]
        for key in ("warm_start", "update")
        if key in diffapqp_extra_forward_args
    }
    solution_diffapqp_args = {
        key: diffapqp_extra_forward_args[key]
        for key in ("reduced_kkt", "mode", "mode_args")
        if key in diffapqp_extra_forward_args
    }
    solution_diffapqp_args.update(common_diffapqp_args)
    
    if dfl_mode == "counterfactual":
        assert true_ed_cost_list is not None, "true_ed_cost_list must be provided for counterfactual mode"
        assert len(true_ed_cost_list) == batch["sample_start_hour_index"].shape[0], "true_ed_cost_list must have the same length as the batch"
        
    if dfl_mode == "counterfactual":
        assert value_layer is not None, "value_layer must be provided for counterfactual mode"
    
    # forward pass for decision focused training
    # return the complete trajectory for all epochs
    
    """
    Pre-optimization forward pass
    """
    start_time = time()
    load_pred_mw_opt, solar_pred_mw_opt, wind_pred_mw_opt = pre_opt_forward_pass(
        model, batch, accuracy_metrics, mw_accuracy_metrics, dataset
    )
    forward_pass_nn_time = time() - start_time
    
    # pass the mw forecasts to the ED
    load_pred = load_pred_mw_opt / base_mva  # into p.u.
    solar_pred = solar_pred_mw_opt / base_mva
    wind_pred = wind_pred_mw_opt / base_mva
    
    # diffapqp accepts dictionary inputs
    solver = str(solver_args_value.get("solver", "Clarabel"))
    solver_args = {k: v for k, v in solver_args_value.items() if k != "solver"}
    
    """
    Optimization forward pass
    """
    start_time = time()
    if dfl_mode == "closed-loop":
        
        # ED layer
        ed_result_dict, *_ = ed_layer(
            {
                "load_forecast": load_pred,
                "solar_forecast": solar_pred,
                "wind_forecast": wind_pred,
            },
            idx_list = batch["sample_start_hour_index"].tolist(),  # ! to allow warm start from previous runs
            solver = solver,
            solver_args = solver_args,
            **solution_diffapqp_args
        )
        pg_ed = ed_result_dict["pg"]
        
        # RD layer
        rd_result_dict, *_ = rd_layer(
            {
                "load": batch["load"] / base_mva,
                "solar": batch["solar"] / base_mva,
                "wind": batch["wind"] / base_mva,
                "pg": pg_ed,
            },
            idx_list = batch["sample_start_hour_index"].tolist(), 
            solver = solver,
            solver_args = solver_args,
            **solution_diffapqp_args
        )
        delta_pg_rd = rd_result_dict["delta_pg"]
        delta_pg_up_rd = rd_result_dict["delta_pg_up"]
        delta_pg_down_rd = rd_result_dict["delta_pg_down"]
        rd_ls_rd = rd_result_dict["ls"]
        rd_solarc_rd = rd_result_dict["solarc"]
        rd_windc_rd = rd_result_dict["windc"]
        rd_es_rd = rd_result_dict["es"]

    elif dfl_mode == "counterfactual":
        # value layer
        optimal_value, *_ = value_layer(
            {
                "load_forecast": load_pred,
                "solar_forecast": solar_pred,
                "wind_forecast": wind_pred,
            },
            idx_list = batch["sample_start_hour_index"].tolist(),  # ! to allow warm start from previous runs
            solver = solver,
            solver_args = solver_args,
            **common_diffapqp_args
        )
        
    else:
        raise ValueError(f"Invalid dfl_mode: {dfl_mode}")

    if dfl_mode == "closed-loop":
        # not scaled
        rd_cost = recompute_rd_cost(
            constants,
            pg_ed, delta_pg_rd, delta_pg_up_rd, delta_pg_down_rd,
            rd_ls_rd, rd_solarc_rd, rd_windc_rd, rd_es_rd,
        )
    elif dfl_mode == "counterfactual":
        true_cost_tensor = torch.as_tensor(true_ed_cost_list, dtype=optimal_value.dtype, device=optimal_value.device)
        
        # the value layer output is scaled; we unscale it
        unscaled_optimal_value = optimal_value * dfl_loss_scale
    forward_pass_opt_time = time() - start_time
    
    """
    Backward pass
    """
    # Decision-cost construction above is counted as forward time; backward time
    # starts at the metric update because that is where cost.backward() happens.
    start_time = time()
    if dfl_mode == "closed-loop":
        loss = decision_metrics.update(rd_cost, with_backward=False, dfl_loss_scale=dfl_loss_scale)
    elif dfl_mode == "counterfactual":
        loss = decision_metrics.update(unscaled_optimal_value, true_cost=true_cost_tensor, with_backward=False, 
                                       dfl_loss_scale=dfl_loss_scale)
    if with_backward:
        backward_pass_opt_time, backward_pass_nn_time = backward_through_opt_and_model(
            loss,
            (load_pred, solar_pred, wind_pred),
            sample_start_hour_index=batch["sample_start_hour_index"],
            grad_metrics=gradient_metrics,
        )
    else:
        backward_pass_opt_time = 0.0
        backward_pass_nn_time = 0.0
    
    backward_pass_time = time() - start_time
    
    time_metrics.update(
        forward_pass_nn_time,
        forward_pass_opt_time,
        backward_pass_time if with_backward else 0.0,
        backward_pass_opt_time if with_backward else 0.0,
        backward_pass_nn_time if with_backward else 0.0,
    )

def append_trajectory(
    trajectory_all_epochs: dict[str, list[float]],
    time_metrics: TimeMetrics,
    accuracy_metrics: AccuracyMetrics,
    mw_accuracy_metrics: AccuracyMetrics,
    decision_metrics: DecisionMetrics,
    resource_metrics: ResourceMetrics,
) -> None:
    
    trajectory_all_epochs["forward_pass_nn_time"].append(time_metrics.forward_pass_nn_time)
    trajectory_all_epochs["forward_pass_opt_time"].append(time_metrics.forward_pass_opt_time)
    trajectory_all_epochs["backward_pass_opt_time"].append(time_metrics.backward_pass_opt_time)
    trajectory_all_epochs["backward_pass_nn_time"].append(time_metrics.backward_pass_nn_time)
    trajectory_all_epochs["backward_pass_time"].append(time_metrics.backward_pass_time)
    
    trajectory_all_epochs["load_mw_mse"].append(mw_accuracy_metrics.load_mse)
    trajectory_all_epochs["solar_mw_mse"].append(mw_accuracy_metrics.solar_mse)
    trajectory_all_epochs["wind_mw_mse"].append(mw_accuracy_metrics.wind_mse)
    trajectory_all_epochs["all_mw_mse"].append(mw_accuracy_metrics.all_mse)
    
    trajectory_all_epochs["load_nor_mse"].append(accuracy_metrics.load_mse)
    trajectory_all_epochs["solar_nor_mse"].append(accuracy_metrics.solar_mse)
    trajectory_all_epochs["wind_nor_mse"].append(accuracy_metrics.wind_mse)
    trajectory_all_epochs["all_nor_mse"].append(accuracy_metrics.all_mse)
    
    trajectory_all_epochs["cost"].append(decision_metrics.cost)
    
    trajectory_all_epochs["cpu_mean_percent"].append(resource_metrics.cpu_mean_percent)
    trajectory_all_epochs["cpu_peak_percent"].append(resource_metrics.cpu_peak_percent)
    trajectory_all_epochs["effective_cores_mean"].append(resource_metrics.effective_cores_mean)
    trajectory_all_epochs["effective_cores_peak"].append(resource_metrics.effective_cores_peak)
    trajectory_all_epochs["system_memory_baseline_mb"].append(resource_metrics.system_memory_baseline_mb)
    trajectory_all_epochs["system_memory_mean_mb"].append(resource_metrics.system_memory_mean_mb)
    trajectory_all_epochs["system_memory_peak_mb"].append(resource_metrics.system_memory_peak_mb)
    trajectory_all_epochs["system_memory_mean_delta_mb"].append(resource_metrics.system_memory_mean_delta_mb)
    trajectory_all_epochs["system_memory_peak_delta_mb"].append(resource_metrics.system_memory_peak_delta_mb)

def fit_decision_model(
    model: ContextForecastNet,
    dataset: ContextWindowDataset,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    dfl_mode: str = "closed-loop",
    layer_type: str = "cvxpylayers",
    *,
    epochs: int,
    early_stop_patience: int | None = None,
    base_mva: float,                            # convert the p.u. cost into MW cost
    constants: TorchGridConstants,              # cost constants per p.u.
    solver_args_value: dict[str, object],       # solver arguments for the ED and RD layers
    dfl_loss_scale: float,                      # rescale the final operation loss
    ed_layer = None,
    rd_layer = None,
    value_layer = None,
    true_ed_cost_dict: dict[int, float] = None,        # store the true ED cost for counterfactual mode
    diffapqp_extra_forward_args: dict[str, object] = None,
) -> tuple[dict[str, list[float]], dict[str, list[float]], dict[str, list[float]], int, int, dict[str, torch.Tensor], float]:
    
    best_val_cost = float("inf")                      # watched metric for early stopping
    best_epoch = 0
    best_state_dict = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    stopped_epoch = epochs
    
    # check the layer type and dfl mode
    if layer_type == "diffapqp" and dfl_mode == "counterfactual":
        assert value_layer is not None, "value_layer must be provided for counterfactual mode"
    if layer_type == "diffapqp" and dfl_mode == "closed-loop":
        assert ed_layer is not None, "ed_layer must be provided for closed-loop mode"
        assert rd_layer is not None, "rd_layer must be provided for closed-loop mode"
    if layer_type == "cvxpylayers" and dfl_mode == "closed-loop":
        assert ed_layer is not None, "ed_layer must be provided for closed-loop mode"
        assert rd_layer is not None, "rd_layer must be provided for closed-loop mode"
    if layer_type == "cvxpylayers" and dfl_mode == "counterfactual":
        assert ed_layer is not None, "ed_layer must be provided for counterfactual mode"
    if dfl_mode == "counterfactual":
        assert true_ed_cost_dict is not None, "true_ed_cost_dict must be provided for counterfactual mode"
    
    # Metrics to record all the trajectories for all epochs
    trajectory_all_epochs = {
        # time
        "forward_pass_nn_time": [], "forward_pass_opt_time": [],
        "backward_pass_opt_time": [], "backward_pass_nn_time": [], "backward_pass_time": [],
        # mse
        "load_mw_mse": [], "solar_mw_mse": [], "wind_mw_mse": [], "all_mw_mse": [], 
        "load_nor_mse": [], "solar_nor_mse": [], "wind_nor_mse": [], "all_nor_mse": [],
        # cost
        "cost": [], # this might be the cost mse for counterfactual mode
        # resource usage
        # effective_cores_mean and system_memory_peak_delta_mb are prefered
        "cpu_mean_percent": [], "cpu_peak_percent": [], "effective_cores_mean": [], "effective_cores_peak": [],
        "system_memory_baseline_mb": [], "system_memory_mean_mb": [], "system_memory_peak_mb": [],
        "system_memory_mean_delta_mb": [], "system_memory_peak_delta_mb": []
    }
    
    train_trajectory_all_epochs = copy.deepcopy(trajectory_all_epochs)    
    val_trajectory_all_epochs = copy.deepcopy(trajectory_all_epochs)
    test_trajectory_all_epochs = copy.deepcopy(trajectory_all_epochs)
    
    gradient_metrics_epoch_1 = {
                "load_grad": {}, 
                "solar_grad": {}, 
                "wind_grad": {}, 
            }

    device = next(model.parameters()).device
    for epoch in range(epochs):
        
        train_accuracy_metrics = AccuracyMetrics()      # for both mse and mape
        train_mw_accuracy_metrics = AccuracyMetrics()
        val_accuracy_metrics = AccuracyMetrics()
        val_mw_accuracy_metrics = AccuracyMetrics()
        if dfl_mode == "counterfactual":
            train_decision_metrics = DecisionMetricsCounterfactual()
            val_decision_metrics = DecisionMetricsCounterfactual()
        else:
            train_decision_metrics = DecisionMetrics()
            val_decision_metrics = DecisionMetrics()
        
        train_time_metrics = TimeMetrics()
        val_time_metrics = TimeMetrics()
        
        train_resource_metrics = ResourceMetrics()
        val_resource_metrics = ResourceMetrics()
            
        if epoch == 0:
            is_train = False # we do an evaluation round for the first epoch to test the AbL model
            model.eval()
        else:
            is_train = True
            model.train()
        
        if layer_type == "diffapqp":
            forward_pass_fn = forward_pass_diffapqp
        elif layer_type == "cvxpylayers":
            forward_pass_fn = forward_pass_cvxpylayers
        else:
            raise ValueError(f"Invalid layer type: {layer_type}")
            
        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} train", leave=False):
            batch = move_batch_to_device(batch, device)
            
            if dfl_mode == "counterfactual":
                # ! make sure the true_ed_cost_list is in the same order as the batch
                indices = batch["sample_start_hour_index"].detach().cpu().tolist()
                true_ed_cost_list = [true_ed_cost_dict[i] for i in indices]
            else:
                true_ed_cost_list = None
            
            optimizer.zero_grad()
            
            with ResourceUsageSampler() as resource_sampler:
                forward_pass_fn(
                    model,
                    batch,
                    train_time_metrics,
                    train_accuracy_metrics,
                    train_mw_accuracy_metrics,
                    train_decision_metrics,
                    dataset,
                    constants,
                    ed_layer,
                    rd_layer,
                    solver_args_value,
                    dfl_loss_scale,
                    base_mva,
                    dfl_mode=dfl_mode,
                    with_backward=is_train,  # for backward pass based on the normalized norm MSE loss
                    true_ed_cost_list=true_ed_cost_list,
                    diffapqp_extra_forward_args=diffapqp_extra_forward_args,
                    value_layer=value_layer,
                    gradient_metrics=gradient_metrics_epoch_1 if epoch == 1 else None,
                )
                if is_train:
                    optimizer.step()
            
            train_cpu_stats = cpu_stats_from_sampler(resource_sampler)
            train_memory_stats = memory_stats_from_sampler(resource_sampler)
            train_resource_metrics.update(train_cpu_stats, train_memory_stats)
            
        model.eval()
        for batch in tqdm(val_loader, desc=f"Epoch {epoch + 1}/{epochs} val", leave=False):
            batch = move_batch_to_device(batch, device)
            if dfl_mode == "counterfactual":
                # ! make sure the true_ed_cost_list is in the same order as the batch
                indices = batch["sample_start_hour_index"].detach().cpu().tolist()
                true_ed_cost_list = [true_ed_cost_dict[i] for i in indices]
            else:
                true_ed_cost_list = None
            with torch.no_grad():
                
                with ResourceUsageSampler() as resource_sampler:
                    forward_pass_fn(
                        model,
                        batch,
                        val_time_metrics,
                        val_accuracy_metrics,
                        val_mw_accuracy_metrics,
                        val_decision_metrics,
                        dataset,
                        constants,
                        ed_layer,
                        rd_layer,
                        solver_args_value,
                        dfl_loss_scale,
                        base_mva,
                        dfl_mode=dfl_mode,
                        with_backward=False,
                        true_ed_cost_list=true_ed_cost_list,
                        value_layer=value_layer,
                        diffapqp_extra_forward_args=diffapqp_extra_forward_args
                    )
                val_cpu_stats = cpu_stats_from_sampler(resource_sampler)
                val_memory_stats = memory_stats_from_sampler(resource_sampler)
                val_resource_metrics.update(val_cpu_stats, val_memory_stats)

        train_accuracy_metrics.average()
        train_mw_accuracy_metrics.average()
        train_decision_metrics.average()
        train_resource_metrics.average()
        
        val_accuracy_metrics.average()
        val_mw_accuracy_metrics.average()
        val_decision_metrics.average()
        val_resource_metrics.average()

        val_cost = float(val_decision_metrics.cost)

        # update the trajectory for the current epoch
        append_trajectory(
            train_trajectory_all_epochs,
            train_time_metrics,
            train_accuracy_metrics,
            train_mw_accuracy_metrics,
            train_decision_metrics,
            train_resource_metrics,
        )
        append_trajectory(
            val_trajectory_all_epochs,
            val_time_metrics,
            val_accuracy_metrics,
            val_mw_accuracy_metrics,
            val_decision_metrics,
            val_resource_metrics,
        )

        if val_cost < best_val_cost:
            best_epoch = epoch + 1
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
            best_val_cost = val_cost

        else:
            epochs_without_improvement += 1
            if (
                early_stop_patience is not None
                and epochs_without_improvement >= early_stop_patience
            ):
                stopped_epoch = epoch + 1
                break
        
        # print the epoch results
        print(f"Epoch {epoch + 1}/{epochs}:")
        print(f"Train Accuracy: all_mse={train_accuracy_metrics.all_mse:.6f}, all_mape={train_accuracy_metrics.all_mape:.6f}")
        print(f"Train MW Accuracy: all_mse={train_mw_accuracy_metrics.all_mse:.6f}, all_mape={train_mw_accuracy_metrics.all_mape:.6f}")
        print(f"Train Cost: {train_decision_metrics.cost}")
        print(f"Val Accuracy: all_mse={val_accuracy_metrics.all_mse:.6f}, all_mape={val_accuracy_metrics.all_mape:.6f}")
        print(f"Val MW Accuracy: all_mse={val_mw_accuracy_metrics.all_mse:.6f}, all_mape={val_mw_accuracy_metrics.all_mape:.6f}")
        print(f"Val Cost: {val_decision_metrics.cost}")
        print(
            "Train Time: "
            f"{train_time_metrics.forward_pass_nn_time}, "
            f"{train_time_metrics.forward_pass_opt_time}, "
            f"{train_time_metrics.backward_pass_opt_time}, "
            f"{train_time_metrics.backward_pass_nn_time}, "
        )
        print(
            "Val Time: "
            f"{val_time_metrics.forward_pass_nn_time}, "
            f"{val_time_metrics.forward_pass_opt_time}, "
            f"{val_time_metrics.backward_pass_opt_time}, "  # should be 0
            f"{val_time_metrics.backward_pass_nn_time}, "   # should be 0
        )
        print("-" * 100)
    
    # Test the best model
    model.load_state_dict(best_state_dict)
    
    test_accuracy_metrics = AccuracyMetrics()
    test_mw_accuracy_metrics = AccuracyMetrics()
    if dfl_mode == "counterfactual":
        test_decision_metrics = DecisionMetricsCounterfactual()
    else:
        test_decision_metrics = DecisionMetrics()
    test_time_metrics = TimeMetrics()
    
    test_resource_metrics = ResourceMetrics()
    
    model.eval()
    for batch in tqdm(test_loader, desc="Test", leave=False):
        batch = move_batch_to_device(batch, device)
        if dfl_mode == "counterfactual":
            # ! make sure the true_ed_cost_list is in the same order as the batch
            indices = batch["sample_start_hour_index"].detach().cpu().tolist()
            true_ed_cost_list = [true_ed_cost_dict[i] for i in indices]
        else:
            true_ed_cost_list = None
        with torch.no_grad():
            with ResourceUsageSampler() as resource_sampler:
                forward_pass_fn(
                    model,
                    batch,
                    test_time_metrics,
                    test_accuracy_metrics,
                    test_mw_accuracy_metrics,
                    test_decision_metrics,
                    dataset,
                    constants,
                    ed_layer,
                    rd_layer,
                    solver_args_value,
                    dfl_loss_scale,
                    base_mva,
                    dfl_mode=dfl_mode,
                    with_backward=False,
                    true_ed_cost_list=true_ed_cost_list,
                    value_layer=value_layer,
                    diffapqp_extra_forward_args=diffapqp_extra_forward_args
                )
        test_cpu_stats = cpu_stats_from_sampler(resource_sampler)
        test_memory_stats = memory_stats_from_sampler(resource_sampler)
        test_resource_metrics.update(test_cpu_stats, test_memory_stats)

    test_accuracy_metrics.average()
    test_mw_accuracy_metrics.average()
    test_decision_metrics.average()
    test_resource_metrics.average()
    
    append_trajectory(
        test_trajectory_all_epochs,
        test_time_metrics,
        test_accuracy_metrics,
        test_mw_accuracy_metrics,
        test_decision_metrics,
        test_resource_metrics,
    )
    
    return (
        train_trajectory_all_epochs,
        val_trajectory_all_epochs,
        test_trajectory_all_epochs,
        best_epoch,
        stopped_epoch,
        best_state_dict,
        best_val_cost,
        gradient_metrics_epoch_1,
    )
