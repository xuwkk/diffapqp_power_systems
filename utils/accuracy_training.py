"""Accuracy-only forecaster training, evaluation, and checkpoint helpers."""

from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from utils.forecast_data import ContextWindowDataset
from utils.forecast_model import ContextForecastNet
from utils.train_utils import AccuracyMetrics, move_batch_to_device, TimeMetrics
from time import time


def forward_pass(
    model: ContextForecastNet,
    batch: dict[str, torch.Tensor],
    time_metrics: TimeMetrics,
    accuracy_metrics: AccuracyMetrics,
    mw_accuracy_metrics: AccuracyMetrics,
    dataset: ContextWindowDataset,
    *,
    with_backward: bool = False,
) -> None:
    
    start_time = time()
    load_pred_norm, solar_pred_norm, wind_pred_norm = model(batch["context"])
    forward_pass_nn_time = time() - start_time

    # Training uses the raw normalized outputs, avoiding clamp-induced zero
    # gradients. These metrics therefore describe the outputs used by the loss.
    start_time = time()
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
        with_backward=with_backward,
    )
    backward_pass_time = time() - start_time

    # MW metrics describe physically usable forecasts, so negative MW values
    # are clamped by denormalize_forecasts. Detaching keeps reporting separate
    # from the training graph.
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
    
    time_metrics.update(forward_pass_nn_time, 0.0, backward_pass_time )

def append_trajectory(
    trajectory_all_epochs: dict[str, list[float]],
    time_metrics: TimeMetrics,
    accuracy_metrics: AccuracyMetrics,
    mw_accuracy_metrics: AccuracyMetrics,
) -> None:
    
    trajectory_all_epochs["forward_pass_nn_time"].append(time_metrics.forward_pass_nn_time)
    trajectory_all_epochs["backward_pass_time"].append(time_metrics.backward_pass_time)
    
    trajectory_all_epochs["load_mw_mse"].append(mw_accuracy_metrics.load_mse)
    trajectory_all_epochs["solar_mw_mse"].append(mw_accuracy_metrics.solar_mse)
    trajectory_all_epochs["wind_mw_mse"].append(mw_accuracy_metrics.wind_mse)
    trajectory_all_epochs["all_mw_mse"].append(mw_accuracy_metrics.all_mse)
    
    trajectory_all_epochs["load_nor_mse"].append(accuracy_metrics.load_mse)
    trajectory_all_epochs["solar_nor_mse"].append(accuracy_metrics.solar_mse)
    trajectory_all_epochs["wind_nor_mse"].append(accuracy_metrics.wind_mse)
    trajectory_all_epochs["all_nor_mse"].append(accuracy_metrics.all_mse)
    

def fit_accuracy_model(
    model: ContextForecastNet,
    dataset: ContextWindowDataset,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    epochs: int,
    early_stop_patience: int | None = None,
) -> tuple[dict[str, list[float]], dict[str, list[float]], dict[str, list[float]], int, int, dict[str, torch.Tensor], float]:
    
    best_val_norm_mse = float("inf")                      # watched metric for early stopping
    best_epoch = 0
    best_state_dict = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    stopped_epoch = epochs
    
    # Metrics to record all the training trajectory for all epochs
    trajectory_all_epochs = {
        # time
        "forward_pass_nn_time": [],
        "backward_pass_time": [],
        # mse
        "load_mw_mse": [],
        "solar_mw_mse": [],
        "wind_mw_mse": [],
        "all_mw_mse": [],
        "load_nor_mse": [],
        "solar_nor_mse": [],
        "wind_nor_mse": [],
        "all_nor_mse": [],
    }

    train_trajectory_all_epochs = copy.deepcopy(trajectory_all_epochs)    
    val_trajectory_all_epochs = copy.deepcopy(trajectory_all_epochs)
    test_trajectory_all_epochs = copy.deepcopy(trajectory_all_epochs)

    device = next(model.parameters()).device
    
    for epoch in range(epochs):
        
        train_time_metrics = TimeMetrics()
        train_accuracy_metrics = AccuracyMetrics()      # for both mse and mape
        train_mw_accuracy_metrics = AccuracyMetrics()
        val_time_metrics = TimeMetrics()
        val_accuracy_metrics = AccuracyMetrics()
        val_mw_accuracy_metrics = AccuracyMetrics()

        model.train()
        for batch in train_loader:
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad()

            forward_pass(
                model,
                batch,
                train_time_metrics,
                train_accuracy_metrics,
                train_mw_accuracy_metrics,
                dataset,
                with_backward=True,  # for backward pass based on the normalized norm MSE loss
            )
            optimizer.step()

        model.eval()
        for batch in val_loader:
            batch = move_batch_to_device(batch, device)
            with torch.no_grad():
                forward_pass(
                    model,
                    batch,
                    val_time_metrics,
                    val_accuracy_metrics,
                    val_mw_accuracy_metrics,
                    dataset,
                )

        train_accuracy_metrics.average()
        train_mw_accuracy_metrics.average()
        
        val_accuracy_metrics.average()
        val_mw_accuracy_metrics.average()
        
        # update the trajectory for the current epoch
        append_trajectory(train_trajectory_all_epochs, train_time_metrics, train_accuracy_metrics, train_mw_accuracy_metrics)
        append_trajectory(val_trajectory_all_epochs, val_time_metrics, val_accuracy_metrics, val_mw_accuracy_metrics)

        val_norm_mse = float(val_accuracy_metrics.all_mse)

        if val_norm_mse < best_val_norm_mse:
            best_epoch = epoch + 1
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
            best_val_norm_mse = val_norm_mse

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
        print(f"Val Accuracy: all_mse={val_accuracy_metrics.all_mse:.6f}, all_mape={val_accuracy_metrics.all_mape:.6f}")
        print(f"Val MW Accuracy: all_mse={val_mw_accuracy_metrics.all_mse:.6f}, all_mape={val_mw_accuracy_metrics.all_mape:.6f}")
        print(f"Train Time: {train_time_metrics.forward_pass_nn_time}, {train_time_metrics.backward_pass_time}")
        print(f"Val Time: {val_time_metrics.forward_pass_nn_time}, {val_time_metrics.backward_pass_time}")
        print("-" * 100)
    
    # Test the best model
    model.load_state_dict(best_state_dict)
    
    test_time_metrics = TimeMetrics()
    test_accuracy_metrics = AccuracyMetrics()
    test_mw_accuracy_metrics = AccuracyMetrics()
    
    model.eval()
    for batch in test_loader:
        batch = move_batch_to_device(batch, device)
        with torch.no_grad():
            forward_pass(
                model,
                batch,
                test_time_metrics,
                test_accuracy_metrics,
                test_mw_accuracy_metrics,
                dataset,
            )
    
    test_accuracy_metrics.average()
    test_mw_accuracy_metrics.average()
    
    append_trajectory(test_trajectory_all_epochs, test_time_metrics, test_accuracy_metrics, test_mw_accuracy_metrics)

    return (
        train_trajectory_all_epochs,
        val_trajectory_all_epochs,
        test_trajectory_all_epochs,
        best_epoch,
        stopped_epoch,
        best_state_dict,
        best_val_norm_mse,
    )


def load_forecaster_checkpoint(
    path: Path,
    model: ContextForecastNet,
) -> dict[str, object]:
    # Trusted local checkpoints include argparse/path metadata; PyTorch 2.6+
    # defaults to weights_only=True, which rejects those objects.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = (
        checkpoint.get("forecaster_state_dict", checkpoint.get("model_state_dict"))
        if isinstance(checkpoint, dict)
        else None
    )
    if state_dict is None:
        raise KeyError(f"No forecaster_state_dict found in {path}")
    model.load_state_dict(state_dict)
    return checkpoint
