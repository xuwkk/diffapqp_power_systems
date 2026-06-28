"""
NOTE: this script is for testing the (pred_ed_cost - true_ed_cost) ** 2 loss

Test differentiable optimization layers: compare cvxpylayers and diffapqp for
- operational costs
- cosine similarity between the gradients

This script also makes sure the dfl training is correct

1. We rescale the cost by the dfl_loss_scale so that the optimization in the forward pass is stable
2. for cvxpylayers, the optimal ed cost is computed by the recompute_ed_cost function, which is the actual cost
3. for diffapqp, the optimal value is returned directly by the value layer, which is rescaled by the dfl_loss_scale

NOTE: the forward pass time of diffapqp of its first call is much longer as this is the first time to construct the CVXPY problem
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from lao.utils import get_default_solver_args
from time import perf_counter

from run_abl import prepare_experiment
from utils.accuracy_training import load_forecaster_checkpoint
from utils.optimization_layers import TorchGridConstants, build_ed_cvxpylayers, build_value_diffapqp
from utils.reporting import (
    print_key_values,
    print_run_config,
    print_section,
)
from utils.train_utils import (move_batch_to_device, ResourceUsageSampler, 
                            cpu_stats_from_sampler, memory_stats_from_sampler)
from utils.optimization_layers import recompute_ed_cost


def cosine_similarity(grad1: torch.Tensor, grad2: torch.Tensor) -> float:
    if grad1.shape != grad2.shape:
        raise ValueError(f"Gradient shape mismatch: {tuple(grad1.shape)} vs {tuple(grad2.shape)}")
    if grad1.ndim < 2:
        raise ValueError(f"Expected batched gradients with shape (batch, ...), got {tuple(grad1.shape)}")
    grad1_flat = grad1.reshape(grad1.shape[0], -1)
    grad2_flat = grad2.reshape(grad2.shape[0], -1)
    sample_cossim = torch.nn.functional.cosine_similarity(grad1_flat, grad2_flat, dim=1)
    return sample_cossim.mean().item()


def masked_cosine_similarity(grad1: torch.Tensor, grad2: torch.Tensor, mask: torch.Tensor) -> float:
    if grad1.shape != grad2.shape or grad1.shape != mask.shape:
        raise ValueError("Gradient and mask shapes must match")
    if not torch.any(mask):
        return float("nan")
    return torch.nn.functional.cosine_similarity(grad1[mask].reshape(1, -1), grad2[mask].reshape(1, -1)).item()


def run_cvxpylayers(ed_layer, constants,
                    load_pred_base, solar_pred_base, wind_pred_base, 
                    load_true, solar_true, wind_true, 
                    solver_args_cvxpylayers):
    
    # compute the true ed cost
    with torch.no_grad():
        (pg_ed_true, pg_ls_true, pg_solarc_true, 
        pg_windc_true, pg_pf_true, pg_es_true) = ed_layer(load_true, solar_true, wind_true, solver_args=solver_args_cvxpylayers)
        ed_cost_true = recompute_ed_cost(
            constants,
            pg_ed_true, pg_ls_true, pg_solarc_true, pg_windc_true, pg_es_true,
        )
        
    with ResourceUsageSampler() as resource_sampler:
        start_time = perf_counter()
        load_pred_cvx = load_pred_base.clone().requires_grad_(True)
        solar_pred_cvx = solar_pred_base.clone().requires_grad_(True)
        wind_pred_cvx = wind_pred_base.clone().requires_grad_(True)
        # cvxpylayers do not accept dictionary inputs
        (pg_ed, pg_ls, pg_solarc, 
        pg_windc, pg_pf, pg_es) = ed_layer(load_pred_cvx, solar_pred_cvx, wind_pred_cvx, solver_args=solver_args_cvxpylayers)
        ed_cost = recompute_ed_cost(
                constants,
                pg_ed, pg_ls, pg_solarc, pg_windc, pg_es,
            )
    
        forward_pass_time = perf_counter() - start_time
        
        loss_cvxpylayers = torch.mean((ed_cost - ed_cost_true) ** 2)
        
        start_time = perf_counter()
        loss_cvxpylayers.backward()
        backward_pass_time = perf_counter() - start_time
        
        load_grad_cvxpylayers = load_pred_cvx.grad.detach().clone()
        solar_grad_cvxpylayers = solar_pred_cvx.grad.detach().clone()
        wind_grad_cvxpylayers = wind_pred_cvx.grad.detach().clone()
    
    cpu_stats = cpu_stats_from_sampler(resource_sampler)
    memory_stats = memory_stats_from_sampler(resource_sampler)
    
    return (loss_cvxpylayers, load_grad_cvxpylayers, solar_grad_cvxpylayers, wind_grad_cvxpylayers, forward_pass_time, backward_pass_time, 
            cpu_stats, memory_stats)


def run_diffapqp(value_diffapqp,
                load_pred_base, solar_pred_base, wind_pred_base, 
                load_true, solar_true, wind_true, args, solver_args_diffapqp
                ):
    
    # compute the true optimal value
    with torch.no_grad():
        optimal_value_true, *_ = value_diffapqp(
            {
                "load_forecast": load_true,
                "solar_forecast": solar_true,
                "wind_forecast": wind_true,
            },
            solver=args.solver,
            solver_args=solver_args_diffapqp,
        )
    
    load_pred_diff = load_pred_base.clone().requires_grad_(True)
    solar_pred_diff = solar_pred_base.clone().requires_grad_(True)
    wind_pred_diff = wind_pred_base.clone().requires_grad_(True)
    
    # diffapqp: the grammer is different from cvxpylayers
    # - pass the input as dictionary
    
    with ResourceUsageSampler() as resource_sampler:
    
        start_time = perf_counter()
        optimal_value, *_ = value_diffapqp(
            {
                "load_forecast": load_pred_diff,
                "solar_forecast": solar_pred_diff,
                "wind_forecast": wind_pred_diff,
            },
            solver=args.solver,
            solver_args=solver_args_diffapqp,
        )
        forward_pass_time = perf_counter() - start_time
        
        loss_diffapqp = torch.mean((optimal_value * args.dfl_loss_scale - optimal_value_true * args.dfl_loss_scale) ** 2)
        
        start_time = perf_counter()
        loss_diffapqp.backward()
        backward_pass_time = perf_counter() - start_time
        
        load_grad_diffapqp = load_pred_diff.grad.detach().clone()
        solar_grad_diffapqp = solar_pred_diff.grad.detach().clone()
        wind_grad_diffapqp = wind_pred_diff.grad.detach().clone()
        
    cpu_stats = cpu_stats_from_sampler(resource_sampler)
    memory_stats = memory_stats_from_sampler(resource_sampler)
    
    return (loss_diffapqp, load_grad_diffapqp, solar_grad_diffapqp, wind_grad_diffapqp, forward_pass_time, backward_pass_time, 
            cpu_stats, memory_stats)

def main() -> None:
    
    """
    Training arguments
    """
    
    # new arguments
    parser = argparse.ArgumentParser(description="Run decision-focused fine-tuning from an accuracy-trained forecaster.")
    parser.add_argument("--config", default="config/118bus/118_bus_exp.yaml", type=str)
    parser.add_argument("--device", default="cpu", type=str)
    parser.add_argument("--solver", default="Clarabel", type=str, choices=["Clarabel", "SCS"])
    parser.add_argument("--dfl-mode", default="closed-loop", choices=["closed-loop", "counterfactual"])
    
    cli_args = parser.parse_args()
    
    with open(cli_args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    config["config"] = cli_args.config
    config["device"] = cli_args.device
    config["solver"] = cli_args.solver
    config["dfl_mode"] = cli_args.dfl_mode
    
    best_abl_run_id = f"{config['hidden_dim']}_{config['num_layers']}_{config['lr']}_{config['batch_size']}"
    config["output_dir"] = Path(config["output_dir"]) / f"{best_abl_run_id}"  # all the dfl results will be saved here
    config["abl_checkpoint_path"] = config["output_dir"] / "forecaster_abl.pt"
    
    args = argparse.Namespace(**config)
    
    torch.manual_seed(args.random_seed)
    
    print_section("Compare CVXPYLayers and DiffAPQP")
    print_run_config(
        args,
        include_dfl=True,
    )
    
    data, model, _, loaders = prepare_experiment(args)
    _ = load_forecaster_checkpoint(args.abl_checkpoint_path, model)
    print_key_values(
        "Loaded",
        [
            ("best ABL forecaster checkpoint", args.abl_checkpoint_path),
        ],
    )
    
    # construct cvxpylayers
    ed_layer, _ = build_ed_cvxpylayers(data.grid, args.T, objective_scale=args.dfl_loss_scale)
    
    # construct diffapqp
    value_diffapqp = build_value_diffapqp(
        data.grid, args.T, objective_scale=args.dfl_loss_scale, max_n_cores=args.dfl_batch_size
    )
    
    # the same solver args for both cvxpylayers and diffapqp
    solver_args_diffapqp = get_default_solver_args(args.solver)
    solver_args_cvxpylayers = get_default_solver_args(args.solver)
    solver_args_cvxpylayers["solve_method"] = args.solver
    constants = TorchGridConstants(data.grid)  # cost constants per p.u.
    
    print_key_values(
        "Layers",
        [
            ("solver", args.solver),
            ("diffapqp solver arguments", solver_args_diffapqp),
            ("cvxpylayers solver arguments", solver_args_cvxpylayers),
            ("baseMVA", data.grid.baseMVA),
        ],
    )
    
    # only run one random batch of data
    # Keep layer comparison on CPU: cvxpylayers/diffcp internally convert to numpy.
    opt_device = torch.device("cpu")
    model.eval()
    for batch in loaders.daily_train:
        batch = move_batch_to_device(batch, torch.device(args.device))
        
        # forward pass the forecaster
        load_pred_norm, solar_pred_norm, wind_pred_norm = model(batch["context"])
        
        # construct the input for the optimization
        (load_pred_mw_opt, 
        solar_pred_mw_opt, 
        wind_pred_mw_opt) = data.daily_dataset.denormalize_forecasts(
            load_pred_norm,
            solar_pred_norm,
            wind_pred_norm,
        )
        
        # pass the mw forecasts to the ED
        # Build detached leaf tensors so layer-input gradients are populated.
        load_pred_base = (load_pred_mw_opt / data.grid.baseMVA).detach().to(opt_device)
        solar_pred_base = (solar_pred_mw_opt / data.grid.baseMVA).detach().to(opt_device)
        wind_pred_base = (wind_pred_mw_opt / data.grid.baseMVA).detach().to(opt_device)
        load_true = (batch["load"] / data.grid.baseMVA).detach().to(opt_device)
        solar_true = (batch["solar"] / data.grid.baseMVA).detach().to(opt_device)
        wind_true = (batch["wind"] / data.grid.baseMVA).detach().to(opt_device)
        
        
        """
        CVXPYLayers
        """
        print_section("Running for CVXPYLayers...")
        (loss_cvxpylayers, 
         load_grad_cvxpylayers, 
         solar_grad_cvxpylayers, 
         wind_grad_cvxpylayers, 
         forward_pass_time_cvxpylayers, 
         backward_pass_time_cvxpylayers,
         cpu_stats_cvxpylayers, memory_stats_cvxpylayers) = run_cvxpylayers(
            ed_layer,
            constants,
            load_pred_base,
            solar_pred_base,
            wind_pred_base,
            load_true,
            solar_true,
            wind_true,
            solver_args_cvxpylayers,
        )
        
        # DiffAPQP lazily prepares batch-sized CVXPY problem copies on the
        # first forward call. This first call can include extra canonicalization
        # / get_problem_data time; later DiffAPQP forward timings are more
        # representative of repeated training use.
        
        """
        DiffAPQP
        """
        print_section("Running for DiffAPQP...")
        (loss_diffapqp, 
        load_grad_diffapqp, 
        solar_grad_diffapqp, 
        wind_grad_diffapqp, 
        forward_pass_time_diffapqp, 
        backward_pass_time_diffapqp,
        cpu_stats_diffapqp, memory_stats_diffapqp) = run_diffapqp(
            value_diffapqp,
            load_pred_base, solar_pred_base, wind_pred_base, 
            load_true, solar_true, wind_true, args, solver_args_diffapqp
        )
        
        break
    
    print_key_values(
            "Counterfactual ED value loss",
            [
                ("CVXPYLayers", loss_cvxpylayers.item()),
                ("DiffAPQP", loss_diffapqp.item()),
            ],
        )
    print_key_values(
            "Timing",
            [
                ("CVXPYLayers forward pass time", forward_pass_time_cvxpylayers),
                ("CVXPYLayers backward pass time", backward_pass_time_cvxpylayers),
                ("DiffAPQP forward pass time", forward_pass_time_diffapqp),
                ("DiffAPQP backward pass time", backward_pass_time_diffapqp),
            ],
        )
    print_key_values(
        "CPU stats",
        [
            ("CVXPYLayers", cpu_stats_cvxpylayers),
            ("DiffAPQP", cpu_stats_diffapqp),
        ],
    )
    print_key_values(
        "Memory stats",
        [
            ("CVXPYLayers", memory_stats_cvxpylayers),
            ("DiffAPQP", memory_stats_diffapqp),
        ],
    )
    
    cossim_load = cosine_similarity(load_grad_cvxpylayers, load_grad_diffapqp)
    cossim_solar = cosine_similarity(solar_grad_cvxpylayers, solar_grad_diffapqp)
    cossim_wind = cosine_similarity(wind_grad_cvxpylayers, wind_grad_diffapqp)
    
    solar_positive = solar_pred_base > 0    
    wind_positive = wind_pred_base > 0
    cossim_wind_positive = masked_cosine_similarity(wind_grad_cvxpylayers, wind_grad_diffapqp, wind_positive)
    cossim_solar_positive = masked_cosine_similarity(solar_grad_cvxpylayers, solar_grad_diffapqp, solar_positive)
    
    print_key_values(
        "Cosine similarity",
        [
            ("Load", cossim_load),
            ("Solar", cossim_solar),
            ("Wind", cossim_wind),
            ("Solar positive", cossim_solar_positive),
            ("Wind positive", cossim_wind_positive),
        ],
    )
    
if __name__ == "__main__":
    main()
    
    
