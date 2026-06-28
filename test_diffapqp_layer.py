"""
Test differentiable optimization layers: compare cvxpylayers and diffapqp for
- operational costs
- cosine similarity between the gradients

This script also makes sure the dfl training is correct

1. We rescale the cost by the dfl_loss_scale so that the optimization in the forward pass is stable
2. The final cost is computed by the recompute_rd_cost function, which is the actual cost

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
from utils.optimization_layers import TorchGridConstants, build_ed_cvxpylayers, build_rd_cvxpylayers
from utils.optimization_layers import build_ed_diffapqp, build_rd_diffapqp
from utils.reporting import (
    print_key_values,
    print_run_config,
    print_section,
)
from utils.train_utils import (move_batch_to_device, ResourceUsageSampler, 
                            cpu_stats_from_sampler, memory_stats_from_sampler)
from utils.optimization_layers import recompute_rd_cost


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


def run_cvxpylayers(ed_layer, rd_layer, constants,
                    load_pred_base, solar_pred_base, wind_pred_base, 
                    load_true, solar_true, wind_true, 
                    solver_args_cvxpylayers):
    
    start_time = perf_counter()
    load_pred_cvx = load_pred_base.clone().requires_grad_(True)
    solar_pred_cvx = solar_pred_base.clone().requires_grad_(True)
    wind_pred_cvx = wind_pred_base.clone().requires_grad_(True)
    # cvxpylayers do not accept dictionary inputs
    pg, *_ = ed_layer(load_pred_cvx, solar_pred_cvx, wind_pred_cvx, solver_args=solver_args_cvxpylayers)
    # RD sees the actual realized powers and the ED dispatch induced by forecasts.
    delta_pg, delta_pg_up, delta_pg_down, rd_ls, rd_solarc, rd_windc, _, rd_es = rd_layer(
        load_true,
        solar_true,
        wind_true,
        pg,
        solver_args=solver_args_cvxpylayers,
    )
    
    # ! the input is in p.u. abnd the output is the actual cost
    rd_cost_cvxpylayers = recompute_rd_cost(
        constants,
        pg, 
        delta_pg, 
        delta_pg_up, 
        delta_pg_down,
        rd_ls, rd_solarc, rd_windc, rd_es,
    )
    
    loss_cvxpylayers = rd_cost_cvxpylayers.mean()
    forward_pass_time = perf_counter() - start_time
    
    start_time = perf_counter()
    loss_cvxpylayers.backward()
    backward_pass_time = perf_counter() - start_time
    
    load_grad_cvxpylayers = load_pred_cvx.grad.detach().clone()
    solar_grad_cvxpylayers = solar_pred_cvx.grad.detach().clone()
    wind_grad_cvxpylayers = wind_pred_cvx.grad.detach().clone()
    
    return loss_cvxpylayers, load_grad_cvxpylayers, solar_grad_cvxpylayers, wind_grad_cvxpylayers, forward_pass_time, backward_pass_time
    


def run_diffapqp(ed_diffapqp, rd_diffapqp, constants,
                load_pred_base, solar_pred_base, wind_pred_base, 
                load_true, solar_true, wind_true, args, solver_args_diffapqp,
                reduced_kkt, mode, mode_args=None,
                ):
    
    load_pred_diff = load_pred_base.clone().requires_grad_(True)
    solar_pred_diff = solar_pred_base.clone().requires_grad_(True)
    wind_pred_diff = wind_pred_base.clone().requires_grad_(True)
    
    # diffapqp: the grammer is different from cvxpylayers
    # - pass the input as dictionary
    
    start_time = perf_counter()
    ed_diffapqp_dict, *_ = ed_diffapqp(
        {
            "load_forecast": load_pred_diff,
            "solar_forecast": solar_pred_diff,
            "wind_forecast": wind_pred_diff,
        },
        solver=args.solver,
        solver_args=solver_args_diffapqp,
        reduced_kkt=reduced_kkt,
        mode=mode,
        mode_args=mode_args or {})
    
    pg_diffapqp = ed_diffapqp_dict["pg"]
    
    rd_diffapqp_dict, *_ = rd_diffapqp(
        {
            "load": load_true,
            "solar": solar_true,
            "wind": wind_true,
            "pg": pg_diffapqp,
        },
        solver=args.solver,
        solver_args=solver_args_diffapqp,
        reduced_kkt=reduced_kkt,
        mode=mode,
        mode_args=mode_args or {})
    
    delta_pg_diffapqp = rd_diffapqp_dict["delta_pg"]
    delta_pg_up_diffapqp = rd_diffapqp_dict["delta_pg_up"]
    delta_pg_down_diffapqp = rd_diffapqp_dict["delta_pg_down"]
    rd_ls_diffapqp = rd_diffapqp_dict["ls"]
    rd_solarc_diffapqp = rd_diffapqp_dict["solarc"]
    rd_windc_diffapqp = rd_diffapqp_dict["windc"]
    rd_es_diffapqp = rd_diffapqp_dict["es"]
    
    rd_cost_diffapqp = recompute_rd_cost(
        constants,
        pg_diffapqp, 
        delta_pg_diffapqp, 
        delta_pg_up_diffapqp, 
        delta_pg_down_diffapqp,
        rd_ls_diffapqp, rd_solarc_diffapqp, rd_windc_diffapqp, rd_es_diffapqp,
    )
    
    loss_diffapqp = rd_cost_diffapqp.mean()
    forward_pass_time = perf_counter() - start_time
    
    start_time = perf_counter()
    loss_diffapqp.backward()
    backward_pass_time = perf_counter() - start_time
    
    load_grad_diffapqp = load_pred_diff.grad.detach().clone()
    solar_grad_diffapqp = solar_pred_diff.grad.detach().clone()
    wind_grad_diffapqp = wind_pred_diff.grad.detach().clone()
    
    return loss_diffapqp, load_grad_diffapqp, solar_grad_diffapqp, wind_grad_diffapqp, forward_pass_time, backward_pass_time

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
    rd_layer, _ = build_rd_cvxpylayers(data.grid, args.T, objective_scale=args.dfl_loss_scale)
    
    # construct diffapqp
    ed_diffapqp = build_ed_diffapqp(
        data.grid, args.T, objective_scale=args.dfl_loss_scale, max_n_cores=args.dfl_batch_size
    )
    rd_diffapqp = build_rd_diffapqp(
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
        
        with ResourceUsageSampler() as resource_sampler:
            (loss_cvxpylayers, 
            load_grad_cvxpylayers, 
            solar_grad_cvxpylayers, 
            wind_grad_cvxpylayers, 
            forward_pass_time_cvxpylayers, 
            backward_pass_time_cvxpylayers) = run_cvxpylayers(
                ed_layer,
                rd_layer,
                constants,
                load_pred_base,
                solar_pred_base,
                wind_pred_base,
                load_true,
                solar_true,
                wind_true,
                solver_args_cvxpylayers,
            )
        
        cpu_cvxpylayers = cpu_stats_from_sampler(resource_sampler)
        memory_cvxpylayers = memory_stats_from_sampler(resource_sampler)
        
        # DiffAPQP lazily prepares batch-sized CVXPY problem copies on the
        # first forward call. This first call can include extra canonicalization
        # / get_problem_data time; later DiffAPQP forward timings are more
        # representative of repeated training use.
        
        """
        DiffAPQP without reduced_kkt and mode = None (default) which is lsqr
        """
        print_section("Running for DiffAPQP (lsqr, no reduced_kkt)...")
        
        with ResourceUsageSampler() as resource_sampler:
            (loss_diffapqp_lsqr_noreduced_kkt, 
            load_grad_diffapqp_lsqr_noreduced_kkt, 
            solar_grad_diffapqp_lsqr_noreduced_kkt, 
            wind_grad_diffapqp_lsqr_noreduced_kkt, 
            forward_pass_time_diffapqp_lsqr_noreduced_kkt, 
            backward_pass_time_diffapqp_lsqr_noreduced_kkt) = run_diffapqp(
                ed_diffapqp, rd_diffapqp, constants,
                load_pred_base, solar_pred_base, wind_pred_base, 
                load_true, solar_true, wind_true, args, solver_args_diffapqp,
                reduced_kkt=False, mode="lsqr",
                mode_args={"atol": 1e-6, "btol": 1e-6, "iter_lim": 5000, "show": False},  # ! the iteration time here is essential
            )
        
        cpu_diffapqp_lsqr_noreduced_kkt = cpu_stats_from_sampler(resource_sampler)
        memory_diffapqp_lsqr_noreduced_kkt = memory_stats_from_sampler(resource_sampler)
        
        """
        DiffAPQP without reduced_kkt and mode = 'lsqr' and limited iteration number
        """
        print_section("Running for DiffAPQP (lsqr, no reduced_kkt, limited iteration number)...")
        (loss_diffapqp_lsqr_noreduced_kkt_limited, 
        load_grad_diffapqp_lsqr_noreduced_kkt_limited, 
        solar_grad_diffapqp_lsqr_noreduced_kkt_limited, 
        wind_grad_diffapqp_lsqr_noreduced_kkt_limited, 
        forward_pass_time_diffapqp_lsqr_noreduced_kkt_limited, 
        backward_pass_time_diffapqp_lsqr_noreduced_kkt_limited) = run_diffapqp(
            ed_diffapqp, rd_diffapqp, constants,
            load_pred_base, solar_pred_base, wind_pred_base, 
            load_true, solar_true, wind_true, args, solver_args_diffapqp,
            reduced_kkt=False, mode="lsqr", mode_args={"atol": 1e-6, "btol": 1e-6, "iter_lim": 2000, "show": False},
        )
        
        """
        DiffAPQP without reduced_kkt and mode = "spsolve
        """
        print_section("Running for DiffAPQP (spsolve, no reduced_kkt)...")
        (loss_diffapqp_spsolve_noreduced_kkt, 
        load_grad_diffapqp_spsolve_noreduced_kkt, 
        solar_grad_diffapqp_spsolve_noreduced_kkt, 
        wind_grad_diffapqp_spsolve_noreduced_kkt, 
        forward_pass_time_diffapqp_spsolve_noreduced_kkt, 
        backward_pass_time_diffapqp_spsolve_noreduced_kkt) = run_diffapqp(
            ed_diffapqp, rd_diffapqp, constants,
            load_pred_base, solar_pred_base, wind_pred_base, 
            load_true, solar_true, wind_true, args, solver_args_diffapqp,
            reduced_kkt=False, mode="spsolve",
        )
        
        """
        DiffAPQP with reduced_kkt and default mode, which is minres and rtol = 1e-9
        """
        
        print_section("Running for DiffAPQP (minres, reduced_kkt)...")
        
        with ResourceUsageSampler() as resource_sampler:
            (loss_diffapqp_minres_reduced_kkt, 
            load_grad_diffapqp_minres_reduced_kkt, 
            solar_grad_diffapqp_minres_reduced_kkt, 
            wind_grad_diffapqp_minres_reduced_kkt, 
            forward_pass_time_diffapqp_minres_reduced_kkt, 
            backward_pass_time_diffapqp_minres_reduced_kkt) = run_diffapqp(
                ed_diffapqp, rd_diffapqp, constants,
                load_pred_base, solar_pred_base, wind_pred_base, 
                load_true, solar_true, wind_true, args, solver_args_diffapqp,
                reduced_kkt=True, mode="minres", mode_args={"rtol": 1e-9},
            )
        
        cpu_diffapqp_minres_reduced_kkt = cpu_stats_from_sampler(resource_sampler)
        memory_diffapqp_minres_reduced_kkt = memory_stats_from_sampler(resource_sampler)
        
        """
        DiffAPQP with reduced_kkt and mode = 'minres' and rtol = 1e-6
        """
        print_section("Running for DiffAPQP (minres, reduced_kkt, low rtol)...")
        (loss_diffapqp_minres_reduced_kkt_low, 
        load_grad_diffapqp_minres_reduced_kkt_low, 
        solar_grad_diffapqp_minres_reduced_kkt_low, 
        wind_grad_diffapqp_minres_reduced_kkt_low, 
        forward_pass_time_diffapqp_minres_reduced_kkt_low, 
        backward_pass_time_diffapqp_minres_reduced_kkt_low) = run_diffapqp(
            ed_diffapqp, rd_diffapqp, constants,
            load_pred_base, solar_pred_base, wind_pred_base, 
            load_true, solar_true, wind_true, args, solver_args_diffapqp,
            reduced_kkt=True, mode="minres", mode_args={"rtol": 1e-6},
        )
        
        
        break
    
    print_key_values(
            "RD cost",
            [
                ("CVXPYLayers", loss_cvxpylayers.item()),
                ("DiffAPQP (lsqr, no reduced_kkt)", loss_diffapqp_lsqr_noreduced_kkt.item()),
                ("DiffAPQP (lsqr, no reduced_kkt, limited iteration number)", loss_diffapqp_lsqr_noreduced_kkt_limited.item()),
                ("DiffAPQP (spsolve, no reduced_kkt)", loss_diffapqp_spsolve_noreduced_kkt.item()),
                ("DiffAPQP (minres, reduced_kkt)", loss_diffapqp_minres_reduced_kkt.item()),
                ("DiffAPQP (minres, reduced_kkt, low rtol)", loss_diffapqp_minres_reduced_kkt_low.item()),
            ],
        )
    print_key_values(
            "Timing",
            [
                ("CVXPYLayers forward pass time", forward_pass_time_cvxpylayers),
                ("CVXPYLayers backward pass time", backward_pass_time_cvxpylayers),
                ("DiffAPQP (lsqr, no reduced_kkt) forward pass time", forward_pass_time_diffapqp_lsqr_noreduced_kkt),
                ("DiffAPQP (lsqr, no reduced_kkt) backward pass time", backward_pass_time_diffapqp_lsqr_noreduced_kkt),
                ("DiffAPQP (lsqr, no reduced_kkt, limited iteration number) forward pass time", forward_pass_time_diffapqp_lsqr_noreduced_kkt_limited),
                ("DiffAPQP (lsqr, no reduced_kkt, limited iteration number) backward pass time", backward_pass_time_diffapqp_lsqr_noreduced_kkt_limited),
                ("DiffAPQP (spsolve, no reduced_kkt) forward pass time", forward_pass_time_diffapqp_spsolve_noreduced_kkt),
                ("DiffAPQP (spsolve, no reduced_kkt) backward pass time", backward_pass_time_diffapqp_spsolve_noreduced_kkt),
                ("DiffAPQP (minres, reduced_kkt) forward pass time", forward_pass_time_diffapqp_minres_reduced_kkt),
                ("DiffAPQP (minres, reduced_kkt) backward pass time", backward_pass_time_diffapqp_minres_reduced_kkt),
                ("DiffAPQP (minres, reduced_kkt, low rtol) forward pass time", forward_pass_time_diffapqp_minres_reduced_kkt_low),
                ("DiffAPQP (minres, reduced_kkt, low rtol) backward pass time", backward_pass_time_diffapqp_minres_reduced_kkt_low),
            ],
        )
    
    print_key_values(
        "CPU stats",
        [
            ("CVXPYLayers", cpu_cvxpylayers),
            ("DiffAPQP (lsqr, no reduced_kkt)", cpu_diffapqp_lsqr_noreduced_kkt),
            ("DiffAPQP (minres, reduced_kkt)", cpu_diffapqp_minres_reduced_kkt),
        ],
    )
    print_key_values(
        "Memory stats",
        [
            ("CVXPYLayers", memory_cvxpylayers),
            ("DiffAPQP (lsqr, no reduced_kkt)", memory_diffapqp_lsqr_noreduced_kkt),
            ("DiffAPQP (minres, reduced_kkt)", memory_diffapqp_minres_reduced_kkt),
        ],
    )
    cossim_load_lsqr_noreduced_kkt = cosine_similarity(load_grad_cvxpylayers, load_grad_diffapqp_lsqr_noreduced_kkt)
    cossim_solar_lsqr_noreduced_kkt = cosine_similarity(solar_grad_cvxpylayers, solar_grad_diffapqp_lsqr_noreduced_kkt)
    cossim_wind_lsqr_noreduced_kkt = cosine_similarity(wind_grad_cvxpylayers, wind_grad_diffapqp_lsqr_noreduced_kkt)
    cossim_load_lsqr_noreduced_kkt_limited = cosine_similarity(load_grad_cvxpylayers, load_grad_diffapqp_lsqr_noreduced_kkt_limited)
    cossim_solar_lsqr_noreduced_kkt_limited = cosine_similarity(solar_grad_cvxpylayers, solar_grad_diffapqp_lsqr_noreduced_kkt_limited)
    cossim_wind_lsqr_noreduced_kkt_limited = cosine_similarity(wind_grad_cvxpylayers, wind_grad_diffapqp_lsqr_noreduced_kkt_limited)
    cossim_load_spsolve_noreduced_kkt = cosine_similarity(load_grad_cvxpylayers, load_grad_diffapqp_spsolve_noreduced_kkt)
    cossim_solar_spsolve_noreduced_kkt = cosine_similarity(solar_grad_cvxpylayers, solar_grad_diffapqp_spsolve_noreduced_kkt)
    cossim_wind_spsolve_noreduced_kkt = cosine_similarity(wind_grad_cvxpylayers, wind_grad_diffapqp_spsolve_noreduced_kkt)
    
    cossim_load_minres_reduced_kkt = cosine_similarity(load_grad_cvxpylayers, load_grad_diffapqp_minres_reduced_kkt)
    cossim_solar_minres_reduced_kkt = cosine_similarity(solar_grad_cvxpylayers, solar_grad_diffapqp_minres_reduced_kkt)
    cossim_wind_minres_reduced_kkt = cosine_similarity(wind_grad_cvxpylayers, wind_grad_diffapqp_minres_reduced_kkt)
    cossim_load_minres_reduced_kkt_low = cosine_similarity(load_grad_cvxpylayers, load_grad_diffapqp_minres_reduced_kkt_low)
    cossim_solar_minres_reduced_kkt_low = cosine_similarity(solar_grad_cvxpylayers, solar_grad_diffapqp_minres_reduced_kkt_low)
    cossim_wind_minres_reduced_kkt_low = cosine_similarity(wind_grad_cvxpylayers, wind_grad_diffapqp_minres_reduced_kkt_low)
    solar_positive = solar_pred_base > 0    
    wind_positive = wind_pred_base > 0
    cossim_solar_positive_lsqr_noreduced_kkt = masked_cosine_similarity(
        solar_grad_cvxpylayers, solar_grad_diffapqp_lsqr_noreduced_kkt, solar_positive
    )
    cossim_wind_positive_lsqr_noreduced_kkt = masked_cosine_similarity(
        wind_grad_cvxpylayers, wind_grad_diffapqp_lsqr_noreduced_kkt, wind_positive
    )
    cossim_solar_positive_lsqr_noreduced_kkt_limited = masked_cosine_similarity(
        solar_grad_cvxpylayers, solar_grad_diffapqp_lsqr_noreduced_kkt_limited, solar_positive
    )
    cossim_wind_positive_lsqr_noreduced_kkt_limited = masked_cosine_similarity(
        wind_grad_cvxpylayers, wind_grad_diffapqp_lsqr_noreduced_kkt_limited, wind_positive
    )
    cossim_solar_positive_spsolve_noreduced_kkt = masked_cosine_similarity(
        solar_grad_cvxpylayers, solar_grad_diffapqp_spsolve_noreduced_kkt, solar_positive
    )
    cossim_wind_positive_spsolve_noreduced_kkt = masked_cosine_similarity(
        wind_grad_cvxpylayers, wind_grad_diffapqp_spsolve_noreduced_kkt, wind_positive
    )
    cossim_solar_positive_minres_reduced_kkt = masked_cosine_similarity(
        solar_grad_cvxpylayers, solar_grad_diffapqp_minres_reduced_kkt, solar_positive
    )
    cossim_wind_positive_minres_reduced_kkt = masked_cosine_similarity(
        wind_grad_cvxpylayers, wind_grad_diffapqp_minres_reduced_kkt, wind_positive
    )
    cossim_solar_positive_minres_reduced_kkt_low = masked_cosine_similarity(
        solar_grad_cvxpylayers, solar_grad_diffapqp_minres_reduced_kkt_low, solar_positive
    )
    cossim_wind_positive_minres_reduced_kkt_low = masked_cosine_similarity(
        wind_grad_cvxpylayers, wind_grad_diffapqp_minres_reduced_kkt_low, wind_positive
    )
    
    print_key_values(
        "Cosine similarity",
        [
            ("Load (lsqr, no reduced_kkt)", cossim_load_lsqr_noreduced_kkt),
            ("Solar (lsqr, no reduced_kkt)", cossim_solar_lsqr_noreduced_kkt),
            ("Wind (lsqr, no reduced_kkt)", cossim_wind_lsqr_noreduced_kkt),
            ("Solar positive (lsqr, no reduced_kkt)", cossim_solar_positive_lsqr_noreduced_kkt),
            ("Wind positive (lsqr, no reduced_kkt)", cossim_wind_positive_lsqr_noreduced_kkt),
            ("Load (lsqr, no reduced_kkt, limited iteration number)", cossim_load_lsqr_noreduced_kkt_limited),
            ("Solar (lsqr, no reduced_kkt, limited iteration number)", cossim_solar_lsqr_noreduced_kkt_limited),
            ("Wind (lsqr, no reduced_kkt, limited iteration number)", cossim_wind_lsqr_noreduced_kkt_limited),
            ("Solar positive (lsqr, no reduced_kkt, limited iteration number)", cossim_solar_positive_lsqr_noreduced_kkt_limited),
            ("Wind positive (lsqr, no reduced_kkt, limited iteration number)", cossim_wind_positive_lsqr_noreduced_kkt_limited),
            ("Load (spsolve, no reduced_kkt)", cossim_load_spsolve_noreduced_kkt),
            ("Solar (spsolve, no reduced_kkt)", cossim_solar_spsolve_noreduced_kkt),
            ("Wind (spsolve, no reduced_kkt)", cossim_wind_spsolve_noreduced_kkt),
            ("Solar positive (spsolve, no reduced_kkt)", cossim_solar_positive_spsolve_noreduced_kkt),
            ("Wind positive (spsolve, no reduced_kkt)", cossim_wind_positive_spsolve_noreduced_kkt),
            ("Load (minres, reduced_kkt)", cossim_load_minres_reduced_kkt),
            ("Solar (minres, reduced_kkt)", cossim_solar_minres_reduced_kkt),
            ("Wind (minres, reduced_kkt)", cossim_wind_minres_reduced_kkt),
            ("Solar positive (minres, reduced_kkt)", cossim_solar_positive_minres_reduced_kkt),
            ("Wind positive (minres, reduced_kkt)", cossim_wind_positive_minres_reduced_kkt),
            ("Load (minres, reduced_kkt, low rtol)", cossim_load_minres_reduced_kkt_low),
            ("Solar (minres, reduced_kkt, low rtol)", cossim_solar_minres_reduced_kkt_low),
            ("Wind (minres, reduced_kkt, low rtol)", cossim_wind_minres_reduced_kkt_low),
            ("Solar positive (minres, reduced_kkt, low rtol)", cossim_solar_positive_minres_reduced_kkt_low),
            ("Wind positive (minres, reduced_kkt, low rtol)", cossim_wind_positive_minres_reduced_kkt_low),
        ],
    )
    
if __name__ == "__main__":
    main()
