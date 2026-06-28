"""
Evaluate the True, AbL and DfL forecasters on daily samples.
- MSE/MAPE
- Operational cost by cvxpy for UC cost and end-to-end RD cost
"""

from __future__ import annotations

import argparse

import torch
import yaml
from lao.utils import get_default_solver_args
import numpy as np

from run_abl import prepare_experiment
from utils.accuracy_training import load_forecaster_checkpoint
from utils.optimization_layers import solve_ed_cvxpy, solve_rd_cvxpy
from utils.reporting import (
    print_key_values,
    print_run_config,
    print_section,
)
from utils.train_utils import AccuracyMetrics, move_batch_to_device

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the True, AbL and DfL forecasters on daily samples.")
    parser.add_argument("--config", default="config/118bus/118_bus_exp.yaml", type=str)
    parser.add_argument("--device", default="cpu", type=str)
    parser.add_argument("--solver", default="Gurobi", type=str)
    parser.add_argument("--checkpoint-path", default=None, type=str)
    cli_args = parser.parse_args()
    
    with open(cli_args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    config["config"] = cli_args.config
    config["device"] = cli_args.device
    config["solver"] = cli_args.solver
    config["checkpoint_path"] = cli_args.checkpoint_path
    args = argparse.Namespace(**config)
    
    print_section("Evaluation Setup")
    print_run_config(args)
    
    data, forecaster_model, _, loaders = prepare_experiment(args)
    
    # load the forecaster checkpoint
    if args.checkpoint_path is not None:
        _ = load_forecaster_checkpoint(args.checkpoint_path, forecaster_model)
        print_key_values(
            "Loaded",
            [
                ("checkpoint", args.checkpoint_path),
            ],
        )
    else:
        print("No checkpoint provided")
    
    print_section("Evaluation")
    
    test_accuracy_metrics = AccuracyMetrics()
    test_mw_accuracy_metrics = AccuracyMetrics()
    test_ed_cost = []
    test_rd_cost = []
    
    forecaster_model.eval()
    
    solver_args = get_default_solver_args(args.solver)
    solver_args["solver"] = args.solver
    
    print_key_values(
        "Solver",
        [
            ("solver arguments", solver_args),
        ],
    )
    
    # cvxpy can only solve one problem at a time
    for batch in loaders.test:
        batch = move_batch_to_device(batch, torch.device(args.device))
        load_pred_norm, solar_pred_norm, wind_pred_norm = forecaster_model(batch["context"])
        test_accuracy_metrics.update(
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
        load_pred_mw, solar_pred_mw, wind_pred_mw = data.daily_dataset.denormalize_forecasts(
            load_pred_norm,
            solar_pred_norm,
            wind_pred_norm,
        )
        test_mw_accuracy_metrics.update(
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
            
        # prepare the input for the optimization
        load_pred = load_pred_mw.detach().cpu().numpy() / data.grid.baseMVA
        solar_pred = solar_pred_mw.detach().cpu().numpy() / data.grid.baseMVA
        wind_pred = wind_pred_mw.detach().cpu().numpy() / data.grid.baseMVA
        
        load_true = batch["load"].detach().cpu().numpy() / data.grid.baseMVA
        solar_true = batch["solar"].detach().cpu().numpy() / data.grid.baseMVA
        wind_true = batch["wind"].detach().cpu().numpy() / data.grid.baseMVA
        
        batch_size = int(batch["context"].shape[0])
        for i in range(batch_size):
            ed_result = solve_ed_cvxpy(
                data.grid,
                args.T,
                load_pred[i],
                solar_pred[i],
                wind_pred[i],
                solver_args,
            )
            pg = ed_result["variables"]["pg"]
            test_ed_cost.append(ed_result["cost"])  # only allow with batch size dimension
            
            rd_result = solve_rd_cvxpy(
                data.grid,
                args.T,
                load_true[i],
                solar_true[i],
                wind_true[i],
                pg,
                solver_args,
            )
            test_rd_cost.append(rd_result["cost"])
        
    test_accuracy_metrics.average()
    test_mw_accuracy_metrics.average()
    test_ed_cost = np.mean(test_ed_cost)
    test_rd_cost = np.mean(test_rd_cost)
    
    print_key_values(
        "Test Metrics in average over test set",
        [
            ("norm_all_mse", float(test_accuracy_metrics.all_mse)),
            ("norm_all_mape", float(test_accuracy_metrics.all_mape)),
            ("mw_all_mse", float(test_mw_accuracy_metrics.all_mse)),
            ("mw_all_mape", float(test_mw_accuracy_metrics.all_mape)),
            ("ED Cost", test_ed_cost),
            ("RD Cost", test_rd_cost),
        ],
    )
    
    # save
    

if __name__ == "__main__":
    main()