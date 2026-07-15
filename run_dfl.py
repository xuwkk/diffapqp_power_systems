"""
Decision-focused fine-tuning from an accuracy-trained forecaster with CVXPYlayers or diffapqp layers.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from lao.utils import get_default_solver_args

from run_abl import prepare_experiment
from utils.decision_training import fit_decision_model
from utils.accuracy_training import load_forecaster_checkpoint
from utils.optimization_layers import (TorchGridConstants, build_ed_cvxpylayers, 
                                    build_rd_cvxpylayers, build_ed_diffapqp, build_rd_diffapqp, 
                                    build_value_diffapqp, solve_ed_cvxpy)
from utils.reporting import (
    print_key_values,
    print_run_config,
    print_section,
)


def main() -> None:
    
    """
    Training arguments
    """
    
    # new arguments
    parser = argparse.ArgumentParser(description="Run decision-focused fine-tuning from an accuracy-trained forecaster.")
    parser.add_argument("--config", default="config/118bus/118_bus_exp.yaml", type=str)
    parser.add_argument("--device", default="cpu", type=str)
    parser.add_argument("--solver", default="Clarabel", type=str)
    parser.add_argument("--dfl-mode", default="closed-loop", choices=["closed-loop", "counterfactual"])
    parser.add_argument("--layer-type", default="cvxpylayers", choices=["cvxpylayers", "diffapqp"])
    # parser.add_argument("--dfl-epochs", default=10, type=int)
    
    # diffapqp only arguments
    parser.add_argument("--reduced-kkt", action="store_true", default=False)  # for diffapqp only
    parser.add_argument("--warm-start", action="store_true", default=False)
    parser.add_argument("--update", action="store_true", default=False)    
    cli_args = parser.parse_args()
    
    with open(cli_args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    config["config"] = cli_args.config
    config["device"] = cli_args.device
    config["solver"] = cli_args.solver
    config["dfl_mode"] = cli_args.dfl_mode
    config["layer_type"] = cli_args.layer_type
    # config["dfl_epochs"] = cli_args.dfl_epochs
    config["reduced_kkt"] = cli_args.reduced_kkt
    config["warm_start"] = cli_args.warm_start
    config["update"] = cli_args.update
    
    # the grid search abl run stores each best model checkpoint with a unique run id
    best_abl_run_id = f"{config['hidden_dim']}_{config['num_layers']}_{config['lr']}_{config['batch_size']}"
    
    # all the dfl results will be saved under the best_abl_run_id folder
    run_dir = Path(config["output_dir"]) / f"{best_abl_run_id}"
    config["output_dir"] = run_dir / "dfl"  
    config["abl_checkpoint_path"] = run_dir / "forecaster_abl.pt"
    
    saving_prefix = f"{config['layer_type']}_{config['dfl_mode']}_{config['solver']}"
    if config['layer_type'] == "diffapqp":
        if config['dfl_mode'] == "closed-loop":
            saving_prefix += f"_{config['reduced_kkt']}_{config['warm_start']}_{config['update']}"
        elif config['dfl_mode'] == "counterfactual":
            saving_prefix += f"_{config['warm_start']}_{config['update']}"
    
    config["dfl_checkpoint_path"] = config["output_dir"] / f"{saving_prefix}_forecaster_dfl.pt"
    config["dfl_train_trajectory_path"] = config["output_dir"] / f"{saving_prefix}_dfl_train_trajectory.pt"
    config["dfl_val_trajectory_path"] = config["output_dir"] / f"{saving_prefix}_dfl_val_trajectory.pt"
    config["dfl_test_trajectory_path"] = config["output_dir"] / f"{saving_prefix}_dfl_test_trajectory.pt"
    config["dfl_gradient_path"] = config["output_dir"] / f"{saving_prefix}_dfl_gradient.pt"
    
    # for diffapqp, the forward pass needs reduced_kkt, mode, and mode_args, 
    # as well as warm_start and update
    diffapqp_extra_forward_args = {}
    if config["layer_type"] == "diffapqp":
        if config["reduced_kkt"]:
            # this is the default setting for diffapqp with reduced_kkt
            diffapqp_extra_forward_args = {
                "reduced_kkt": True,
                "mode": "minres",
                "mode_args": {"rtol": 1e-9},
            }
        else:
            # ! NOT the default diffapqp setting
            # compared to the default setting, we use the lsqr solver with limited iteration number
            diffapqp_extra_forward_args = {
                "reduced_kkt": False,
                "mode": "lsqr",
                "mode_args": {"atol": 1e-6, "btol": 1e-6, "iter_lim": 5000, "show": False},
            }
            
        diffapqp_extra_forward_args.update({
            "warm_start": config["warm_start"],
            "update": config["update"],
        })
    
        for key, value in diffapqp_extra_forward_args.items():
            config[f"diffapqp_{key}"] = value
    
    args = argparse.Namespace(**config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    torch.manual_seed(args.random_seed)
    
    print_section("DFL Experiment Setup")
    print_run_config(args, include_dfl=True)
    
    data, model, optimizer, loaders = prepare_experiment(args)
    
    # load the best ABL forecaster checkpoint
    _ = load_forecaster_checkpoint(args.abl_checkpoint_path, model)
    print_key_values(
        "Loaded",
        [
            ("best ABL forecaster checkpoint", args.abl_checkpoint_path),
            ("DFL forecaster checkpoint saves to", args.dfl_checkpoint_path),
            ("DFL train trajectory saves to", args.dfl_train_trajectory_path),
            ("DFL val trajectory saves to", args.dfl_val_trajectory_path),
            ("DFL test trajectory saves to", args.dfl_test_trajectory_path),
        ],
    )
    
    # construct the ED and RD layers
    # ! the objective has been scaled by the dfl_loss_scale
    
    ed_layer = None
    rd_layer = None
    value_layer = None
    true_ed_cost_dict = None
    
    # load the optimization layers
    # all the layers are constructed with scaled objective for stability by the dfl_loss_scale
    if args.layer_type == "cvxpylayers":
        # the actual objective is unscaled followed by scaling before backward pass
        ed_layer, _ = build_ed_cvxpylayers(data.grid, args.T, objective_scale=args.dfl_loss_scale)
        rd_layer, _ = build_rd_cvxpylayers(data.grid, args.T, objective_scale=args.dfl_loss_scale)
    elif args.layer_type == "diffapqp":
        if args.dfl_mode == "closed-loop":
            ed_layer = build_ed_diffapqp(data.grid, args.T, objective_scale=args.dfl_loss_scale, 
                                        max_n_cores=args.dfl_batch_size)
            rd_layer = build_rd_diffapqp(data.grid, args.T, objective_scale=args.dfl_loss_scale, 
                                        max_n_cores=args.dfl_batch_size)
        elif args.dfl_mode == "counterfactual":
            value_layer = build_value_diffapqp(data.grid, args.T, objective_scale=args.dfl_loss_scale, 
                                        max_n_cores=args.dfl_batch_size)
    else:
        raise ValueError(f"Invalid layer type: {args.layer_type}")
    
    # Modify the default solver arguments in lao.diffapqp
    solver_args = get_default_solver_args(args.solver)
    if args.solver.upper() == "SCS":
        # SCS must return "optimal" for CVXPY to save the solver cache used by update=True.
        # The stricter LAO default often returns "optimal_inaccurate" on this ED/RD problem.
        solver_args.update({"eps_abs": 1e-5, "eps_rel": 1e-5, "max_iters": 100000})
    elif args.solver.upper() == "OSQP":
        # The default 1e-5 tolerance can hit user_limit on the RD layer.
        solver_args.update({"eps_abs": 1e-4, "eps_rel": 1e-4})
    
    if args.layer_type == "cvxpylayers":
        solver_args["solve_method"] = args.solver
    elif args.layer_type == "diffapqp":
        solver_args["solver"] = args.solver
    
    constants = TorchGridConstants(data.grid, device=args.device)  # cost constants per p.u.
    dfl_optimizer = torch.optim.Adam(model.parameters(), lr=args.dfl_lr)
    
    print_key_values(
        "Layers",
        [
            ("solver", args.solver),
            ("solver arguments", solver_args),
            ("baseMVA", data.grid.baseMVA),
        ],
    )
    
    """
    For counterfactual mode, we need to compute the true ED cost as label
    For counterfactual mode, the diffapqp must return the value layer
    """
    # go through the daily dataset and record the true ED cost when the true profiles
    # are passed to ed
    # record into a dictionary with unique index as key by sample.sample_start_hour_index
    if args.dfl_mode == "counterfactual":
        true_ed_cost_path = Path("runs/true_ed_cost_labels.pt")
        if true_ed_cost_path.exists():
            true_ed_cost_dict = torch.load(true_ed_cost_path, map_location="cpu", weights_only=False)["true_ed_cost_dict"]
        else:
            true_ed_cost_dict = {}
            true_solver_args = {"solve_method": "GUROBI"}
            true_ed_cost_path.parent.mkdir(parents=True, exist_ok=True)
            for sample in data.daily_dataset:
                load_true = (sample.load.numpy() / data.grid.baseMVA)
                solar_true = (sample.solar.numpy() / data.grid.baseMVA)
                wind_true = (sample.wind.numpy() / data.grid.baseMVA)
                ed_result = solve_ed_cvxpy(
                    data.grid,
                    args.T,
                    load_true,
                    solar_true,
                    wind_true,
                    true_solver_args,
                )
                true_ed_cost_dict[int(sample.sample_start_hour_index)] = float(ed_result["cost"])
            torch.save({"true_ed_cost_dict": true_ed_cost_dict}, true_ed_cost_path)
        print_key_values(
            "Counterfactual Labels",
            [
                ("path", true_ed_cost_path),
                ("n_daily_samples", len(true_ed_cost_dict)),
                ("example_start_hour", next(iter(true_ed_cost_dict.keys()))),
            ],
        )
    
    print_section("DFL Fine-Tuning")
    
    # the output is a dictionary of lists of floats for 
    # the training trajectory, validation trajectory, and test trajectory
    # actually, the dfl_epoch < early_stop_patience; so the early stop never triggers
    (train_trajectory, val_trajectory, test_trajectory, 
    best_epoch, stopped_epoch, best_state_dict, best_val_cost,
    gradient_metrics_epoch_1) = fit_decision_model(
        model = model,
        dataset = data.daily_dataset,
        train_loader = loaders.daily_train,
        val_loader = loaders.daily_val,
        test_loader = loaders.daily_test,
        optimizer = dfl_optimizer,
        dfl_mode=args.dfl_mode,        # choose from "closed-loop", "counterfactual"
        layer_type=args.layer_type,    # choose from "cvxpylayers", "diffapqp"
        epochs = args.dfl_epochs,
        early_stop_patience = args.early_stop_patience,
        base_mva = data.grid.baseMVA,
        constants = constants,
        solver_args_value=solver_args,
        dfl_loss_scale=args.dfl_loss_scale,
        ed_layer=ed_layer,
        rd_layer=rd_layer,
        value_layer=value_layer,
        true_ed_cost_dict=true_ed_cost_dict,
        diffapqp_extra_forward_args=diffapqp_extra_forward_args,
    )
    
    # save the best model checkpoint in the common loader format
    torch.save(
        {
            "forecaster_state_dict": best_state_dict,
            "best_epoch": best_epoch,
            "stopped_epoch": stopped_epoch,
            "best_val_cost": best_val_cost,
            "args": vars(args),
        },
        args.dfl_checkpoint_path,
    )
    print_key_values(
        "Best Model",
        [
            ("saved", args.dfl_checkpoint_path),
        ],
    )
    
    # save the training trajectory
    torch.save(train_trajectory, args.dfl_train_trajectory_path)
    torch.save(val_trajectory, args.dfl_val_trajectory_path)
    torch.save(test_trajectory, args.dfl_test_trajectory_path)
    torch.save(gradient_metrics_epoch_1, args.dfl_gradient_path)
    print_key_values(
        "Trajectories and Gradients",
        [
            ("saved", args.dfl_train_trajectory_path),
            ("saved", args.dfl_val_trajectory_path),
            ("saved", args.dfl_test_trajectory_path),
            ("saved", args.dfl_gradient_path),
        ],
    )


if __name__ == "__main__":
    main()
