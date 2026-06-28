"""
Grid search for ABL forecaster hyperparameters.

Each grid run saves 2 files under: runs/abl/.
For each hyperparameter combo,  run_id is: "{hidden_dim}_{num_layers}_{lr}_{batch_size}"

So it saves:
- best_validation_result_{run_id}.pt
- forecaster_{run_id}.pt

best_validation_result_{run_id}.pt Saves this dict directly:
- best_epoch
- stopped_epoch
- best_train_accuracy_metrics
- best_val_accuracy_metrics
- best_train_mw_accuracy_metrics
- best_val_mw_accuracy_metrics
- test_accuracy_metrics
- test_mw_accuracy_metrics

forecaster_{run_id}.pt Saves this dict:
- best_validation_result (same structure as above)
- args (all run arguments/hparams as vars(args))

Each *_metrics field is a dict keyed by RETURNED_ITEMS:
- load_mse
- solar_mse
- wind_mse
- all_mse
- load_mape
- solar_mape
- wind_mape
- all_mape

"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import torch
import yaml

from utils.accuracy_training import fit_accuracy_model
from utils.reporting import (
    print_key_values,
    print_run_config,
    print_section,
)

from run_abl import prepare_experiment


def hyperparameter_grid() -> list[dict[str, float | int]]:
    hidden_dims = [128, 256]
    num_layers_values = [2, 3]
    lrs = [1e-3, 5e-3, 1e-2]
    batch_sizes = [16, 32, 64]

    return [
        {
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "lr": lr,
            "batch_size": batch_size,
        }
        for hidden_dim, num_layers, lr, batch_size in product(
            hidden_dims,
            num_layers_values,
            lrs,
            batch_sizes,
        )
    ]

def main() -> None:
    
    """
    Training arguments
    """
    parser = argparse.ArgumentParser(description="Run accuracy-based forecaster training.")
    parser.add_argument("--config", default="config/118bus/118_bus_exp.yaml", type=str)
    parser.add_argument("--device", default="cuda:0", type=str)
    cli_args = parser.parse_args()
    
    with open(cli_args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    config["config"] = cli_args.config
    config["device"] = cli_args.device
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    grid_keys = ["hidden_dim", "num_layers", "lr", "batch_size"]
    grid = hyperparameter_grid() # list of dictionaries with hyperparameters keys: hidden_dim, num_layers, lr, batch_size
    for hyperparams in grid:
        
        for key in grid_keys:
            config[key] = hyperparams[key]
        run_id = f"{config['hidden_dim']}_{config['num_layers']}_{config['lr']}_{config['batch_size']}"
        config["output_dir"] = output_dir / f"{run_id}"
        config["checkpoint_path"] = config["output_dir"] / "forecaster_abl.pt"
        config["train_trajectory_path"] = config["output_dir"] / "abl_train_trajectory.pt"
        config["val_trajectory_path"] = config["output_dir"] / "abl_val_trajectory.pt"
        config["test_trajectory_path"] = config["output_dir"] / "abl_test_trajectory.pt"
        
        args = argparse.Namespace(**config)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        
        torch.manual_seed(args.random_seed)
        
        print_section("Accuracy Grid Search Setup")
        print_run_config(
            args,
            include_dfl=False,
        )
        
        data, model, optimizer, loaders = prepare_experiment(args)
        
        print_section(f"Accuracy Pretraining Grid Search Run {run_id}")
        (train_trajectory, val_trajectory, test_trajectory, 
        best_epoch, stopped_epoch, best_state_dict, best_val_norm_mse) = fit_accuracy_model(
            model,
            data.rolling_dataset,
            loaders.train,
            loaders.val,
            loaders.test,
            optimizer,
            epochs=args.pretrain_epochs,
            early_stop_patience=args.early_stop_patience
        )
        
        # save the best model checkpoint in the common loader format
        torch.save(
            {
                "forecaster_state_dict": best_state_dict,
                "best_epoch": best_epoch,
                "stopped_epoch": stopped_epoch,
                "best_val_norm_mse": best_val_norm_mse,
                "args": vars(args),
            },
            args.checkpoint_path,
        )
        print_key_values(
            "Best Model",
            [
                ("saved", args.checkpoint_path),
                ("best_epoch", best_epoch),
                ("stopped_epoch", stopped_epoch),
                ("best_val_norm_mse", best_val_norm_mse),
            ],
        )
        
        # save the training trajectory
        torch.save(train_trajectory, args.train_trajectory_path)
        torch.save(val_trajectory, args.val_trajectory_path)
        torch.save(test_trajectory, args.test_trajectory_path)
        print_key_values(
            "Trajectories",
            [
                ("saved", args.train_trajectory_path),
                ("saved", args.val_trajectory_path),
                ("saved", args.test_trajectory_path),
            ],
        )


if __name__ == "__main__":
    main()
