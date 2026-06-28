"""
Accuracy-based learning (ABL) forecaster training.
This is to run one instance of the grid search with a given hyperparameter settings in config
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from utils.accuracy_training import fit_accuracy_model
from utils.experiment_setup import (
    build_experiment_data,
    build_experiment_loaders,
    make_model,
    split_matched_rolling_and_daily,
)
from utils.reporting import (
    print_dataset_summary,
    print_key_values,
    print_run_config,
    print_section,
    print_split_summary,
)

def prepare_experiment(args):
    
    print_section("Data")
    data = build_experiment_data(args)
    # the daily and rolling datasets with train/val/test
    splits = split_matched_rolling_and_daily(
        data.rolling_dataset,
        data.daily_dataset,
        random_seed=args.random_seed,
    )
    loaders = build_experiment_loaders(data, splits, args, include_eval=True)
    print_dataset_summary(args, data)
    print_split_summary(splits)
    
    model = make_model(
        data.grid,
        data.rolling_dataset,
        T=args.T,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
    ).to(args.device)
    
    if hasattr(args, "abl_checkpoint_path"):
        lr = args.dfl_lr
    else:
        lr = args.lr
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    return data, model, optimizer, loaders

def main():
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
    
    run_id = f"{config['hidden_dim']}_{config['num_layers']}_{config['lr']}_{config['batch_size']}"
    config["output_dir"] = Path(config["output_dir"]) / f"{run_id}"
    config["checkpoint_path"] = config["output_dir"] / "forecaster_abl.pt"
    config["train_trajectory_path"] = config["output_dir"] / "abl_train_trajectory.pt"
    config["val_trajectory_path"] = config["output_dir"] / "abl_val_trajectory.pt"
    config["test_trajectory_path"] = config["output_dir"] / "abl_test_trajectory.pt"
    
    args = argparse.Namespace(**config)
    
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    torch.manual_seed(args.random_seed)
    print_section("Accuracy Experiment Setup")
    print_run_config(
        args,
        include_dfl=False,
    )
    
    data, model, optimizer, loaders = prepare_experiment(args)
    
    print_section("Accuracy Pretraining")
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
