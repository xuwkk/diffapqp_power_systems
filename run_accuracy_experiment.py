"""
Accuracy-based forecaster training.

Run:
    conda activate lao_test
    python run_accuracy_experiment.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from utils.accuracy_training import (
    evaluate_accuracy,
    fit_accuracy_model,
    save_forecaster_checkpoint,
)
from utils.experiment_config import add_common_accuracy_args, build_accuracy_args, resolve_device
from utils.experiment_setup import (
    build_experiment_data,
    build_experiment_loaders,
    make_model,
    split_matched_rolling_and_daily,
)
from utils.reporting import (
    print_accuracy_compact,
    print_accuracy_summary,
    print_dataset_summary,
    print_key_values,
    print_run_config,
    print_section,
    print_split_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run accuracy-based forecaster training.")
    add_common_accuracy_args(parser)
    return build_accuracy_args(parser.parse_args())


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = resolve_device(getattr(args, "device", "auto"))
    args.device = str(device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "accuracy_forecaster.pt"
    history_path = output_dir / "accuracy_training_curve.csv"

    print_section("Accuracy Experiment Setup")
    print_run_config(
        args,
        rows=[
            ("forecaster checkpoint", checkpoint_path),
            ("training curve", history_path),
            ("device", device),
        ],
        include_dfl=False,
    )

    print_section("Data")
    data = build_experiment_data(args)
    splits = split_matched_rolling_and_daily(
        data.rolling_dataset,
        data.daily_dataset,
        seed=args.seed,
    )
    loaders = build_experiment_loaders(data, splits, args, include_eval=True)
    print_dataset_summary(args, data)
    print_split_summary(splits)

    model = make_model(
        data.grid,
        data.rolling_dataset,
        T=args.T,
        hidden_dim=args.hidden_dim,
        num_layers=getattr(args, "num_layers", 2),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    early_stop_patience = getattr(args, "early_stop_patience", None)

    print_section("Accuracy Pretraining")
    def print_epoch_metrics(epoch: int, train_metrics, val_metrics) -> None:
        print(f"\nEpoch {epoch}/{args.pretrain_epochs}")
        print_accuracy_compact("train", train_metrics)
        print_accuracy_compact("val", val_metrics)

    fit_result = fit_accuracy_model(
        model,
        data.rolling_dataset,
        loaders.train,
        loaders.val,
        optimizer,
        epochs=args.pretrain_epochs,
        early_stop_patience=early_stop_patience,
        history_path=history_path,
        on_epoch_end=print_epoch_metrics,
    )
    best_epoch = int(fit_result["best_epoch"])
    best_val_norm_mse = float(fit_result["best_val_norm_mse"])
    if fit_result["stopped_epoch"] != args.pretrain_epochs:
        print(
            f"\nEarly stopping at epoch {fit_result['stopped_epoch']}; "
            f"best validation epoch was {best_epoch}."
        )

    print_section("Final Accuracy Evaluation")
    model.load_state_dict(fit_result["best_state_dict"])
    test_metrics = evaluate_accuracy(
        model,
        data.rolling_dataset,
        loaders.test,
    )
    print_accuracy_summary("test", test_metrics)

    save_forecaster_checkpoint(checkpoint_path, model, args)
    print_key_values(
        "Checkpoint",
        [
            ("saved", checkpoint_path),
            ("training curve", history_path),
            ("best validation epoch", best_epoch),
            ("best val norm MSE", f"{best_val_norm_mse:.6f}"),
            ("early stop patience", early_stop_patience),
        ],
    )


if __name__ == "__main__":
    main()
