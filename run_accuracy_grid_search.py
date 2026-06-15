"""
Small grid search for accuracy-based forecaster hyperparameters.

Run:
    conda activate lao_test
    python run_accuracy_grid_search.py
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import torch

from utils.accuracy_training import evaluate_accuracy, fit_accuracy_model
from utils.experiment_config import add_common_accuracy_args, build_accuracy_args, resolve_device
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grid search accuracy-forecast hyperparameters.")
    add_common_accuracy_args(parser)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    cli_args = parser.parse_args()

    args = build_accuracy_args(cli_args)
    args.dry_run = cli_args.dry_run
    if cli_args.epochs is not None:
        args.pretrain_epochs = cli_args.epochs
    return args


def hyperparameter_grid() -> list[dict[str, float | int]]:
    hidden_dims = [64, 128, 256]
    num_layers_values = [2, 3, 4]
    lrs = [3e-4, 1e-3, 3e-3]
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


def metric_row_value(
    metrics: tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]],
    metric_space: str,
    item: str,
    metric: str,
) -> float:
    normalized_metrics, mw_metrics = metrics
    table = normalized_metrics if metric_space == "norm" else mw_metrics
    return table[item][metric]


def print_grid_plan(args, grid: list[dict[str, float | int]], epochs: int) -> None:
    print_key_values(
        "Grid",
        [
            ("runs", len(grid)),
            ("epochs per run", epochs),
            ("early stop patience", getattr(args, "early_stop_patience", None)),
            ("hidden_dim", sorted({row["hidden_dim"] for row in grid})),
            ("num_layers", sorted({row["num_layers"] for row in grid})),
            ("lr", sorted({row["lr"] for row in grid})),
            ("batch_size", sorted({row["batch_size"] for row in grid})),
        ],
    )


def initialize_results_file(path: Path, args, grid: list[dict[str, float | int]]) -> None:
    with open(path, "w", encoding="utf-8") as file:
        file.write("Accuracy grid search results\n")
        file.write(f"config={args.config}\n")
        file.write(f"runs={len(grid)}\n")
        file.write(f"epochs_per_run={args.pretrain_epochs}\n")
        file.write(f"early_stop_patience={getattr(args, 'early_stop_patience', None)}\n\n")
        file.write(
            "run_id hidden_dim num_layers lr batch_size "
            "best_epoch stopped_epoch epochs_ran "
            "train_norm_mse val_norm_mse test_norm_mse "
            "generalization_gap val_mw_mape status\n"
        )


def append_result_to_file(path: Path, result: dict[str, float | int | str]) -> None:
    with open(path, "a", encoding="utf-8") as file:
        file.write(
            f"{result['run_id']} "
            f"{result['hidden_dim']} "
            f"{result['num_layers']} "
            f"{result['lr']} "
            f"{result['batch_size']} "
            f"{result['best_epoch']} "
            f"{result['stopped_epoch']} "
            f"{result['epochs_ran']} "
            f"{float(result['train_norm_mse']):.6f} "
            f"{float(result['val_norm_mse']):.6f} "
            f"{float(result['test_norm_mse']):.6f} "
            f"{float(result['generalization_gap']):.6f} "
            f"{100.0 * float(result['val_mw_mape']):.2f}% "
            f"{result['status']}\n"
        )


def classify_fit(train_norm_mse: float, val_norm_mse: float) -> str:
    gap = val_norm_mse - train_norm_mse
    if gap > max(0.05, 0.15 * val_norm_mse):
        return "overfit?"
    if val_norm_mse > 0.9 and gap < 0.05:
        return "underfit?"
    return "ok"


def train_one_run(args, data, splits, hyperparams: dict[str, float | int], run_id: int) -> dict[str, float | int | str]:
    """Train accuracy-based forecaster with one hyperparameter settings.
    """
    args.hidden_dim = int(hyperparams["hidden_dim"])
    args.num_layers = int(hyperparams["num_layers"])
    args.lr = float(hyperparams["lr"])
    args.batch_size = int(hyperparams["batch_size"])

    loaders = build_experiment_loaders(data, splits, args, include_eval=True)
    model = make_model(
        data.grid,
        data.rolling_dataset,
        T=args.T,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
    ).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(
        f"\nRun {run_id}: hidden_dim={args.hidden_dim}, "
        f"num_layers={args.num_layers}, lr={args.lr:g}, batch_size={args.batch_size}"
    )
    fit_result = fit_accuracy_model(
        model,
        data.rolling_dataset,
        loaders.train,
        loaders.val,
        optimizer,
        epochs=args.pretrain_epochs,
        early_stop_patience=args.early_stop_patience,
    )
    best_epoch = int(fit_result["best_epoch"])
    stopped_epoch = int(fit_result["stopped_epoch"])
    best_train_metrics = fit_result["best_train_metrics"]
    best_val_metrics = fit_result["best_val_metrics"]
    best_train_norm_mse = metric_row_value(best_train_metrics, "norm", "avg", "mse")
    best_val_norm_mse = metric_row_value(best_val_metrics, "norm", "avg", "mse")
    best_val_mw_mape = metric_row_value(best_val_metrics, "mw", "avg", "mape")

    model.load_state_dict(fit_result["best_state_dict"])
    test_metrics = evaluate_accuracy(model, data.rolling_dataset, loaders.test)
    test_norm_mse = metric_row_value(test_metrics, "norm", "avg", "mse")
    status = classify_fit(best_train_norm_mse, best_val_norm_mse) # empirical overfit identification should not be considered as accurate
    print(
        f"  best_epoch={best_epoch:03d}/{args.pretrain_epochs}"
        f" stopped={stopped_epoch:03d}"
        f" train_mse={best_train_norm_mse:.4f}"
        f" val_mse={best_val_norm_mse:.4f}"
        f" test_mse={test_norm_mse:.4f}"
        f" val_mw_mape={100.0 * best_val_mw_mape:.2f}%"
        f" status={status}",
        flush=True,
    )
    return {
        "run_id": run_id,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch,
        "epochs_ran": stopped_epoch,
        "train_norm_mse": best_train_norm_mse,
        "val_norm_mse": best_val_norm_mse,
        "test_norm_mse": test_norm_mse,
        "val_mw_mape": best_val_mw_mape,
        "generalization_gap": best_val_norm_mse - best_train_norm_mse,
        "status": status,
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    args.device = resolve_device(getattr(args, "device", "auto"))
    output_dir = Path(args.output_dir) / "accuracy_grid_search"
    output_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(output_dir)

    grid = hyperparameter_grid()
    results_path = output_dir / "accuracy_grid_search.out"
    print_section("Accuracy Grid Search Setup")
    print_run_config(args, include_dfl=False)
    print_grid_plan(args, grid, args.pretrain_epochs)
    print_key_values("Result File", [("append path", results_path)])

    if args.dry_run:
        print("\nDry run only. No training launched.")
        return

    print_section("Data")
    data = build_experiment_data(args)
    splits = split_matched_rolling_and_daily(
        data.rolling_dataset,
        data.daily_dataset,
        seed=args.seed,
    )
    print_dataset_summary(args, data)
    print_split_summary(splits)

    initialize_results_file(results_path, args, grid)
    for run_id, hyperparams in enumerate(grid, start=1):
        run_result = train_one_run(args, data, splits, hyperparams, run_id)
        append_result_to_file(results_path, run_result)
    print_key_values(
        "Outputs",
        [
            ("grid results", results_path),
        ],
    )


if __name__ == "__main__":
    main()
