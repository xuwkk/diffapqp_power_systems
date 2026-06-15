from __future__ import annotations

from torch.utils.data import DataLoader

from utils.experiment_setup import ExperimentData, ExperimentSplits

FORECAST_ITEMS = ("load", "solar", "wind")
TABLE_WIDTH = 74


def print_section(title: str) -> None:
    print()
    print("=" * TABLE_WIDTH)
    print(title.upper())
    print("=" * TABLE_WIDTH)


def print_subsection(title: str) -> None:
    print()
    print(f"-- {title} " + "-" * max(TABLE_WIDTH - len(title) - 4, 0))


def print_key_values(title: str, rows: list[tuple[str, object]]) -> None:
    print_subsection(title)
    width = max(len(name) for name, _ in rows)
    for name, value in rows:
        print(f"  {name:<{width}} : {value}")


def print_run_config(
    args,
    *,
    rows: list[tuple[str, object]] | None = None,
    include_dfl: bool = True,
) -> None:
    base_rows = [
        ("config", args.config),
        ("smoke", getattr(args, "smoke", False)),
        ("seed", args.seed),
        ("horizon T", args.T),
        ("output_dir", args.output_dir),
        ("hidden dim", getattr(args, "hidden_dim", None)),
        ("num layers", getattr(args, "num_layers", None)),
        ("pretrain epochs", args.pretrain_epochs),
        ("early stop patience", getattr(args, "early_stop_patience", None)),
        ("batch size", args.batch_size),
    ]
    if include_dfl:
        base_rows.extend([
            ("DFL epochs", args.dfl_epochs),
            ("DFL batch size", args.dfl_batch_size),
        ])
    if rows:
        base_rows.extend(rows)
    print_key_values("Run Config", base_rows)


def print_dataset_summary(args, data: ExperimentData) -> None:
    print_key_values(
        "Dataset",
        [
            ("grid", args.grid_xlsx_path),
            ("data", args.data_dir),
            ("rolling samples", len(data.rolling_dataset)),
            ("daily samples", len(data.daily_dataset)),
        ],
    )


def print_split_summary(splits: ExperimentSplits) -> None:
    print_key_values(
        "Split",
        [
            ("rolling train/val/test", f"{len(splits.train_idx)}/{len(splits.val_idx)}/{len(splits.test_idx)}"),
            (
                "daily train/val/test",
                f"{len(splits.daily_train_idx)}/{len(splits.daily_val_idx)}/{len(splits.daily_test_idx)}",
            ),
            ("rolling dropped", splits.dropped_rolling),
        ],
    )


def print_smoke_batch_shapes(loader: DataLoader) -> None:
    batch = next(iter(loader))
    print_subsection("Smoke Batch")
    for name, value in batch.items():
        print(f"  {name:<24} {tuple(value.shape)}")
    print(f"  {'start hours':<24} {batch['sample_start_hour_index'].tolist()}")


def print_metric_table(
    label: str,
    normalized_metrics: dict[str, dict[str, float]],
    mw_metrics: dict[str, dict[str, float]],
) -> None:
    print_subsection(label)
    print("  item        norm MSE   norm MAPE       MW MSE    MW MAPE")
    print("  " + "-" * 60)
    for item in (*FORECAST_ITEMS, "avg"):
        print(
            f"  {item:<6}"
            f" {normalized_metrics[item]['mse']:>10.4f}"
            f" {100.0 * normalized_metrics[item]['mape']:>10.2f}%"
            f" {mw_metrics[item]['mse']:>13.2f}"
            f" {100.0 * mw_metrics[item]['mape']:>9.2f}%"
        )


def print_accuracy_summary(
    label: str,
    metrics: tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]],
) -> None:
    normalized_metrics, mw_metrics = metrics
    print_metric_table(label, normalized_metrics, mw_metrics)


def print_accuracy_compact(
    label: str,
    metrics: tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]],
) -> None:
    normalized_metrics, mw_metrics = metrics
    print(
        f"  {label:<12}"
        f" norm_mse={normalized_metrics['avg']['mse']:.4f}"
        f" norm_mape={100.0 * normalized_metrics['avg']['mape']:.2f}%"
        f" mw_mse={mw_metrics['avg']['mse']:.2f}"
        f" mw_mape={100.0 * mw_metrics['avg']['mape']:.2f}%",
        flush=True,
    )


def print_dfl_summary(
    label: str,
    metrics: tuple[float, dict[str, dict[str, float]], dict[str, dict[str, float]], float],
) -> None:
    loss, normalized_metrics, mw_metrics, rd_cost = metrics
    print(
        f"  {label:<14} dfl_loss={loss:.4f} "
        f"rd_cost/sample={rd_cost:,.0f}",
        flush=True,
    )
    print_metric_table(f"{label} forecast", normalized_metrics, mw_metrics)


def print_dfl_compact(
    label: str,
    metrics: tuple[float, dict[str, dict[str, float]], dict[str, dict[str, float]], float],
) -> None:
    loss, normalized_metrics, mw_metrics, rd_cost = metrics
    print(
        f"  {label:<12}"
        f" dfl_loss={loss:.4f}"
        f" rd_cost/sample={rd_cost:,.0f}"
        f" norm_mse={normalized_metrics['avg']['mse']:.4f}"
        f" mw_mape={100.0 * mw_metrics['avg']['mape']:.2f}%",
        flush=True,
    )
