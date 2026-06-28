"""Small printing helpers for consistent experiment logs."""

from __future__ import annotations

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
    extra_rows: list[tuple[str, object]] | None = None,
    include_dfl: bool = True,
) -> None:
    base_rows = []
    
    for key, value in args.__dict__.items():
        if not include_dfl and "dfl" in key:
            continue
        base_rows.append((key, value))

    if extra_rows:
        base_rows.extend(extra_rows)
    print_key_values("Run Config", base_rows)


def print_dataset_summary(args, data) -> None:
    print_key_values(
        "Dataset",
        [
            ("grid xlsx path", args.grid_xlsx_path),
            ("data dir", args.data_dir),
            ("rolling dataset samples", len(data.rolling_dataset)),
            ("daily dataset samples", len(data.daily_dataset)),
        ],
    )


def print_split_summary(splits) -> None:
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