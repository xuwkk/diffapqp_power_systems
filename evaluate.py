from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from cvxpy_summary import summarize_cvxpy_problem
from gridforge.opt import Grid
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from utils.optimization import build_dp_model, build_rd_model


RUN_BASE = Path("runs/256_2_0.005_32/dfl")
PLOT_DIR = Path("plots")
EXPERIMENT_CONFIG_PATH = Path("config/118bus/118_bus_exp.yaml")
COMPARISON_SOLVERS = ("SCS", "Clarabel")
SOLVER_ORDER = {"Clarabel": 0, "SCS": 1, "OSQP": 2, "Gurobi": 3, "QPALM": 4}
UPDATE_SUPPORTED_SOLVERS = {"SCS", "OSQP", "QPALM"}

TIME_COMPONENT_COLORS = {
    "Train forward NN": "#D8E3F4",
    "Train forward opt": "#5F84B8",
    "Train backward opt": "#D4B24C",
    "Train backward NN": "#FFF2CC",
    "Val forward NN": "#F8CECC",
    "Val forward opt": "#B85754",
}


def set_publication_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "0.25",
            "axes.linewidth": 0.75,
            "axes.labelsize": 13,
            "axes.titlesize": 13,
            "xtick.labelsize": 10,
            "ytick.labelsize": 11,
            "legend.fontsize": 12,
            "font.size": 12,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def style_axis(ax) -> None:
    ax.grid(axis="y", color="0.90", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("0.35")
    ax.spines["bottom"].set_color("0.35")
    ax.tick_params(axis="y", colors="0.20", width=0.7, length=3)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def to_python_lists(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return value.item() if value.ndim == 0 else value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: to_python_lists(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_python_lists(item) for item in value]
    if isinstance(value, tuple):
        return tuple(to_python_lists(item) for item in value)
    return value


def load_trajectory(prefix: str, split: str, base: Path = RUN_BASE) -> dict[str, list[float]]:
    path = base / f"{prefix}_dfl_{split}_trajectory.pt"
    return torch.load(path, map_location="cpu", weights_only=False)


def load_result(prefix: str, base: Path = RUN_BASE) -> dict[str, object]:
    return {
        "prefix": prefix,
        "train": load_trajectory(prefix, "train", base),
        "val": load_trajectory(prefix, "val", base),
        "test": load_trajectory(prefix, "test", base),
    }


def saved_result_prefixes(base: Path = RUN_BASE) -> list[str]:
    return [
        path.name.removesuffix("_dfl_train_trajectory.pt")
        for path in sorted(base.glob("*_dfl_train_trajectory.pt"))
    ]


def cvxpylayers_prefix(solver: str, mode: str) -> str:
    return f"cvxpylayers_{mode}_{solver}"


def diffapqp_prefixes(solver: str, mode: str, base: Path = RUN_BASE) -> list[str]:
    pattern = f"diffapqp_{mode}_{solver}_*_dfl_train_trajectory.pt"
    prefixes = []
    for path in sorted(base.glob(pattern)):
        prefixes.append(path.name.removesuffix("_dfl_train_trajectory.pt"))
    return prefixes


def trajectory_total_time(result: dict[str, object]) -> float:
    train = to_python_lists(result["train"])
    val = to_python_lists(result["val"])
    total = 0.0
    for split in (train, val):
        total += float(np.sum(split["forward_pass_nn_time"]))
        total += float(np.sum(split["forward_pass_opt_time"]))
        total += float(np.sum(split["backward_pass_time"]))
    return total


def split_total_time(split: dict[str, list[float]]) -> float:
    split = to_python_lists(split)
    total = float(np.sum(split["forward_pass_nn_time"]))
    total += float(np.sum(split["forward_pass_opt_time"]))
    total += float(np.sum(split["backward_pass_time"]))
    return total


def result_total_time(result: dict[str, object]) -> float:
    return sum(split_total_time(result[split]) for split in ("train", "val", "test"))


def best_diffapqp_prefix_by_time(solver: str, mode: str) -> tuple[str, float]:
    candidates = []
    for prefix in diffapqp_prefixes(solver, mode):
        result = load_result(prefix)
        candidates.append((trajectory_total_time(result), prefix))
    if not candidates:
        raise FileNotFoundError(f"No DiffAPQP result found for solver={solver}, mode={mode}")

    best_time, best_prefix = min(candidates, key=lambda item: item[0])
    return best_prefix, best_time


def parse_result_prefix(prefix: str) -> dict[str, object]:
    parts = prefix.split("_")
    method = parts[0]
    mode = parts[1]
    solver = parts[2]
    metadata: dict[str, object] = {
        "method": "CvxpyLayers" if method == "cvxpylayers" else "DiffAPQP",
        "mode": mode,
        "solver": solver,
        "reduced_kkt": "-",
        "warm_start": "-",
        "update": "-",
    }
    if method == "diffapqp" and mode == "closed-loop":
        metadata["reduced_kkt"], metadata["warm_start"], metadata["update"] = parts[-3:]
    elif method == "diffapqp" and mode == "counterfactual":
        metadata["warm_start"], metadata["update"] = parts[-2:]
    if method == "diffapqp" and solver not in UPDATE_SUPPORTED_SOLVERS:
        metadata["update"] = "N/A"
    return metadata


def print_saved_keys(base: Path = RUN_BASE) -> None:
    trajectory_key_sets = {}
    for path in sorted(base.glob("*_dfl_train_trajectory.pt")):
        trajectory = torch.load(path, map_location="cpu", weights_only=False)
        keys = tuple(trajectory.keys())
        trajectory_key_sets.setdefault(keys, 0)
        trajectory_key_sets[keys] += 1

    print("\nSaved trajectory keys:")
    for keys, n_files in trajectory_key_sets.items():
        print(f"  {n_files} train trajectory files share {len(keys)} keys:")
        for key in keys:
            print(f"    - {key}")

    gradient_paths = sorted(base.glob("*_dfl_gradient.pt"))
    if gradient_paths:
        gradient = torch.load(gradient_paths[0], map_location="cpu", weights_only=False)
        print("\nSaved gradient keys:")
        for key in gradient.keys():
            print(f"    - {key}")


def final_value(values) -> float:
    values = to_python_lists(values)
    if isinstance(values, list):
        return float(values[-1])
    return float(values)


def best_value(values) -> float:
    values = to_python_lists(values)
    if isinstance(values, list):
        return float(np.min(values))
    return float(values)


def format_cost(value: float, mode: str) -> str:
    if mode == "closed-loop":
        return f"{value:,.0f}"
    return f"{value:.6g}"


def format_hours(seconds: float) -> str:
    return f"{seconds / 3600:.2f}"


def print_aligned_table(headers: list[str], rows: list[list[str]], right_align_from: int = 5) -> None:
    widths = [
        max(len(str(header)), *(len(str(row[idx])) for row in rows))
        for idx, header in enumerate(headers)
    ]

    def format_row(row: list[str], is_header: bool = False) -> str:
        cells = []
        for idx, cell in enumerate(row):
            text = str(cell)
            if idx >= right_align_from and not is_header:
                cells.append(text.rjust(widths[idx]))
            else:
                cells.append(text.ljust(widths[idx]))
        return "  ".join(cells)

    print(format_row(headers, is_header=True))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print(format_row(row))


def print_optimization_summaries(
    config_path: Path = EXPERIMENT_CONFIG_PATH,
) -> None:
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    grid = Grid(config["grid_xlsx_path"], verbose=0)
    T = int(config["T"])
    ed_model = build_dp_model(grid, T)
    rd_model = build_rd_model(grid, T)
    problems = {
        "ED": ed_model.compile(
            load_forecast=np.zeros((T, grid.load.n)),
            solar_forecast=np.zeros((T, grid.solar.n)),
            wind_forecast=np.zeros((T, grid.wind.n)),
        ),
        "RD": rd_model.compile(
            load=np.zeros((T, grid.load.n)),
            solar=np.zeros((T, grid.solar.n)),
            wind=np.zeros((T, grid.wind.n)),
            pg=np.zeros((T, grid.gen.n)),
        ),
    }
    summaries = {
        name: summarize_cvxpy_problem(problem, include_entity_details=True)
        for name, problem in problems.items()
    }

    headers = [
        "Problem",
        "Var blocks",
        "Scalar vars",
        "Constraint blocks",
        "Scalar eq",
        "Scalar leq",
        "Param blocks",
        "Scalar params",
        "DCP",
        "DPP",
    ]
    rows = []
    for name, summary in summaries.items():
        parameter_details = summary.parameters_detail or []
        rows.append(
            [
                name,
                str(summary.n_variables),
                str(summary.n_scalar_variables),
                str(summary.n_constraints),
                str(summary.n_scalar_eq_constr),
                str(summary.n_scalar_leq_constr),
                str(len(parameter_details)),
                str(sum(parameter.size for parameter in parameter_details)),
                str(summary.is_dcp),
                str(summary.is_dpp),
            ]
        )

    title = "CVXPY OPTIMIZATION PROBLEM SUMMARY"
    print(f"\n{title}")
    print("=" * len(title))
    print("Counts are before solver canonicalization.\n")
    print_aligned_table(headers, rows, right_align_from=1)

    entity_rows = []
    for problem_name, summary in summaries.items():
        for kind, details in (
            ("variable", summary.variables_detail or []),
            ("parameter", summary.parameters_detail or []),
        ):
            for entity in details:
                shape = " x ".join(str(size) for size in entity.shape)
                entity_rows.append(
                    [problem_name, kind, entity.name, shape, str(entity.size)]
                )

    print("\nVariable and parameter blocks:")
    print_aligned_table(
        ["Problem", "Kind", "Name", "Shape", "Scalars"],
        entity_rows,
        right_align_from=4,
    )


def performance_table_rows(mode: str, base: Path = RUN_BASE) -> list[list[str]]:
    rows = []
    prefixes = [
        prefix
        for prefix in saved_result_prefixes(base)
        if parse_result_prefix(prefix)["mode"] == mode
    ]

    def sort_key(prefix: str) -> tuple[int, int, str, str, str]:
        metadata = parse_result_prefix(prefix)
        method_rank = 0 if metadata["method"] == "CvxpyLayers" else 1
        solver_rank = SOLVER_ORDER.get(str(metadata["solver"]), 99)
        return (
            method_rank,
            solver_rank,
            str(metadata["reduced_kkt"]),
            str(metadata["warm_start"]),
            str(metadata["update"]),
        )

    for prefix in sorted(prefixes, key=sort_key):
        result = load_result(prefix, base)
        metadata = parse_result_prefix(prefix)
        train = to_python_lists(result["train"])
        val = to_python_lists(result["val"])
        test = to_python_lists(result["test"])

        train_nn = float(np.sum(train["forward_pass_nn_time"]))
        train_opt = float(np.sum(train["forward_pass_opt_time"]))
        train_opt_backward = float(np.sum(train["backward_pass_opt_time"]))
        train_nn_backward = float(np.sum(train["backward_pass_nn_time"]))
        val_total = split_total_time(val)
        test_total = split_total_time(test)
        total = result_total_time(result)

        rows.append(
            [
                str(metadata["method"]),
                str(metadata["solver"]),
                str(metadata["reduced_kkt"]),
                str(metadata["warm_start"]),
                str(metadata["update"]),
                format_hours(train_nn),
                format_hours(train_opt),
                format_hours(train_opt_backward),
                format_hours(train_nn_backward),
                format_hours(val_total),
                format_hours(test_total),
                format_hours(total),
                format_cost(final_value(train["cost"]), mode),
                format_cost(best_value(val["cost"]), mode),
                format_cost(final_value(test["cost"]), mode),
            ]
        )
    return rows


def print_performance_table(mode: str) -> None:
    cost_unit = "$" if mode == "closed-loop" else r"($/10^6)^2"
    headers = [
        "Method",
        "Solver",
        "RK",
        "W",
        "U",
        "Tr NN h",
        "Tr opt h",
        "Tr opt-bwd h",
        "Tr NN-bwd h",
        "Val h",
        "Test h",
        "Total h",
        f"Train cost {cost_unit}",
        f"Best val {cost_unit}",
        f"Test cost {cost_unit}",
    ]
    rows = performance_table_rows(mode)
    title = f"{mode.upper()} ALL-METHOD TIME/COST SUMMARY"
    print(f"\n{title}")
    print("=" * len(title))
    print_aligned_table(headers, rows)
    print("Note: U=N/A means LAO custom update is not available for that solver.")


def print_performance_tables() -> None:
    print_performance_table("closed-loop")
    print_performance_table("counterfactual")


def epoch_time_components(train: dict[str, list[float]], val: dict[str, list[float]]) -> list[tuple[str, list[float]]]:
    n_epochs = len(train["forward_pass_nn_time"])
    train_backward_opt = train.get("backward_pass_opt_time", train.get("backward_pass_time", [0.0] * n_epochs))
    train_backward_nn = train.get("backward_pass_nn_time", [0.0] * n_epochs)
    return [
        ("Train forward NN", train["forward_pass_nn_time"]),
        ("Train forward opt", train["forward_pass_opt_time"]),
        ("Train backward opt", train_backward_opt),
        ("Train backward NN", train_backward_nn),
        ("Val forward NN", val["forward_pass_nn_time"]),
        ("Val forward opt", val["forward_pass_opt_time"]),
    ]


def draw_epoch_time_stack(ax, epochs: np.ndarray, components: list[tuple[str, list[float]]]) -> None:
    bottom = np.zeros_like(epochs, dtype=float)
    for label, values in components:
        values = np.asarray(values, dtype=float)
        is_backward = "backward" in label
        ax.bar(
            epochs,
            values,
            width=0.58,
            bottom=bottom,
            color=TIME_COMPONENT_COLORS[label],
            edgecolor="0.30" if is_backward else "white",
            linewidth=0.25 if is_backward else 0.45,
            hatch="///" if is_backward else None,
        )
        bottom += values
    ax.set_xticks(epochs)


def draw_nn_time_inset(
    ax,
    epochs: np.ndarray,
    train: dict[str, list[float]],
    val: dict[str, list[float]],
    bounds: list[float],
    include_backward_opt: bool = False,
) -> None:
    inset_ax = ax.inset_axes(bounds, zorder=5)
    train_nn = np.asarray(train["forward_pass_nn_time"], dtype=float)
    train_backward_opt = (
        np.asarray(train["backward_pass_opt_time"], dtype=float)
        if include_backward_opt
        else np.zeros_like(train_nn)
    )
    train_backward_nn = np.asarray(train["backward_pass_nn_time"], dtype=float)
    val_nn = np.asarray(val["forward_pass_nn_time"], dtype=float)

    inset_ax.bar(
        epochs,
        train_nn,
        width=0.58,
        color=TIME_COMPONENT_COLORS["Train forward NN"],
        edgecolor="0.35",
        linewidth=0.3,
    )
    inset_ax.bar(
        epochs,
        train_backward_opt,
        width=0.58,
        bottom=train_nn,
        color=TIME_COMPONENT_COLORS["Train backward opt"],
        edgecolor="0.30",
        linewidth=0.3,
        hatch="///",
    )
    inset_ax.bar(
        epochs,
        train_backward_nn,
        width=0.58,
        bottom=train_nn + train_backward_opt,
        color=TIME_COMPONENT_COLORS["Train backward NN"],
        edgecolor="0.30",
        linewidth=0.3,
        hatch="///",
    )
    inset_ax.bar(
        epochs,
        val_nn,
        width=0.58,
        bottom=train_nn + train_backward_opt + train_backward_nn,
        color=TIME_COMPONENT_COLORS["Val forward NN"],
        edgecolor="0.35",
        linewidth=0.3,
    )
    inset_ax.set_xticks(epochs)
    inset_ax.tick_params(axis="both", labelsize=7, width=0.8, length=2)
    inset_ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    for tick_label in inset_ax.get_xticklabels() + inset_ax.get_yticklabels():
        tick_label.set_fontweight("bold")
    inset_ax.grid(axis="y", color="0.88", linewidth=0.45)
    inset_ax.set_axisbelow(True)
    inset_total = train_nn + train_backward_opt + train_backward_nn + val_nn
    inset_ax.set_ylim(0, float(inset_total.max()) * 1.08)
    inset_ax.set_facecolor("white")
    inset_ax.patch.set_alpha(1.0)
    for spine in inset_ax.spines.values():
        spine.set_color("0.45")
        spine.set_linewidth(0.55)


def curve_label_for_mode(mode: str) -> str:
    if mode == "closed-loop":
        return "Operation Cost ($)"
    if mode == "counterfactual":
        return r"MSE $\left((\$/10^5)^2\right)$"
    return "Train Cost"


def draw_train_loss_curve(ax, epochs: np.ndarray, train: dict[str, list[float]], mode: str):
    curve_values = np.asarray(train["cost"], dtype=float)
    if mode == "counterfactual":
        curve_values = curve_values * 100.0

    loss_ax = ax.twinx()
    loss_ax.plot(
        epochs,
        curve_values,
        color="0.10",
        marker="o",
        markersize=3.5,
        linewidth=1.2,
        label=curve_label_for_mode(mode),
    )
    loss_ax.spines["top"].set_visible(False)
    loss_ax.spines["left"].set_visible(False)
    loss_ax.spines["right"].set_color("0.35")
    loss_ax.tick_params(axis="y", colors="0.20", width=0.7, length=3, labelsize=9)
    loss_ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    return loss_ax


def legend_handles(components: list[tuple[str, list[float]]], curve_label: str) -> list[object]:
    handles = [
        Patch(
            facecolor=TIME_COMPONENT_COLORS[label],
            edgecolor="0.30" if "backward" in label else "white",
            hatch="///" if "backward" in label else None,
            label=label,
        )
        for label, _ in components
    ]
    handles.append(Line2D([0], [0], color="0.10", marker="o", linewidth=1.2, markersize=3.5, label=curve_label))
    return handles


def draw_result_panel(
    ax,
    result: dict[str, object],
    mode: str,
    inset_bounds: list[float] | None = None,
    include_backward_opt_inset: bool = False,
) -> tuple[object, list[tuple[str, list[float]]]]:
    train = to_python_lists(result["train"])
    val = to_python_lists(result["val"])
    epochs = np.arange(1, len(train["forward_pass_nn_time"]) + 1)
    components = epoch_time_components(train, val)
    draw_epoch_time_stack(ax, epochs, components)
    style_axis(ax)
    ax.set_xlabel("Epoch")
    loss_ax = draw_train_loss_curve(ax, epochs, train, mode)
    # Attach the inset to the twin axis so it is drawn above the cost curve.
    draw_nn_time_inset(
        loss_ax,
        epochs,
        train,
        val,
        inset_bounds or [0.55, 0.57, 0.40, 0.35],
        include_backward_opt=include_backward_opt_inset,
    )
    return loss_ax, components


def plot_cvxpylayers_vs_best_diffapqp(mode: str, output_path: Optional[Path] = None) -> None:
    set_publication_style()
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.4), sharey="row")
    legend_components = None
    loss_axes = []

    for row, solver in enumerate(COMPARISON_SOLVERS):
        cvx_prefix = cvxpylayers_prefix(solver, mode)
        cvx_result = load_result(cvx_prefix)
        if row == 0:
            cvx_inset_bounds = [0.05, 0.10, 0.40, 0.35]
        elif mode == "counterfactual":
            cvx_inset_bounds = [0.55, 0.37, 0.40, 0.35]
        else:
            cvx_inset_bounds = [0.55, 0.50, 0.40, 0.35]
        loss_ax, legend_components = draw_result_panel(
            axes[row, 0],
            cvx_result,
            mode,
            inset_bounds=cvx_inset_bounds,
        )
        loss_axes.append(loss_ax)
        axes[row, 0].text(
            0.5,
            -0.27,
            f"{solver}, CvxpyLayers",
            ha="center",
            va="top",
            fontsize=13,
            transform=axes[row, 0].transAxes,
        )

        diffapqp_prefix, _ = best_diffapqp_prefix_by_time(solver, mode)
        diffapqp_result = load_result(diffapqp_prefix)
        diffapqp_metadata = parse_result_prefix(diffapqp_prefix)
        diffapqp_settings = (
            f"RK={diffapqp_metadata['reduced_kkt']}, "
            f"W={diffapqp_metadata['warm_start']}, U={diffapqp_metadata['update']}"
            if mode == "closed-loop"
            else f"W={diffapqp_metadata['warm_start']}, U={diffapqp_metadata['update']}"
        )
        loss_ax, _ = draw_result_panel(
            axes[row, 1],
            diffapqp_result,
            mode,
            include_backward_opt_inset=mode == "counterfactual",
        )
        loss_axes.append(loss_ax)
        axes[row, 1].text(
            0.5,
            -0.27,
            f"{solver}, "
            f"{'Sol. Map' if mode == 'closed-loop' else 'Val. Func.'} "
            f"{diffapqp_settings}",
            ha="center",
            va="top",
            fontsize=13,
            transform=axes[row, 1].transAxes,
        )

    for ax in axes[:, 0]:
        ax.set_ylabel("Time (s)")
    for ax in axes[:, 1]:
        ax.tick_params(axis="y", labelleft=False)
        ax.set_ylabel("")

    for idx, loss_ax in enumerate(loss_axes):
        if idx % 2 == 0:
            loss_ax.tick_params(axis="y", labelright=False)
            loss_ax.set_ylabel("")
        else:
            loss_ax.set_ylabel(curve_label_for_mode(mode))

    if legend_components is not None:
        fig.legend(
            handles=legend_handles(legend_components, curve_label_for_mode(mode)),
            frameon=False,
            ncol=4,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            columnspacing=0.9,
            handlelength=1.1,
        )
    fig.subplots_adjust(left=0.08, right=0.93, bottom=0.14, top=0.84, wspace=0.08, hspace=0.48)

    if output_path is None:
        output_path = PLOT_DIR / f"cvxpylayers_vs_best_diffapqp_{mode}_epoch_times.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="pdf")
    plt.close(fig)


def main() -> None:
    print_saved_keys()
    print_optimization_summaries()
    print_performance_tables()

    for mode in ("closed-loop", "counterfactual"):
        output_path = PLOT_DIR / f"cvxpylayers_vs_best_diffapqp_{mode}_epoch_times.pdf"
        plot_cvxpylayers_vs_best_diffapqp(mode, output_path)
        print(f"Saved {output_path}")

    print("\nBest DiffAPQP settings by recorded train+val time:")
    for mode in ("closed-loop", "counterfactual"):
        for solver in COMPARISON_SOLVERS:
            prefix, total_time = best_diffapqp_prefix_by_time(solver, mode)
            print(f"  {mode:14s} {solver:8s} {prefix} ({total_time / 3600:.2f} h)")


if __name__ == "__main__":
    main()
