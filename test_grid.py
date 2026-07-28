"""
Test the grid configuration, data assignment, and optimization results
It checks whether the generated grid and profiles are usable,
then tests how forecast errors (random, over, under) affect dispatch and redispatch cost.

NOTE: the forecast error is artificially introduced to test the robustness of the optimization results.
"""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from gridforge.opt import Grid
from tqdm import tqdm

from utils.optimization import build_dp_model, build_rd_model, collect_variable_values
from utils.forecast_data import ContextWindowDataset

PowerSignals = tuple[np.ndarray, np.ndarray, np.ndarray]

SCENARIOS = ("true", "random", "over", "under")  # data scenarios for optimizations
FORECAST_SCENARIOS = ("random", "over", "under")
REPORT_METRICS = (
    "objective",
    "gen_quad",
    "gen_linear",
    "wind_curtail",
    "load_shed_cost",
    "storage",
    "delta_cost",
    "ls_pu",
    "delta_up_pu",
    "delta_down_pu",
    "delta_abs_pu",
    "dp_pg_sum_pu",
)
FORECAST_METRICS = ("load_mape", "solar_mape", "wind_mape", "net_mape")


def _summarize_config(workbook: dict[str, pd.DataFrame]) -> None:
    """Print configuration-level capacity and cost summaries."""
    gen_config = workbook["gen"]
    load_config = workbook["load"]
    wind_config = workbook["wind"]
    solar_config = workbook["solar"]

    total_gen_conventional = float(np.sum(gen_config["PMAX"]))
    total_gen_wind = float(np.sum(wind_config["PMAX"]))
    total_gen_solar = float(np.sum(solar_config["PMAX"]))
    total_gen = total_gen_conventional + total_gen_wind + total_gen_solar
    total_load = float(np.sum(load_config["PMAX"]))
    load_to_gen_ratio = total_load / total_gen

    print("\n=== Workbook summary ===")
    print("[From Grid XLSX File: Capacity Only Not Actual Profiles]")
    print(f"{'Total load PMAX':<38} {total_load:,.2f}")
    print(f"{'Total generation PMAX (all)':<38} {total_gen:,.2f}")
    print(f"{'  - Conventional gen PMAX':<38} {total_gen_conventional:,.2f}")
    print(f"{'  - Solar PMAX':<38} {total_gen_solar:,.2f}")
    print(f"{'  - Wind PMAX':<38} {total_gen_wind:,.2f}")
    print(f"{'Load / Generation ratio':<38} {load_to_gen_ratio:.4f}")
    print(f"{'No. Load':<38} {len(load_config)}")
    print(f"{'No. Gen':<38} {len(gen_config)}")
    print(f"{'No. Solar':<38} {len(solar_config)}")
    print(f"{'No. Wind':<38} {len(wind_config)}")

    first_order_cost_max = float(np.max(gen_config["COST_FIRST"].values))
    solar_curtail_cost = np.asarray(solar_config["CURTAIL_COST"].values, dtype=float)
    wind_curtail_cost = np.asarray(wind_config["CURTAIL_COST"].values, dtype=float)
    load_shed_cost = np.asarray(load_config["SHED_COST"].values, dtype=float)

    solar_ratio = solar_curtail_cost / first_order_cost_max
    wind_ratio = wind_curtail_cost / first_order_cost_max
    load_ratio = load_shed_cost / first_order_cost_max

    print("\n[Cost ratios vs max gen COST_FIRST]")
    print(f"{'Max gen COST_FIRST':<38} {first_order_cost_max:,.2f}")
    print(
        f"{'Solar curtailment ratio (min/mean/max)':<38} "
        f"{solar_ratio.min():.3f}/{solar_ratio.mean():.3f}/{solar_ratio.max():.3f}"
    )
    print(
        f"{'Wind curtailment ratio (min/mean/max)':<38} "
        f"{wind_ratio.min():.3f}/{wind_ratio.mean():.3f}/{wind_ratio.max():.3f}"
    )
    print(
        f"{'Load shedding ratio (min/mean/max)':<38} "
        f"{load_ratio.min():.3f}/{load_ratio.mean():.3f}/{load_ratio.max():.3f}"
    )


def _aggregate_bus_profiles(data_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate load/solar/wind profiles across all generated bus CSV files.
    The output is aggregated over all time steps."""
    aggregate = None
    for csv_path in sorted(Path(data_dir).glob("bus_*.csv")):
        bus_profile = pd.read_csv(csv_path)[["load", "solar", "wind"]].to_numpy()
        aggregate = bus_profile if aggregate is None else aggregate + bus_profile

    if aggregate is None:
        raise FileNotFoundError(f"No bus_*.csv files found in {data_dir}")
    return aggregate[:, 0], aggregate[:, 1], aggregate[:, 2]


def _save_ratio_histograms(
    total_generation_to_load_ratio: np.ndarray,  # per time step
    renewable_to_load_ratio: np.ndarray,
    output_path: Path,
) -> None:
    """Save simple histogram diagnostics to a PNG next to the example."""
    fig, axs = plt.subplots(2, 1, figsize=(10, 10))
    axs[0].hist(total_generation_to_load_ratio, bins=10)
    axs[0].set_title("Total generation to load ratio")
    axs[1].hist(renewable_to_load_ratio, bins=10)
    axs[1].set_title("Renewable to load ratio")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def make_forecast_with_net_load_bias(
    load_true: np.ndarray,
    solar_true: np.ndarray,
    wind_true: np.ndarray,
    *,
    net_load_bias: float,
    local_noise_ratio: float,
) -> PowerSignals:
    """
    Apply one shared net-load bias plus component-level local noise.

    Positive ``net_load_bias`` means the forecast tends toward higher net load:
    load is biased up, while solar and wind are biased down. Local noise lets
    individual components move either direction, which is closer to realistic
    forecast errors than making every component one-sided.
    """
    load_multiplier = 1 + net_load_bias + np.random.uniform(
        -local_noise_ratio, local_noise_ratio, size=load_true.shape
    )
    solar_multiplier = 1 - net_load_bias + np.random.uniform(
        -local_noise_ratio, local_noise_ratio, size=solar_true.shape
    )
    wind_multiplier = 1 - net_load_bias + np.random.uniform(
        -local_noise_ratio, local_noise_ratio, size=wind_true.shape
    )

    return (
        np.clip(load_true * load_multiplier, 0, None),
        np.clip(solar_true * solar_multiplier, 0, None),
        np.clip(wind_true * wind_multiplier, 0, None),
    )


def _mape(true: np.ndarray, forecast: np.ndarray) -> float:
    mask = np.abs(true) > 1e-9
    return float(np.mean(np.abs((forecast[mask] - true[mask]) / true[mask])))


def _forecast_mape_summary(
    true_signals: PowerSignals,
    forecast_signals: PowerSignals,
) -> dict[str, float]:
    load_true, solar_true, wind_true = true_signals
    load_forecast, solar_forecast, wind_forecast = forecast_signals
    net_true = np.sum(load_true, axis=1) - np.sum(solar_true, axis=1) - np.sum(wind_true, axis=1)
    net_forecast = (
        np.sum(load_forecast, axis=1)
        - np.sum(solar_forecast, axis=1)
        - np.sum(wind_forecast, axis=1)
    )

    return {
        "load_mape": _mape(load_true, load_forecast),
        "solar_mape": _mape(solar_true, solar_forecast),
        "wind_mape": _mape(wind_true, wind_forecast),
        "net_mape": _mape(net_true, net_forecast),
    }


def _summarize_optimization_results(
    grid: Grid,
    scenario_results: list[dict[str, dict]],
) -> dict[str, float]:
    base_mva = grid.baseMVA
    summary = dict.fromkeys(REPORT_METRICS, 0.0)

    for result in scenario_results:
        dp = result["dp"]
        rd = result["rd"]
        pg_actual = dp["pg"] + rd["delta_pg"]
        delta_pg = rd["delta_pg"]

        summary["objective"] += float(rd["objective"])
        summary["gen_quad"] += float(np.sum(grid.gen.cost_second * base_mva**2 * pg_actual**2))
        summary["gen_linear"] += float(np.sum(grid.gen.cost_first * base_mva * pg_actual))
        summary["wind_curtail"] += float(np.sum(grid.wind.curtail_cost * base_mva * rd["windc"]))
        summary["load_shed_cost"] += float(np.sum(grid.load.shed_cost * base_mva * rd["ls"]))
        summary["storage"] += float(np.sum(grid.gen.cost_es * base_mva * rd["es"]))
        summary["delta_cost"] += float(
            np.sum(grid.gen.cost_delta_rd_up * base_mva * rd["delta_pg_up"])
            + np.sum(grid.gen.cost_delta_rd_down * base_mva * rd["delta_pg_down"])
        )
        summary["ls_pu"] += float(np.sum(rd["ls"]))
        summary["delta_up_pu"] += float(np.sum(np.maximum(delta_pg, 0)))
        summary["delta_down_pu"] += float(np.sum(np.maximum(-delta_pg, 0)))
        summary["delta_abs_pu"] += float(np.sum(np.abs(delta_pg)))
        summary["dp_pg_sum_pu"] += float(np.sum(dp["pg"]))

    sample_count = max(len(scenario_results), 1)
    return {
        key: value / sample_count
        for key, value in summary.items()
    }


def _print_experiment_report(
    grid: Grid,
    results: dict[str, list[dict[str, dict]]],
    forecast_summaries: dict[str, list[dict[str, float]]],
    sample_indices: list[int],
) -> None:
    print("\nDaily dataset sample indices:")
    print(sample_indices)

    print(f"\nMEANS over {len(sample_indices)} sampled windows")
    report = {
        name: _summarize_optimization_results(grid, results[name])
        for name in SCENARIOS
    }
    for name in SCENARIOS:
        print(f"\n{name}")
        for key in REPORT_METRICS:
            print(f"  {key:16s} {report[name][key]:12.4f}")

    print("\nFORECAST MAPE")
    for name in FORECAST_SCENARIOS:
        summaries = forecast_summaries[name]
        print(f"\n{name}")
        for key in FORECAST_METRICS:
            values = np.array([summary[key] for summary in summaries])
            print(
                f"  {key:16s} mean {np.mean(values):8.4f} "
                f"min {np.min(values):8.4f} max {np.max(values):8.4f}"
            )

    print("\nOVER - RANDOM means")
    for key in REPORT_METRICS:
        print(f"  {key:16s} {report['over'][key] - report['random'][key]:12.4f}")


def solve_two_step_optimization(
    m_dp,
    m_rd,
    forecast_signals: PowerSignals,
    true_signals: PowerSignals,
    *,
    solver: str = "GUROBI",
) -> dict[str, dict]:
    """Solve DP on single input signal, then solve RD against true realized data."""
    load_signal, solar_signal, wind_signal = forecast_signals
    load_true, solar_true, wind_true = true_signals

    parameters_dp = {
        "load_forecast": load_signal,
        "solar_forecast": solar_signal,
        "wind_forecast": wind_signal,
    }
    prob_dp = m_dp.compile(**parameters_dp)
    prob_dp.solve(solver=solver)
    if prob_dp.status != "optimal":
        raise RuntimeError(f"Dispatch problem failed with status: {prob_dp.status}")
    var_dict_dp = collect_variable_values(prob_dp)

    parameters_rd = {
        "load": load_true,
        "solar": solar_true,
        "wind": wind_true,
        "pg": var_dict_dp["pg"],
    }
    prob_rd = m_rd.compile(**parameters_rd)
    prob_rd.solve(solver=solver)
    if prob_rd.status != "optimal":
        raise RuntimeError(f"Redispatch problem failed with status: {prob_rd.status}")
    var_dict_rd = collect_variable_values(prob_rd)

    return {
        "dp": var_dict_dp,
        "rd": var_dict_rd,
    }


def run_optimization(
    grid: Grid,
    daily_dataset: ContextWindowDataset,
    perturbation_ratio: float = 0.05,
    num_samples: int = 10,
    solver: str = "GUROBI",
) -> tuple[
    dict[str, list[dict[str, dict]]],
    dict[str, list[dict[str, float]]],
    list[int],
]:
    T = daily_dataset.T
    dispatch_model = build_dp_model(grid, T)
    redispatch_model = build_rd_model(grid, T)

    sample_count = min(max(num_samples, 1), len(daily_dataset))
    sample_indices = sorted(
        np.random.choice(len(daily_dataset), size=sample_count, replace=False).tolist()
    )
    print(
        f"Running {len(sample_indices)} sampled {T}-hour daily windows "
        f"from {len(daily_dataset)} daily candidates"
    )

    optimization_summaries = {name: [] for name in SCENARIOS}
    forecast_summaries = {name: [] for name in FORECAST_SCENARIOS}

    for daily_index in tqdm(sample_indices):
        sample = daily_dataset[daily_index]
        load_true = sample.load.numpy() / grid.baseMVA
        solar_true = sample.solar.numpy() / grid.baseMVA
        wind_true = sample.wind.numpy() / grid.baseMVA
        true_signals = (load_true, solar_true, wind_true)

        local_noise_ratio = 0.5 * perturbation_ratio

        biases = {
            "random": np.random.uniform(-perturbation_ratio, perturbation_ratio),
            "over": np.random.uniform(0, perturbation_ratio),
            "under": np.random.uniform(-perturbation_ratio, 0),
        }
        forecasts = {"true": true_signals}

        for name, bias in biases.items():
            forecast_signals = make_forecast_with_net_load_bias(
                *true_signals,
                net_load_bias=bias,
                local_noise_ratio=local_noise_ratio,
            )
            forecasts[name] = forecast_signals
            forecast_summaries[name].append(
                _forecast_mape_summary(true_signals, forecast_signals)
            )

        for name, forecast_signals in forecasts.items():
            optimization_result = solve_two_step_optimization(
                dispatch_model,
                redispatch_model,
                forecast_signals,
                true_signals,
                solver=solver,
            )
            optimization_summaries[name].append(optimization_result)

    return optimization_summaries, forecast_summaries, sample_indices


def main(args):

    with open(args.config, "r", encoding="utf-8") as file:
        exp_config = yaml.safe_load(file)
    config_excel_path = exp_config["grid_xlsx_path"]
    data_output_path = exp_config["data_dir"]
    experiment_name = Path(config_excel_path).stem
    T = exp_config["T"]
    np.random.seed(exp_config["random_seed"])

    config_workbook = pd.read_excel(config_excel_path, sheet_name=None, engine="openpyxl")
    _summarize_config(config_workbook)

    (
        aggregate_load_profile,   # per time step
        aggregate_solar_profile,  # per time step
        aggregate_wind_profile,   # per time step
    ) = _aggregate_bus_profiles(data_output_path)

    # per time step ratio
    total_generation_to_load_ratio = (
        np.sum(config_workbook["gen"]["PMAX"]) + aggregate_solar_profile + aggregate_wind_profile
    ) / aggregate_load_profile
    renewable_to_load_ratio = (aggregate_solar_profile + aggregate_wind_profile) / aggregate_load_profile
    no_ratio_smaller_than_1 = int(np.sum(total_generation_to_load_ratio < 1))

    print(f"Hours with total generation-to-load ratio below 1: {no_ratio_smaller_than_1} (ideal value is 0)")

    plot_path = Path("data") / f"{experiment_name}_ratio_histograms.png"

    if args.save_results:
        _save_ratio_histograms(
            total_generation_to_load_ratio=total_generation_to_load_ratio,
            renewable_to_load_ratio=renewable_to_load_ratio,
            output_path=plot_path,
        )
        print(f"Saved histogram report to {plot_path}")

    grid = Grid(config_excel_path, verbose=args.verbose)
    daily_dataset = ContextWindowDataset(config_excel_path, data_output_path, T=T, rolling=False)

    optimization_summaries, forecast_summaries, sample_indices = run_optimization(
        grid,
        daily_dataset,
        perturbation_ratio=args.perturbation_ratio,
        num_samples=args.num_samples,
        solver=args.solver,
    )

    if args.save_results:
        saving_dir = Path("test_grid_results") / experiment_name
        saving_dir.mkdir(parents=True, exist_ok=True)
        result_filenames = {
            "true": "true_result.pkl",
            "random": "random_forecast_result.pkl",
            "over": "over_forecast_result.pkl",
            "under": "under_forecast_result.pkl",
        }
        for name, filename in result_filenames.items():
            with open(saving_dir / filename, "wb") as file:
                pickle.dump(optimization_summaries[name], file)
        with open(saving_dir / "forecast_summaries.pkl", "wb") as file:
            pickle.dump(forecast_summaries, file)
        print(f"Saved results to {saving_dir}")

    _print_experiment_report(grid, optimization_summaries, forecast_summaries, sample_indices)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/118bus/118_bus_exp.yaml")
    parser.add_argument("--solver", default="GUROBI")
    parser.add_argument("--verbose", action="store_true", default=False)
    parser.add_argument("--perturbation-ratio", type=float, default=0.08)
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--save-results", action="store_true", default=False)
    args = parser.parse_args()

    main(args)
