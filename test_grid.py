"""
Test the grid configuration, data assignment, and optimization results
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from gridforge.opt import Grid, Data
from cvxpy_summary import print_summary
from optimization import build_dp_model, build_rd_model
from tqdm import tqdm
import cvxpy as cp
import pickle
import os


def collect_variable_values(prob: cp.Problem):
    """Pull solved CVXPY variable values into a dict."""
    var_values = {}
    for name, value in prob.var_dict.items():
        var_values[name] = value.value

    var_values["objective"] = prob.value

    return var_values


def _summarize_config(workbook: dict[str, pd.DataFrame]) -> None:
    """Print configuration-level capacity and cost summaries."""
    gen_config = workbook["gen"]
    load_config = workbook["load"]
    wind_config = workbook["wind"]
    solar_config = workbook["solar"]

    def _fmt(value: float) -> str:
        return f"{value:,.2f}"

    total_gen_conventional = float(np.sum(gen_config["PMAX"]))
    total_gen_wind = float(np.sum(wind_config["PMAX"]))
    total_gen_solar = float(np.sum(solar_config["PMAX"]))
    total_gen = total_gen_conventional + total_gen_wind + total_gen_solar
    total_load = float(np.sum(load_config["PMAX"]))
    load_to_gen_ratio = total_load / total_gen

    print("\n=== Workbook summary ===")
    print("[Capacity]")
    print(f"{'Total load PMAX':<38} {_fmt(total_load)}")
    print(f"{'Total generation PMAX (all)':<38} {_fmt(total_gen)}")
    print(f"{'  - Conventional gen PMAX':<38} {_fmt(total_gen_conventional)}")
    print(f"{'  - Solar PMAX':<38} {_fmt(total_gen_solar)}")
    print(f"{'  - Wind PMAX':<38} {_fmt(total_gen_wind)}")
    print(f"{'Load / Generation ratio':<38} {load_to_gen_ratio:.4f}")
    print(f"{'Load rows':<38} {len(load_config)}")
    print(f"{'Gen rows':<38} {len(gen_config)}")
    print(f"{'Solar rows':<38} {len(solar_config)}")
    print(f"{'Wind rows':<38} {len(wind_config)}")

    first_order_cost = float(np.max(gen_config["COST_FIRST"].values))
    solar_curtail_cost = np.asarray(solar_config["CURTAIL_COST"].values, dtype=float)
    wind_curtail_cost = np.asarray(wind_config["CURTAIL_COST"].values, dtype=float)
    load_shed_cost = np.asarray(load_config["SHED_COST"].values, dtype=float)

    solar_ratio = solar_curtail_cost / first_order_cost
    wind_ratio = wind_curtail_cost / first_order_cost
    load_ratio = load_shed_cost / first_order_cost

    print("\n[Cost ratios vs max gen COST_FIRST]")
    print(f"{'Max gen COST_FIRST':<38} {_fmt(first_order_cost)}")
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

def _aggregate_bus_profiles(
    bus_data: dict[int, pd.DataFrame],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Aggregate the generated per-bus profiles and collect per-bus maxima for
    nonzero series.
    """
    aggregate_load = 0
    aggregate_solar = 0
    aggregate_wind = 0

    for bus_idx, df in bus_data.items():
        # Iterate through each bus
        load_profile = df["load"].to_numpy()
        solar_profile = df["solar"].to_numpy()
        wind_profile = df["wind"].to_numpy()

        aggregate_load += np.array(load_profile)  # per time step
        aggregate_solar += np.array(solar_profile)
        aggregate_wind += np.array(wind_profile)

    return aggregate_load, aggregate_solar, aggregate_wind

def _save_ratio_histograms(
    total_generation_to_load_ratio: np.ndarray,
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def _aggregate_net_load(load: np.ndarray, solar: np.ndarray, wind: np.ndarray) -> np.ndarray:
    return np.sum(load, axis=1) - np.sum(solar, axis=1) - np.sum(wind, axis=1)


def _select_daily_sample_indices(ndata: int, T: int, num_samples: int) -> list[int]:
    """Sample non-overlapping T-hour windows from daily starts: 0, T, 2T, ..."""
    candidate_indices = np.arange(0, ndata - T + 1, T)
    sample_count = min(max(num_samples, 1), len(candidate_indices))
    return sorted(np.random.choice(candidate_indices, size=sample_count, replace=False).tolist())


def _empty_forecast_summary() -> dict:
    return {
        "load_mape": [],
        "solar_mape": [],
        "wind_mape": [],
        "net_mape": [],
    }


def _mape(true: np.ndarray, forecast: np.ndarray) -> float:
    mask = np.abs(true) > 1e-9
    return float(np.mean(np.abs((forecast[mask] - true[mask]) / true[mask])))


def _append_forecast_summary(
    forecast_summary: dict,
    load_true: np.ndarray,
    solar_true: np.ndarray,
    wind_true: np.ndarray,
    load_forecast: np.ndarray,
    solar_forecast: np.ndarray,
    wind_forecast: np.ndarray,
) -> None:
    net_true = _aggregate_net_load(load_true, solar_true, wind_true)
    net_forecast = _aggregate_net_load(load_forecast, solar_forecast, wind_forecast)

    forecast_summary["load_mape"].append(_mape(load_true, load_forecast))
    forecast_summary["solar_mape"].append(_mape(solar_true, solar_forecast))
    forecast_summary["wind_mape"].append(_mape(wind_true, wind_forecast))
    forecast_summary["net_mape"].append(_mape(net_true, net_forecast))


def _decompose_rd_result(grid: Grid, result_summary: dict) -> dict[str, float]:
    base_mva = grid.baseMVA
    pg_actual = result_summary["dp_pg"] + result_summary["rd_delta_pg"]
    delta_pg = result_summary["rd_delta_pg"]

    return {
        "objective": float(np.mean(result_summary["rd_objective"])),
        "gen_quad": float(np.sum(grid.gen.cost_second * base_mva**2 * pg_actual**2)),
        "gen_linear": float(np.sum(grid.gen.cost_first * base_mva * pg_actual)),
        "wind_curtail": float(np.sum(grid.wind.curtail_cost * base_mva * result_summary["rd_windc"])),
        "load_shed_cost": float(np.sum(grid.load.shed_cost * base_mva * result_summary["rd_ls"])),
        "storage": float(np.sum(grid.gen.cost_es * base_mva * result_summary["rd_es"])),
        "delta_cost": float(np.sum(result_summary["rd_delta_pg_cost"])),
        "ls_pu": float(np.sum(result_summary["rd_ls"])),
        "delta_up_pu": float(np.sum(np.maximum(delta_pg, 0))),
        "delta_down_pu": float(np.sum(np.maximum(-delta_pg, 0))),
        "delta_abs_pu": float(np.sum(np.abs(delta_pg))),
        "dp_pg_sum_pu": float(np.sum(result_summary["dp_pg"])),
    }


def _print_experiment_report(
    grid: Grid,
    results: dict[str, dict],
    forecast_summaries: dict[str, dict],
    sample_indices: list[int],
) -> None:
    print("\nSample indices:")
    print(sample_indices)

    print(f"\nMEANS over {len(sample_indices)} sampled windows")
    report = {}
    keys = [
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
    ]
    for name in ["true", "random", "over", "under"]:
        report[name] = _decompose_rd_result(grid, results[name])
        print(f"\n{name}")
        for key in keys:
            value = report[name][key]
            if key != "objective":
                value = value / len(sample_indices)
            print(f"  {key:16s} {value:12.4f}")

    print("\nFORECAST MAPE")
    for name in ["random", "over", "under"]:
        summary = forecast_summaries[name]
        print(f"\n{name}")
        for key in ["load_mape", "solar_mape", "wind_mape", "net_mape"]:
            values = np.array(summary[key])
            print(f"  {key:16s} mean {np.mean(values):8.4f} min {np.min(values):8.4f} max {np.max(values):8.4f}")

    print("\nOVER - RANDOM means")
    for key in keys:
        over = report["over"][key]
        random = report["random"][key]
        if key != "objective":
            over /= len(sample_indices)
            random /= len(sample_indices)
        print(f"  {key:16s} {over - random:12.4f}")


def append_result(result_summary: dict, result: dict) -> dict:
    if len(result_summary.keys()) == 0:
        result_summary = {
            "dp_pg": [],
            "dp_ls": [],
            "dp_solarc": [],
            "dp_windc": [],
            "dp_es": [],
            "dp_objective": [],
            "rd_delta_pg": [],
            "rd_delta_pg_cost": [],
            "rd_ls": [],
            "rd_solarc": [],
            "rd_windc": [],
            "rd_es": [],
            "rd_objective": [],
        }

    result_summary["dp_pg"].append(result["dp"]["pg"])
    result_summary["dp_ls"].append(result["dp"]["ls"])
    result_summary["dp_solarc"].append(result["dp"]["solarc"])
    result_summary["dp_windc"].append(result["dp"]["windc"])
    result_summary["dp_es"].append(result["dp"]["es"])
    result_summary["dp_objective"].append(float(result["dp"]["objective"]))

    result_summary["rd_delta_pg"].append(result["rd"]["delta_pg"])
    result_summary["rd_delta_pg_cost"].append(result["rd"]["delta_pg_cost"])
    result_summary["rd_ls"].append(result["rd"]["ls"])
    result_summary["rd_solarc"].append(result["rd"]["solarc"])
    result_summary["rd_windc"].append(result["rd"]["windc"])
    result_summary["rd_es"].append(result["rd"]["es"])
    result_summary["rd_objective"].append(float(result["rd"]["objective"]))
    
    return result_summary


def solve_two_step_optimization(
    m_dp,
    m_rd,
    load_signal: np.ndarray,  # for dp, can be the true or forecast
    solar_signal: np.ndarray,
    wind_signal: np.ndarray,
    load_true: np.ndarray,    # for rd
    solar_true: np.ndarray,
    wind_true: np.ndarray,
    *,
    solver: str = "GUROBI",
    include_summary: bool = False,
) -> dict[str, dict]:
    """Solve DP on one input signal, then solve RD against true realized data."""
    parameters_dp = {
        "load_forecast": load_signal,
        "solar_forecast": solar_signal,
        "wind_forecast": wind_signal,
    }
    prob_dp = m_dp.compile(**parameters_dp)
    prob_dp.solve(solver=solver)
    if include_summary:
        print_summary(prob_dp, include_entity_details=True)
    assert prob_dp.status == "optimal"
    var_dict_dp = collect_variable_values(prob_dp)

    parameters_rd = {
        "load": load_true,
        "solar": solar_true,
        "wind": wind_true,
        "pg": var_dict_dp["pg"],
    }
    prob_rd = m_rd.compile(**parameters_rd)
    prob_rd.solve(solver=solver)
    if include_summary:
        print_summary(prob_rd, include_entity_details=True)
    assert prob_rd.status == "optimal"
    var_dict_rd = collect_variable_values(prob_rd)

    return {
        "dp": var_dict_dp,
        "rd": var_dict_rd,
    }
    
def run_optimization(
    grid: Grid,
    data: Data,
    T: int = 24,
    perturbation_ratio: float = 0.05,
    num_samples: int = 10,
):
    
    m_dp = build_dp_model(grid, T)
    m_rd = build_rd_model(grid, T)
    
    ndata = data.get_series("load").shape[0]
    
    sample_indices = _select_daily_sample_indices(ndata, T, num_samples)
    print(f"Running {len(sample_indices)} sampled {T}-hour windows from {ndata // T} daily candidates")

    true_result, random_forecast_result, over_forecast_result, under_forecast_result = {}, {}, {}, {}
    forecast_summaries = {
        "random": _empty_forecast_summary(),
        "over": _empty_forecast_summary(),
        "under": _empty_forecast_summary(),
    }
    
    for idx in tqdm(sample_indices):
        
        load_true = data.get_series("load")[idx:idx+T, :] / grid.baseMVA
        solar_true = data.get_series("solar")[idx:idx+T, :] / grid.baseMVA
        wind_true = data.get_series("wind")[idx:idx+T, :] / grid.baseMVA
        
        local_noise_ratio = 0.5 * perturbation_ratio
        random_bias = np.random.uniform(-perturbation_ratio, perturbation_ratio)
        over_bias = np.random.uniform(0, perturbation_ratio)
        under_bias = np.random.uniform(-perturbation_ratio, 0)

        load_random_forecast, solar_random_forecast, wind_random_forecast = make_forecast_with_net_load_bias(
            load_true,
            solar_true,
            wind_true,
            net_load_bias=random_bias,
            local_noise_ratio=local_noise_ratio,
        )

        load_over_forecast, solar_over_forecast, wind_over_forecast = make_forecast_with_net_load_bias(
            load_true,
            solar_true,
            wind_true,
            net_load_bias=over_bias,
            local_noise_ratio=local_noise_ratio,
        )

        load_under_forecast, solar_under_forecast, wind_under_forecast = make_forecast_with_net_load_bias(
            load_true,
            solar_true,
            wind_true,
            net_load_bias=under_bias,
            local_noise_ratio=local_noise_ratio,
        )

        _append_forecast_summary(
            forecast_summaries["random"],
            load_true,
            solar_true,
            wind_true,
            load_random_forecast,
            solar_random_forecast,
            wind_random_forecast,
        )
        _append_forecast_summary(
            forecast_summaries["over"],
            load_true,
            solar_true,
            wind_true,
            load_over_forecast,
            solar_over_forecast,
            wind_over_forecast,
        )
        _append_forecast_summary(
            forecast_summaries["under"],
            load_true,
            solar_true,
            wind_true,
            load_under_forecast,
            solar_under_forecast,
            wind_under_forecast,
        )
        
        true_results = solve_two_step_optimization(
            m_dp, m_rd,
            load_true, solar_true, wind_true,
            load_true, solar_true, wind_true,
            include_summary=False,
        )
        true_result = append_result(true_result, true_results)
        
        random_forecast_results = solve_two_step_optimization(
            m_dp,
            m_rd,
            load_random_forecast, solar_random_forecast, wind_random_forecast,
            load_true, solar_true, wind_true,
            include_summary=False,
        )
        random_forecast_result = append_result(random_forecast_result, random_forecast_results)
        
        over_forecast_results = solve_two_step_optimization(
            m_dp,
            m_rd,
            load_over_forecast, solar_over_forecast, wind_over_forecast,
            load_true, solar_true, wind_true,
            include_summary=False,
        )   
        over_forecast_result = append_result(over_forecast_result, over_forecast_results)
        
        under_forecast_results = solve_two_step_optimization(
            m_dp,
            m_rd,
            load_under_forecast, solar_under_forecast, wind_under_forecast,
            load_true, solar_true, wind_true,
            include_summary=False,
        )
        under_forecast_result = append_result(under_forecast_result, under_forecast_results)
        
    results = {
        "true": true_result,
        "random": random_forecast_result,
        "over": over_forecast_result,
        "under": under_forecast_result,
    }
    return results, forecast_summaries, sample_indices
        
def main(args):
    import yaml
    
    config_excel_path = f"config/{args.name}.xlsx"
    data_output_path = f"data/{args.name}_data"
    
    # Experiment configuration
    exp_config_path = f"config/{args.name}_exp.yaml"
    exp_config = yaml.safe_load(open(exp_config_path, "r"))
    T = exp_config["T"]
    np.random.seed(exp_config["random_seed"])
    
    config_workbook = pd.read_excel(config_excel_path, sheet_name=None, engine="openpyxl")
    _summarize_config(config_workbook)
    
    bus_data: dict[int, pd.DataFrame] = {}
    for csv_path in sorted(Path(data_output_path).glob("bus_*.csv")):
        bus_idx = int(csv_path.stem.split("_")[-1])
        bus_data[bus_idx] = pd.read_csv(csv_path)
    
    (
        aggregate_load_profile,   # per time step
        aggregate_solar_profile,  # per time step
        aggregate_wind_profile,   # per time step
    ) = _aggregate_bus_profiles(bus_data)
    
    total_generation_to_load_ratio = (
        np.sum(config_workbook["gen"]["PMAX"]) + aggregate_solar_profile + aggregate_wind_profile
    ) / aggregate_load_profile
    renewable_to_load_ratio = (aggregate_solar_profile + aggregate_wind_profile) / aggregate_load_profile
    no_ratio_smaller_than_1 = int(np.sum(total_generation_to_load_ratio < 1))

    print(f"Hours with total generation-to-load ratio below 1: {no_ratio_smaller_than_1} (ideal value is 0)")
    
    plot_path = f"data/{args.name}_ratio_histograms.png"

    _save_ratio_histograms(
        total_generation_to_load_ratio=total_generation_to_load_ratio,
        renewable_to_load_ratio=renewable_to_load_ratio,
        output_path=plot_path,
    )
    print(f"Saved histogram report to {plot_path}")
    
    grid = Grid(config_excel_path, verbose=args.verbose)
    data = Data(config_excel_path, data_dir=data_output_path, sheet_names=["load", "solar", "wind"])
    
    results, forecast_summaries, sample_indices = run_optimization(
        grid,
        data,
        T=T,
        perturbation_ratio=args.perturbation_ratio,
        num_samples=args.num_samples,
    )
    
    # into array
    for key in results["true"].keys():
        if "objective" not in key:
            for result in results.values():
                result[key] = np.concatenate(result[key], axis=0)
        else:
            for result in results.values():
                result[key] = np.array(result[key])
    
    if args.save_results:
        saving_dir = f"results/{args.name}"
        os.makedirs(saving_dir, exist_ok=True)
        with open(f"{saving_dir}/true_result.pkl", "wb") as f:
            pickle.dump(results["true"], f)
        with open(f"{saving_dir}/random_forecast_result.pkl", "wb") as f:
            pickle.dump(results["random"], f)
        with open(f"{saving_dir}/over_forecast_result.pkl", "wb") as f:
            pickle.dump(results["over"], f)
        with open(f"{saving_dir}/under_forecast_result.pkl", "wb") as f:
            pickle.dump(results["under"], f)
        with open(f"{saving_dir}/forecast_summaries.pkl", "wb") as f:
            pickle.dump(forecast_summaries, f)
        print(f"Saved results to {saving_dir}")

    _print_experiment_report(grid, results, forecast_summaries, sample_indices)
    
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, default="118_bus")
    parser.add_argument("--verbose", action="store_true", default=False)
    parser.add_argument("--perturbation-ratio", type=float, default=0.08)
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--save-results", action="store_true", default=False)
    args = parser.parse_args()
    
    main(args)
