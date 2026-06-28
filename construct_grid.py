"""
Construct and test the grid configuration
"""

import numpy as np
import yaml
from cvxpy_summary import print_summary
from gridforge.config_io import update_grid_excel, update_grid_yaml_absolute_column
from gridforge.construct import construct_grid_config
from gridforge.data import load_bus_data_assignment, prepare_bus_data
from gridforge.opt import Data, Grid
from gridforge.plot import draw_grid_topology_interactive
from tqdm import tqdm

from optimization import build_dp_model
from utils.optimization import collect_variable_values


def rescale_line_limit(
    data: Data,
    grid: Grid,
    T: int,
    config_excel_path: str,
    config_yaml_path: str,
    config_yaml_output_path: str,
    random_seed: int = 404,
    skip_scale: int = 1,
) -> None:
    """
    - temporarily solve the DP problem across the dataset with soft power flow limit,
    - update ``RATE_A`` in the Excel config based on the realized branch flows.
    """
    
    print("="*50)
    print("Rescaling the line limit based on the data")
    print("="*50)
    
    np.random.seed(random_seed)
    
    # Start from a permissive line limit, solve the UC, and then shrink/expand
    # limits based on observed flows.
    pfmax = np.max(grid.core.gen.pmax) * np.ones(grid.nbranch)
    grid.core.branch.pmax = pfmax
    
    print("Initial branch power limit: ")
    print(f"Max: {np.max(grid.core.branch.pmax):.2f} MW")
    print(f"Min: {np.min(grid.core.branch.pmax):.2f} MW")
    
    m = build_dp_model(grid, T)
    
    ndata = data.get_series("load").shape[0]
    
    pf_values = []
    for idx in tqdm(range(0, ndata, T*skip_scale)):
        parameters = {
            "load_forecast": data.get_series("load")[idx:idx+T, :] / grid.baseMVA,
            "solar_forecast": data.get_series("solar")[idx:idx+T, :] / grid.baseMVA,
            "wind_forecast": data.get_series("wind")[idx:idx+T, :] / grid.baseMVA
        }
        
        prob = m.compile(**parameters)
        prob.solve(solver = "GUROBI")
        
        if idx == 0:
            print_summary(prob, include_entity_details=True)
        
        if prob.status != "optimal":
            raise RuntimeError(
                f"Line-limit dispatch failed at sample {idx} with status: {prob.status}"
            )
        var_dict = collect_variable_values(prob)
        pf_values.append(var_dict["pf"])
    
    pf_values = np.concatenate(np.abs(pf_values), axis=0)
    # max power flow per branch
    pf_max = np.clip(np.max(pf_values,axis=0) * np.random.uniform(0.9, 1.2, size=grid.nbranch), 0.1, None) * grid.baseMVA
    
    print("pf_max:")
    print(f"Max: {np.max(pf_max):.2f} MW")
    print(f"Min: {np.min(pf_max):.2f} MW")
    
    # Persist the tuned branch limit to both the generated Excel case and the
    # YAML source of truth.
    update_grid_excel(
        config_excel_path, {"branch": {"RATE_A": pf_max}},
    )
    update_grid_yaml_absolute_column(
        config_yaml_path,
        "branch",
        "RATE_A",
        pf_max,
        config_yaml_output_path,
    )

    print(f"Updated the line limit in {config_excel_path}")
    print(f"Updated the RATE_A rule in {config_yaml_output_path}")
    
def main(args):
    # Construct the grid
    config_dir = "config/118bus"
    config_yaml_path = f"{config_dir}/{args.name}.yaml"
    config_yaml_output_path = f"{config_dir}/{args.name}_resolved.yaml"
    config_excel_path = f"{config_dir}/{args.name}.xlsx"
    output_topology_path = f"{config_dir}/{args.name}.html"
    data_assignment_yaml_path = f"{config_dir}/{args.name}_data_assignment.yaml"
    data_assignment_yaml_output_path = f"data/{args.name}_data_assignment_resolved.yaml"
    
    # Experiment configuration
    exp_config_path = f"{config_dir}/{args.name}_exp.yaml"
    with open(exp_config_path, "r", encoding="utf-8") as file:
        exp_config = yaml.safe_load(file)
    random_seed = exp_config["random_seed"]
    T = exp_config["T"]
    
    source_data_dir = "data/bus_data"
    data_output_dir = f"data/{args.name}_data"
    
    if args.generate_new_grid:
        construct_grid_config(config_yaml_path, config_excel_path, random_seed=random_seed)
        draw_grid_topology_interactive(config_excel_path, output_topology_path)
        print(f"Constructed the grid configuration and saved to {config_excel_path} and {output_topology_path}")
    
    if args.assign_data:
        # Load the bus data assignment
        assignment_template = load_bus_data_assignment(data_assignment_yaml_path)
        
        assignment, _ = prepare_bus_data(
                grid_xlsx_path=config_excel_path,
                source_data_dir=source_data_dir,
                signals=assignment_template["signals"],
                output_data_dir=data_output_dir,
                resolved_assignment_path=data_assignment_yaml_output_path,
                random_seed=random_seed,
                verbose=args.verbose,
            ) # this step may take minutes to complete
        
        print(f"Saved resolved bus-data assignment to {data_assignment_yaml_output_path}")
    
    """
    Construct the Grid and Data classes
    """
    grid = Grid(config_excel_path, verbose=args.verbose)
    data = Data(config_excel_path, data_dir=data_output_dir, sheet_names=["load", "solar", "wind"])
    
    print("data class constructed:")
    print("data.get_series('load').shape: ", data.get_series("load").shape)
    print("data.get_series('solar').shape: ", data.get_series("solar").shape)
    print("data.get_series('wind').shape: ", data.get_series("wind").shape)
    
    """
    Rescale the line limit
    """
    if args.rescale_line_limit:
        rescale_line_limit(data, grid, T, config_excel_path, config_yaml_path,
                        config_yaml_output_path, random_seed=random_seed, skip_scale=args.skip_scale)
    
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, default="118_bus")
    parser.add_argument("--verbose", action="store_true", default=False)
    parser.add_argument("--generate-new-grid", action="store_true", default=False)
    parser.add_argument("--assign-data", action="store_true", default=False)
    parser.add_argument("--rescale-line-limit", action="store_true", default=False)
    parser.add_argument("--skip-scale", type=int, default=2)
    args = parser.parse_args()
    main(args)
