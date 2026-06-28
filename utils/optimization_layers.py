"""CVXPY, cvxpylayers, DiffAPQP, and Torch cost bridges for ED/RD models."""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import torch
from cvxpylayers.torch import CvxpyLayer
from gridforge.opt import Grid
from lao import Layer as DiffAPQPLayer
from lao import ValueFuncLayer as DiffAPQPValueLayer

from utils.optimization import build_dp_model, build_rd_model


def cvxpy_solve_args(solver_args: dict[str, object]) -> dict[str, object]:
    args = dict(solver_args)
    solve_method = str(args.pop("solve_method", "Clarabel"))
    solver_lookup = {
        "clarabel": cp.CLARABEL,
        "scs": cp.SCS,
    }
    args["solver"] = solver_lookup.get(solve_method.lower(), solve_method.upper())
    return args


def _build_cvxpy_from_model(
    model,
    parameter_values: dict[str, np.ndarray],
    *,
    objective_scale: float = 1.0,
) -> cp.Problem:
    # Set dummy parameter values before DCP/DPP checks so CVXPY can canonicalize
    # the same problem shape used by cvxpylayers and DiffAPQP.
    for name, value in parameter_values.items():
        if name not in model.params:
            raise ValueError(f"Parameter {name} not found in the model")
        model.params[name].value = value
    # Objective scaling improves cone-layer numerics; downstream cost reporting
    # recomputes the original unscaled RD objective in Torch.
    problem = cp.Problem(cp.Minimize(cp.sum(model.obj_terms) / objective_scale), model.constraints)
    if not problem.is_dcp():
        raise ValueError("Problem is not DCP")
    if not problem.is_dpp():
        raise ValueError("Problem is not DPP")
    return problem


def build_ed_cvxpylayers(
    grid: Grid,
    T: int,
    *,
    objective_scale: float = 1.0,
) -> tuple[CvxpyLayer, dict[str, cp.Variable]]:
    model = build_dp_model(grid, T)
    zeros = {
        "load_forecast": np.zeros((T, grid.load.n)),
        "solar_forecast": np.zeros((T, grid.solar.n)),
        "wind_forecast": np.zeros((T, grid.wind.n)),
    }
    problem = _build_cvxpy_from_model(model, zeros, objective_scale=objective_scale)
    layer = CvxpyLayer(
        problem,
        parameters=[
            model.params["load_forecast"],
            model.params["solar_forecast"],
            model.params["wind_forecast"],
        ],
        variables=[
            model.vars["pg"],
            model.vars["ls"],
            model.vars["solarc"],
            model.vars["windc"],
            model.vars["pf"],
            model.vars["es"],
        ],
    )
    return layer, model.vars


def build_rd_cvxpylayers(
    grid: Grid,
    T: int,
    *,
    objective_scale: float = 1.0,
) -> tuple[CvxpyLayer, dict[str, cp.Variable]]:
    model = build_rd_model(grid, T)
    zeros = {
        "load": np.zeros((T, grid.load.n)),
        "solar": np.zeros((T, grid.solar.n)),
        "wind": np.zeros((T, grid.wind.n)),
        "pg": np.zeros((T, grid.gen.n)),
    }
    problem = _build_cvxpy_from_model(model, zeros, objective_scale=objective_scale)
    layer = CvxpyLayer(
        problem,
        parameters=[
            model.params["load"],
            model.params["solar"],
            model.params["wind"],
            model.params["pg"],
        ],
        variables=[
            model.vars["delta_pg"],
            model.vars["delta_pg_up"],
            model.vars["delta_pg_down"],
            model.vars["ls"],
            model.vars["solarc"],
            model.vars["windc"],
            model.vars["pf"],
            model.vars["es"],
        ],
    )
    return layer, model.vars

def build_value_diffapqp(
    grid: Grid,
    T: int,
    *,
    objective_scale: float = 1.0,
    max_n_cores: int = 104,
):
    # build the value layer using diffapqp
    # the value layer directly return the optimal value of the problem
    
    model = build_dp_model(grid, T)
    zeros = {
        "load_forecast": np.zeros((T, grid.load.n)),
        "solar_forecast": np.zeros((T, grid.solar.n)),
        "wind_forecast": np.zeros((T, grid.wind.n)),
    }
    problem = _build_cvxpy_from_model(model, zeros, objective_scale=objective_scale)
    return DiffAPQPValueLayer(problem, max_n_cores=max_n_cores)

def build_ed_diffapqp(
    grid: Grid,
    T: int,
    *,
    objective_scale: float = 1.0,
    max_n_cores: int = 104,
) -> DiffAPQPLayer:
    model = build_dp_model(grid, T)
    zeros = {
        "load_forecast": np.zeros((T, grid.load.n)),
        "solar_forecast": np.zeros((T, grid.solar.n)),
        "wind_forecast": np.zeros((T, grid.wind.n)),
    }
    problem = _build_cvxpy_from_model(model, zeros, objective_scale=objective_scale)
    return DiffAPQPLayer(problem, max_n_cores=max_n_cores)


def build_rd_diffapqp(
    grid: Grid,
    T: int,
    *,
    objective_scale: float = 1.0,
    max_n_cores: int = 104,
) -> DiffAPQPLayer:
    model = build_rd_model(grid, T)
    zeros = {
        "load": np.zeros((T, grid.load.n)),
        "solar": np.zeros((T, grid.solar.n)),
        "wind": np.zeros((T, grid.wind.n)),
        "pg": np.zeros((T, grid.gen.n)),
    }
    problem = _build_cvxpy_from_model(model, zeros, objective_scale=objective_scale)
    return DiffAPQPLayer(problem, max_n_cores=max_n_cores)


def _extract_values(variables: dict[str, cp.Variable]) -> dict[str, np.ndarray]:
    return {name: np.asarray(variable.value) for name, variable in variables.items()}


def solve_ed_cvxpy(
    grid: Grid,
    T: int,
    load_forecast: np.ndarray,
    solar_forecast: np.ndarray,
    wind_forecast: np.ndarray,
    solver_args: dict[str, object],
) -> dict[str, object]:
    model = build_dp_model(grid, T)
    problem = _build_cvxpy_from_model(
        model,
        {
            "load_forecast": load_forecast,
            "solar_forecast": solar_forecast,
            "wind_forecast": wind_forecast,
        },
    )
    problem.solve(**cvxpy_solve_args(solver_args))
    return {
        "cost": float(problem.value),
        "status": problem.status,
        "variables": _extract_values(model.vars),
    }


def solve_rd_cvxpy(
    grid: Grid,
    T: int,
    load: np.ndarray,
    solar: np.ndarray,
    wind: np.ndarray,
    pg: np.ndarray,
    solver_args: dict[str, object],
) -> dict[str, object]:
    model = build_rd_model(grid, T)
    problem = _build_cvxpy_from_model(
        model,
        {
            "load": load,
            "solar": solar,
            "wind": wind,
            "pg": pg,
        },
    )
    problem.solve(**cvxpy_solve_args(solver_args))
    return {
        "cost": float(problem.value),
        "status": problem.status,
        "variables": _extract_values(model.vars),
    }


class TorchGridConstants:
    """Torch copies of grid constants used for differentiable cost recomputation."""

    def __init__(self, grid: Grid, *, dtype: torch.dtype = torch.double, device: str = "cpu") -> None:
        self.base_mva = float(grid.baseMVA)
        kwargs = {"dtype": dtype, "device": device}
        self.gen_cost_second = torch.tensor(grid.gen.cost_second, **kwargs)
        self.gen_cost_first = torch.tensor(grid.gen.cost_first, **kwargs)
        self.solar_curtail_cost = torch.tensor(grid.solar.curtail_cost, **kwargs)
        self.wind_curtail_cost = torch.tensor(grid.wind.curtail_cost, **kwargs)
        self.load_shed_cost = torch.tensor(grid.load.shed_cost, **kwargs)
        self.gen_cost_es = torch.tensor(grid.gen.cost_es, **kwargs)
        self.cost_delta_rd_up = torch.tensor(grid.gen.cost_delta_rd_up, **kwargs)
        self.cost_delta_rd_down = torch.tensor(grid.gen.cost_delta_rd_down, **kwargs)


def _broadcast_cost_vector(coeff: torch.Tensor, target: torch.Tensor, name: str) -> torch.Tensor:
    # Cost vectors are asset-indexed; reshape them to broadcast across batch/time.
    if target.shape[-1] != coeff.numel():
        raise ValueError(
            f"{name} has length {coeff.numel()}, but target last dimension is {target.shape[-1]}"
        )
    return coeff.reshape((1,) * (target.ndim - 1) + (coeff.numel(),))


def recompute_ed_cost(
    constants: TorchGridConstants,
    pg: torch.Tensor,       # (batch_size, T, n_gen)
    ls: torch.Tensor,
    solarc: torch.Tensor,
    windc: torch.Tensor,
    es: torch.Tensor,
) -> torch.Tensor:
    
    # return the cost of economic dispatch problem
    base = constants.base_mva
    gen_quad = _broadcast_cost_vector(constants.gen_cost_second * base**2, pg, "gen_cost_second")
    gen_linear = _broadcast_cost_vector(constants.gen_cost_first * base, pg, "gen_cost_first")
    solar_curtail = _broadcast_cost_vector(constants.solar_curtail_cost * base, solarc, "solar_curtail_cost")
    wind_curtail = _broadcast_cost_vector(constants.wind_curtail_cost * base, windc, "wind_curtail_cost")
    load_shed = _broadcast_cost_vector(constants.load_shed_cost * base, ls, "load_shed_cost")
    storage = _broadcast_cost_vector(constants.gen_cost_es * base, es, "gen_cost_es")
    
    return (torch.sum(gen_quad * pg**2, dim=(1,2)) 
            + torch.sum(gen_linear * pg, dim=(1,2)) 
            + torch.sum(solar_curtail * solarc, dim=(1,2)) 
            + torch.sum(wind_curtail * windc, dim=(1,2)) 
            + torch.sum(load_shed * ls, dim=(1,2)) 
            + torch.sum(storage * es, dim=(1,2))) # sum over the time and asset dimension, return the cost per sample
        
def recompute_rd_cost(
    constants: TorchGridConstants,
    pg: torch.Tensor,       # (batch_size, T, n_gen)
    delta_pg: torch.Tensor,
    delta_pg_up: torch.Tensor,
    delta_pg_down: torch.Tensor,
    ls: torch.Tensor,
    solarc: torch.Tensor,
    windc: torch.Tensor,
    es: torch.Tensor,
) -> torch.Tensor:
    
    # RD layer objective may be scaled for solve stability, so training/eval use
    # this unscaled physical-cost expression for the actual end-to-end loss.
    
    pg_actual = pg + delta_pg
    base = constants.base_mva
    gen_quad = _broadcast_cost_vector(constants.gen_cost_second * base**2, pg_actual, "gen_cost_second")
    gen_linear = _broadcast_cost_vector(constants.gen_cost_first * base, pg_actual, "gen_cost_first")
    solar_curtail = _broadcast_cost_vector(constants.solar_curtail_cost * base, solarc, "solar_curtail_cost")
    wind_curtail = _broadcast_cost_vector(constants.wind_curtail_cost * base, windc, "wind_curtail_cost")
    load_shed = _broadcast_cost_vector(constants.load_shed_cost * base, ls, "load_shed_cost")
    storage = _broadcast_cost_vector(constants.gen_cost_es * base, es, "gen_cost_es")
    delta_up = _broadcast_cost_vector(constants.cost_delta_rd_up * base, delta_pg_up, "cost_delta_rd_up")
    delta_down = _broadcast_cost_vector(constants.cost_delta_rd_down * base, delta_pg_down, "cost_delta_rd_down")
    
    return (
        torch.sum(gen_quad * pg_actual**2, dim=(1,2))
        + torch.sum(gen_linear * pg_actual, dim=(1,2))
        + torch.sum(solar_curtail * solarc, dim=(1,2))
        + torch.sum(wind_curtail * windc, dim=(1,2))
        + torch.sum(load_shed * ls, dim=(1,2))
        + torch.sum(storage * es, dim=(1,2))
        + torch.sum(delta_up * delta_pg_up, dim=(1,2))
        + torch.sum(delta_down * delta_pg_down, dim=(1,2))
    )  # sum over the time and asset dimension, return the cost per sample
