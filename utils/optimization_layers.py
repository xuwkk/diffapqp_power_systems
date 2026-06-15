from __future__ import annotations

import cvxpy as cp
import numpy as np
import torch
from cvxpylayers.torch import CvxpyLayer
from gridforge.opt import Grid

from optimization import build_dp_model, build_rd_model


def _problem_from_model(
    model,
    parameter_values: dict[str, np.ndarray],
    *,
    objective_scale: float = 1.0,
) -> cp.Problem:
    for name, value in parameter_values.items():
        if name not in model.params:
            raise ValueError(f"Parameter {name} not found in the model")
        model.params[name].value = value
    problem = cp.Problem(cp.Minimize(cp.sum(model.obj_terms) / objective_scale), model.constraints)
    if not problem.is_dcp():
        raise ValueError("Problem is not DCP")
    if not problem.is_dpp():
        raise ValueError("Problem is not DPP")
    return problem


def build_ed_layer(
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
    problem = _problem_from_model(model, zeros, objective_scale=objective_scale)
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


def build_rd_layer(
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
    problem = _problem_from_model(model, zeros, objective_scale=objective_scale)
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
            model.vars["ls"],
            model.vars["solarc"],
            model.vars["windc"],
            model.vars["pf"],
            model.vars["es"],
            model.vars["delta_pg_cost"],
        ],
    )
    return layer, model.vars


class TorchGridConstants:
    def __init__(self, grid: Grid, *, dtype: torch.dtype = torch.double, device: str = "cpu") -> None:
        self.base_mva = float(grid.baseMVA)
        kwargs = {"dtype": dtype, "device": device}
        self.gen_cost_second = torch.tensor(grid.gen.cost_second, **kwargs)
        self.gen_cost_first = torch.tensor(grid.gen.cost_first, **kwargs)
        self.solar_curtail_cost = torch.tensor(grid.solar.curtail_cost, **kwargs)
        self.wind_curtail_cost = torch.tensor(grid.wind.curtail_cost, **kwargs)
        self.load_shed_cost = torch.tensor(grid.load.shed_cost, **kwargs)
        self.gen_cost_es = torch.tensor(grid.gen.cost_es, **kwargs)


def _broadcast_cost_vector(coeff: torch.Tensor, target: torch.Tensor, name: str) -> torch.Tensor:
    if target.shape[-1] != coeff.numel():
        raise ValueError(
            f"{name} has length {coeff.numel()}, but target last dimension is {target.shape[-1]}"
        )
    return coeff.reshape((1,) * (target.ndim - 1) + (coeff.numel(),))


def recompute_rd_cost(
    constants: TorchGridConstants,
    pg: torch.Tensor,
    delta_pg: torch.Tensor,
    ls: torch.Tensor,
    solarc: torch.Tensor,
    windc: torch.Tensor,
    es: torch.Tensor,
    delta_pg_cost: torch.Tensor,
) -> torch.Tensor:
    pg_actual = pg + delta_pg
    base = constants.base_mva
    gen_quad = _broadcast_cost_vector(constants.gen_cost_second * base**2, pg_actual, "gen_cost_second")
    gen_linear = _broadcast_cost_vector(constants.gen_cost_first * base, pg_actual, "gen_cost_first")
    solar_curtail = _broadcast_cost_vector(
        constants.solar_curtail_cost * base,
        solarc,
        "solar_curtail_cost",
    )
    wind_curtail = _broadcast_cost_vector(
        constants.wind_curtail_cost * base,
        windc,
        "wind_curtail_cost",
    )
    load_shed = _broadcast_cost_vector(constants.load_shed_cost * base, ls, "load_shed_cost")
    storage = _broadcast_cost_vector(constants.gen_cost_es * base, es, "gen_cost_es")
    return (
        torch.sum(gen_quad * pg_actual**2)
        + torch.sum(gen_linear * pg_actual)
        + torch.sum(solar_curtail * solarc)
        + torch.sum(wind_curtail * windc)
        + torch.sum(load_shed * ls)
        + torch.sum(storage * es)
        + torch.sum(delta_pg_cost)
    )
