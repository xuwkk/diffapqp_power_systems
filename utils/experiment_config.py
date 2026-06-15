from __future__ import annotations

import argparse

import torch
import yaml
from lao.utils import get_default_solver_args

DEFAULT_EXPERIMENT_CONFIG_PATH = "config/118_bus_exp.yaml"


def load_experiment_config(path: str = DEFAULT_EXPERIMENT_CONFIG_PATH) -> dict[str, object]:
    with open(path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    experiment_config = dict(config.get("experiment", {}))
    if "T" in config:
        experiment_config["T"] = config["T"]
    if "random_seed" in config:
        experiment_config["seed"] = config["random_seed"]
    return experiment_config


def add_common_accuracy_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=DEFAULT_EXPERIMENT_CONFIG_PATH)
    parser.add_argument("--device", default=None)


def build_accuracy_args(cli_args: argparse.Namespace) -> argparse.Namespace:
    config = load_experiment_config(cli_args.config)
    config["config"] = cli_args.config
    if cli_args.device is not None:
        config["device"] = cli_args.device
    return argparse.Namespace(**config)


def resolve_device(device_name: str | None) -> torch.device:
    if device_name is None or device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.")
        device_name = "cpu"
    return torch.device(device_name)


def build_solver_args(config: dict[str, object]) -> dict[str, object]:
    solver_input = str(config.get("solver", "Clarabel"))
    solver_lookup = {
        "clarabel": "Clarabel",
        "scs": "SCS",
    }
    solver = solver_lookup.get(solver_input.lower(), solver_input)
    args = get_default_solver_args(solver)
    args["solve_method"] = solver
    return args
