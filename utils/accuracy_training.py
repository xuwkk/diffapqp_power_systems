from __future__ import annotations

import csv
import copy
from pathlib import Path
from typing import Callable

import torch
from torch.utils.data import DataLoader

from utils.forecast_data import ContextWindowDataset
from utils.forecast_model import ContextForecastNet
from utils.reporting import FORECAST_ITEMS

ACCURACY_HISTORY_FIELDS = [
    "epoch",
    "split",
    "item",
    "norm_mse",
    "norm_mape",
    "mw_mse",
    "mw_mape",
    "is_best_val",
]


def metric_pair(
    pred: torch.Tensor,
    true: torch.Tensor,
    *,
    min_mape_true: float = 1e-6,
) -> dict[str, torch.Tensor]:
    mape_mask = torch.abs(true) > min_mape_true
    if torch.any(mape_mask):
        mape = torch.mean(torch.abs(pred[mape_mask] - true[mape_mask]) / torch.abs(true[mape_mask]))
    else:
        mape = torch.zeros((), dtype=pred.dtype, device=pred.device)
    return {
        "mse": torch.mean((pred - true) ** 2),
        "mape": mape,
    }


def forecast_metric_table(
    load_pred: torch.Tensor,
    solar_pred: torch.Tensor,
    wind_pred: torch.Tensor,
    load_true: torch.Tensor,
    solar_true: torch.Tensor,
    wind_true: torch.Tensor,
    *,
    min_mape_true: float = 1e-6,
) -> dict[str, dict[str, torch.Tensor]]:
    table = {
        "load": metric_pair(load_pred, load_true, min_mape_true=min_mape_true),
        "solar": metric_pair(solar_pred, solar_true, min_mape_true=min_mape_true),
        "wind": metric_pair(wind_pred, wind_true, min_mape_true=min_mape_true),
    }
    table["avg"] = {
        "mse": sum(table[item]["mse"] for item in FORECAST_ITEMS) / len(FORECAST_ITEMS),
        "mape": sum(table[item]["mape"] for item in FORECAST_ITEMS) / len(FORECAST_ITEMS),
    }
    return table


def zero_metric_totals() -> dict[str, dict[str, float]]:
    return {item: {"mse": 0.0, "mape": 0.0} for item in (*FORECAST_ITEMS, "avg")}


def add_metric_totals(
    totals: dict[str, dict[str, float]],
    table: dict[str, dict[str, torch.Tensor]],
) -> None:
    for item in totals:
        totals[item]["mse"] += float(table[item]["mse"].detach())
        totals[item]["mape"] += float(table[item]["mape"].detach())


def average_metric_totals(
    totals: dict[str, dict[str, float]],
    count: int,
) -> dict[str, dict[str, float]]:
    denom = max(count, 1)
    return {
        item: {
            "mse": values["mse"] / denom,
            "mape": values["mape"] / denom,
        }
        for item, values in totals.items()
    }


def move_batch_to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {name: value.to(device) for name, value in batch.items()}


def forecast_predictions_and_metrics(
    model: ContextForecastNet,
    dataset: ContextWindowDataset,
    batch: dict[str, torch.Tensor],
) -> tuple[
    dict[str, dict[str, torch.Tensor]],
    dict[str, dict[str, torch.Tensor]],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]:
    load_pred_raw, solar_pred_raw, wind_pred_raw = model(batch["context"])
    load_pred_mw, solar_pred_mw, wind_pred_mw = dataset.denormalize_forecasts(
        load_pred_raw,
        solar_pred_raw,
        wind_pred_raw,
    )
    
    # because the denormalize forecasts are clamped, we normalize again to have the matched results
    load_pred_norm, solar_pred_norm, wind_pred_norm = dataset.normalize_forecasts(
        load_pred_mw,
        solar_pred_mw,
        wind_pred_mw,
    )
    normalized_metrics = forecast_metric_table(
        load_pred_norm,
        solar_pred_norm,
        wind_pred_norm,
        batch["load_normalized"],
        batch["solar_normalized"],
        batch["wind_normalized"],
    )
    mw_metrics = forecast_metric_table(
        load_pred_mw,
        solar_pred_mw,
        wind_pred_mw,
        batch["load"],
        batch["solar"],
        batch["wind"],
        min_mape_true=1e-3,
    )
    return normalized_metrics, mw_metrics, (load_pred_mw, solar_pred_mw, wind_pred_mw)


def train_accuracy_epoch(
    model: ContextForecastNet,
    dataset: ContextWindowDataset,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    model.train()
    normalized_totals = zero_metric_totals()
    mw_totals = zero_metric_totals()
    count = 0
    device = next(model.parameters()).device
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad()
        normalized_metrics, mw_metrics, _ = forecast_predictions_and_metrics(
            model,
            dataset,
            batch,
        )
        normalized_metrics["avg"]["mse"].backward()  # averaged MSE loss over normalized forecasts
        optimizer.step()
        add_metric_totals(normalized_totals, normalized_metrics)
        add_metric_totals(mw_totals, mw_metrics)
        count += 1
    return average_metric_totals(normalized_totals, count), average_metric_totals(mw_totals, count)


@torch.no_grad()
def evaluate_accuracy(
    model: ContextForecastNet,
    dataset: ContextWindowDataset,
    loader: DataLoader,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    model.eval()
    normalized_totals = zero_metric_totals()
    mw_totals = zero_metric_totals()
    count = 0
    device = next(model.parameters()).device
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        normalized_metrics, mw_metrics, _ = forecast_predictions_and_metrics(
            model,
            dataset,
            batch,
        )
        add_metric_totals(normalized_totals, normalized_metrics)
        add_metric_totals(mw_totals, mw_metrics)
        count += 1
    return average_metric_totals(normalized_totals, count), average_metric_totals(mw_totals, count)


def initialize_accuracy_history(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=ACCURACY_HISTORY_FIELDS)
        writer.writeheader()


def append_accuracy_history(
    path: Path,
    *,
    epoch: int,
    split: str,
    metrics: tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]],
    is_best_val: bool = False,
) -> None:
    normalized_metrics, mw_metrics = metrics
    with open(path, "a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=ACCURACY_HISTORY_FIELDS)
        for item in (*FORECAST_ITEMS, "avg"):
            writer.writerow({
                "epoch": epoch,
                "split": split,
                "item": item,
                "norm_mse": normalized_metrics[item]["mse"],
                "norm_mape": normalized_metrics[item]["mape"],
                "mw_mse": mw_metrics[item]["mse"],
                "mw_mape": mw_metrics[item]["mape"],
                "is_best_val": int(is_best_val and split == "val" and item == "avg"),
            })


def fit_accuracy_model(
    model: ContextForecastNet,
    dataset: ContextWindowDataset,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    epochs: int,
    early_stop_patience: int | None = None,
    history_path: Path | None = None,
    on_epoch_end: Callable[
        [int, tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]], tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]],
        None,
    ] | None = None,
) -> dict[str, object]:
    if history_path is not None:
        initialize_accuracy_history(history_path)  # history save to csv file

    best_val_norm_mse = float("inf")
    best_epoch = 0
    best_train_metrics = None
    best_val_metrics = None
    best_state_dict = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    stopped_epoch = epochs

    for epoch in range(epochs):
        train_metrics = train_accuracy_epoch(model, dataset, train_loader, optimizer)
        val_metrics = evaluate_accuracy(model, dataset, val_loader)
        val_norm_mse = val_metrics[0]["avg"]["mse"]
        is_best_val = val_norm_mse < best_val_norm_mse

        if history_path is not None:
            append_accuracy_history(
                history_path,
                epoch=epoch + 1,
                split="train",
                metrics=train_metrics,
            )
            append_accuracy_history(
                history_path,
                epoch=epoch + 1,
                split="val",
                metrics=val_metrics,
                is_best_val=is_best_val,
            )

        if on_epoch_end is not None:
            on_epoch_end(epoch + 1, train_metrics, val_metrics)

        if is_best_val:
            best_val_norm_mse = val_norm_mse
            best_epoch = epoch + 1
            best_train_metrics = train_metrics
            best_val_metrics = val_metrics
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if early_stop_patience and epochs_without_improvement >= early_stop_patience:
            stopped_epoch = epoch + 1
            break

    return {
        "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch,
        "best_state_dict": best_state_dict,
        "best_train_metrics": best_train_metrics,
        "best_val_metrics": best_val_metrics,
        "best_val_norm_mse": best_val_norm_mse,
    }


def save_forecaster_checkpoint(
    path: Path,
    model: ContextForecastNet,
    args,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "forecaster_state_dict": model.state_dict(),
        "args": vars(args),
    }
    torch.save(checkpoint, path)


def load_forecaster_checkpoint(path: Path, model: ContextForecastNet) -> dict[str, object]:
    checkpoint = torch.load(path, map_location="cpu")
    state_dict = checkpoint.get("forecaster_state_dict", checkpoint.get("model_state_dict"))
    if state_dict is None:
        raise KeyError(f"No forecaster_state_dict found in {path}")
    model.load_state_dict(state_dict)
    return checkpoint
