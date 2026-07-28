"""Compare stored DiffAPQP forecast gradients against CvxpyLayers.

The saved gradients are with respect to the load, solar, and wind forecast
tensors supplied to the optimization layer. They are not gradients with
respect to the NN weights or the canonical APQP vectors q, b, and h.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from utils.accuracy_training import load_forecaster_checkpoint
from utils.experiment_setup import build_experiment_data, make_model
from utils.forecast_data import collate_forecast_samples


DEFAULT_RUN_DIR = Path("runs/256_2_0.005_32/dfl")
DEFAULT_CONFIG_PATH = Path("config/118bus/118_bus_exp.yaml")
FORECAST_GRADIENT_KEYS = {
    "Load": "load_grad",
    "Solar": "solar_grad",
    "Wind": "wind_grad",
}


@dataclass(frozen=True)
class GradientComparison:
    name: str
    reference_prefix: str
    candidate_prefix: str


COMPARISONS = (
    GradientComparison(
        name="Full KKT",
        reference_prefix="cvxpylayers_closed-loop_Clarabel",
        candidate_prefix="diffapqp_closed-loop_Clarabel_False_True_False",
    ),
    GradientComparison(
        name="Reduced KKT",
        reference_prefix="cvxpylayers_closed-loop_Clarabel",
        candidate_prefix="diffapqp_closed-loop_Clarabel_True_True_False",
    ),
    GradientComparison(
        name="Value function",
        reference_prefix="cvxpylayers_counterfactual_Clarabel",
        candidate_prefix="diffapqp_counterfactual_Clarabel_True_False",
    ),
)


def load_gradients(run_dir: Path, prefix: str) -> dict[str, dict[int, torch.Tensor]]:
    path = run_dir / f"{prefix}_dfl_gradient.pt"
    if not path.exists():
        raise FileNotFoundError(f"Stored gradient file not found: {path}")

    gradients = torch.load(path, map_location="cpu", weights_only=False)
    missing_keys = set(FORECAST_GRADIENT_KEYS.values()) - set(gradients)
    if missing_keys:
        raise KeyError(f"{path} is missing gradient keys: {sorted(missing_keys)}")
    return gradients


def common_sample_ids(
    reference: dict[int, torch.Tensor],
    candidate: dict[int, torch.Tensor],
) -> list[int]:
    # Preserve reference insertion order. The first entries correspond to the
    # first stored training batch.
    return [sample_id for sample_id in reference if sample_id in candidate]


def sample_cosine_similarities(
    reference: dict[int, torch.Tensor],
    candidate: dict[int, torch.Tensor],
    sample_ids: list[int],
    *,
    norm_epsilon: float,
    masks: dict[int, torch.Tensor] | None = None,
) -> np.ndarray:
    similarities = []
    for sample_id in sample_ids:
        reference_gradient = reference[sample_id].to(torch.double)
        candidate_gradient = candidate[sample_id].to(torch.double)
        if reference_gradient.shape != candidate_gradient.shape:
            raise ValueError(
                f"Gradient shape mismatch for sample {sample_id}: "
                f"{tuple(reference_gradient.shape)} vs "
                f"{tuple(candidate_gradient.shape)}"
            )

        if masks is not None:
            mask = masks[sample_id]
            if mask.shape != reference_gradient.shape:
                raise ValueError(
                    f"Mask shape mismatch for sample {sample_id}: "
                    f"{tuple(mask.shape)} vs {tuple(reference_gradient.shape)}"
                )
            reference_gradient = reference_gradient[mask]
            candidate_gradient = candidate_gradient[mask]

        reference_gradient = reference_gradient.reshape(-1)
        candidate_gradient = candidate_gradient.reshape(-1)
        if (
            reference_gradient.numel() == 0
            or candidate_gradient.numel() == 0
            or torch.linalg.vector_norm(reference_gradient).item() <= norm_epsilon
            or torch.linalg.vector_norm(candidate_gradient).item() <= norm_epsilon
        ):
            continue

        similarities.append(
            F.cosine_similarity(
                reference_gradient.unsqueeze(0),
                candidate_gradient.unsqueeze(0),
                dim=1,
                eps=norm_epsilon,
            ).item()
        )
    return np.asarray(similarities, dtype=float)


def summarize(values: np.ndarray) -> dict[str, float | int]:
    if values.size == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "p05": float("nan"),
        }
    return {
        "n": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "p05": float(np.percentile(values, 5)),
    }


def build_positive_renewable_masks(
    config_path: Path,
    checkpoint_path: Path,
    sample_ids: list[int],
    *,
    batch_size: int,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    config["device"] = "cpu"
    args = argparse.Namespace(**config)

    torch.manual_seed(args.random_seed)
    data = build_experiment_data(args)
    model = make_model(
        data.grid,
        data.rolling_dataset,
        T=args.T,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
    )
    load_forecaster_checkpoint(checkpoint_path, model)
    model.eval()

    sample_position = {
        start: position
        for position, start in enumerate(data.daily_dataset.sample_start_hour_indices)
    }
    solar_masks = {}
    wind_masks = {}
    with torch.no_grad():
        for first in range(0, len(sample_ids), batch_size):
            batch_ids = sample_ids[first:first + batch_size]
            samples = [
                data.daily_dataset[sample_position[sample_id]]
                for sample_id in batch_ids
            ]
            batch = collate_forecast_samples(samples)
            load_normalized, solar_normalized, wind_normalized = model(batch["context"])
            _, solar_forecast, wind_forecast = data.daily_dataset.denormalize_forecasts(
                load_normalized,
                solar_normalized,
                wind_normalized,
            )
            for row, sample_id in enumerate(batch_ids):
                solar_masks[sample_id] = (solar_forecast[row] > 0).cpu()
                wind_masks[sample_id] = (wind_forecast[row] > 0).cpu()
    return solar_masks, wind_masks


def format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [
        max(len(header), *(len(row[column]) for row in rows))
        for column, header in enumerate(headers)
    ]
    lines = [
        "  ".join(header.ljust(widths[index]) for index, header in enumerate(headers)),
        "  ".join("-" * width for width in widths),
    ]
    for row in rows:
        lines.append(
            "  ".join(
                cell.ljust(widths[index]) if index == 0 else cell.rjust(widths[index])
                for index, cell in enumerate(row)
            )
        )
    return "\n".join(lines)


def comparison_rows(
    run_dir: Path,
    sample_scope: str,
    positive_solar_masks: dict[int, torch.Tensor],
    positive_wind_masks: dict[int, torch.Tensor],
    *,
    batch_size: int,
    norm_epsilon: float,
) -> list[list[str]]:
    rows = []
    for comparison in COMPARISONS:
        reference = load_gradients(run_dir, comparison.reference_prefix)
        candidate = load_gradients(run_dir, comparison.candidate_prefix)

        resource_summaries = {}
        selected_count = None
        for resource, key in FORECAST_GRADIENT_KEYS.items():
            sample_ids = common_sample_ids(reference[key], candidate[key])
            if sample_scope == "first-batch":
                sample_ids = sample_ids[:batch_size]
            selected_count = len(sample_ids) if selected_count is None else selected_count
            masks = {
                "Solar": positive_solar_masks,
                "Wind": positive_wind_masks,
            }.get(resource)
            resource_summaries[resource] = summarize(
                sample_cosine_similarities(
                    reference[key],
                    candidate[key],
                    sample_ids,
                    norm_epsilon=norm_epsilon,
                    masks=masks,
                )
            )

        rows.append(
            [
                comparison.name,
                str(selected_count),
                f"{resource_summaries['Load']['mean']:.6f}",
                f"{resource_summaries['Load']['p05']:.6f}",
                f"{resource_summaries['Solar']['mean']:.6f}",
                f"{resource_summaries['Solar']['p05']:.6f}",
                f"{resource_summaries['Wind']['mean']:.6f}",
                f"{resource_summaries['Wind']['p05']:.6f}",
            ]
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare stored DiffAPQP forecast gradients against CvxpyLayers."
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--abl-checkpoint",
        type=Path,
        default=None,
        help="ABL checkpoint used to identify positive solar forecasts.",
    )
    parser.add_argument(
        "--scope",
        choices=("first-batch", "all", "both"),
        default="both",
        help="Samples included in the cosine-similarity summary.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--norm-epsilon", type=float, default=1e-12)
    args = parser.parse_args()
    checkpoint_path = args.abl_checkpoint or args.run_dir.parent / "forecaster_abl.pt"

    reference = load_gradients(args.run_dir, COMPARISONS[0].reference_prefix)
    sample_ids = list(reference["solar_grad"])
    positive_solar_masks, positive_wind_masks = build_positive_renewable_masks(
        args.config,
        checkpoint_path,
        sample_ids,
        batch_size=args.batch_size,
    )

    headers = [
        "DiffAPQP",
        "Samples",
        "Load mean",
        "Load p05",
        "Solar>0 mean",
        "Solar>0 p05",
        "Wind>0 mean",
        "Wind>0 p05",
    ]
    scopes = ("first-batch", "all") if args.scope == "both" else (args.scope,)
    for scope in scopes:
        title = (
            "FIRST BATCH OF FIRST DFL TRAINING EPOCH "
            f"(up to {args.batch_size} samples; before optimizer update; "
            "Clarabel for both methods)"
            if scope == "first-batch"
            else (
                "ALL COMMON TRAINING SAMPLES FROM FIRST DFL TRAINING EPOCH "
                "(Clarabel for both methods)"
            )
        )
        print(f"\n{title}")
        print("=" * len(title))
        print(
            format_table(
                headers,
                comparison_rows(
                    args.run_dir,
                    scope,
                    positive_solar_masks,
                    positive_wind_masks,
                    batch_size=args.batch_size,
                    norm_epsilon=args.norm_epsilon,
                ),
            )
        )

    print(
        "\nFull and reduced KKT use the closed-loop CvxpyLayers reference; "
        "the value-function row uses the counterfactual CvxpyLayers reference."
    )
    print(
        "p05 is the fifth percentile of per-sample cosine similarity. "
        "Samples with either gradient norm at or below the threshold are excluded."
    )
    print(
        "Solar and wind cosine similarities include only entries with a positive "
        "forecast from the shared ABL checkpoint."
    )
    print(
        "The first batch is the cleanest shared-initial-model comparison; "
        "for later samples, the fixed ABL positivity mask may differ from the "
        "evolving forecasts after preceding optimizer steps."
    )


if __name__ == "__main__":
    main()
