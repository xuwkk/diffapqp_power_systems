"""Dataset utilities for context-window forecasting samples."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from gridforge.opt import Data

# Context features are shared by the three forecast heads. Calendar sin/cos
# columns are already bounded and meaningful in their native scale.
CONTEXT_COLUMNS = [
    "Weekday_sin",
    "Weekday_cos",
    "Hour_sin",
    "Hour_cos",
    "Temperature (k)",
    "Shortwave Radiation (w/m2)",
    "Longwave Radiation (w/m2)",
    "Zonal Wind Speed (m/s)",
    "Meridional Wind Speed (m/s)",
    "Wind Speed (m/s)",
]
CALENDAR_CONTEXT_COLUMNS = {"Weekday_sin", "Weekday_cos", "Hour_sin", "Hour_cos"}


@dataclass
class ForecastSample:
    # Global hour where this T-hour sample starts; this stays stable after Subset.
    sample_start_hour_index: int
    context: torch.Tensor
    load: torch.Tensor
    solar: torch.Tensor
    wind: torch.Tensor
    load_normalized: torch.Tensor
    solar_normalized: torch.Tensor
    wind_normalized: torch.Tensor


class ContextWindowDataset:
    """Context-only rolling or daily T-hour dataset."""

    def __init__(
        self,
        grid_xlsx_path: str,
        data_dir: str,
        *,
        T: int = 24,
        rolling: bool = True,
        dtype: torch.dtype = torch.double,
    ) -> None:
        self.T = T
        self.dtype = dtype
        # data: (time, bus, feature+target)
        self.data = Data(grid_xlsx_path, data_dir=data_dir, sheet_names=["load", "solar", "wind"])

        raw_context = np.stack([self.data.get_column(column) for column in CONTEXT_COLUMNS], axis=2)  # (time, bus, feature)
        self.context_mean, self.context_std = self._array_stats(raw_context, axis=(0, 1))  # (no_feature, )
        calendar_indices = [
            idx for idx, column in enumerate(CONTEXT_COLUMNS) if column in CALENDAR_CONTEXT_COLUMNS
        ]
        self.context_mean[:, :, calendar_indices] = 0.0  # do not normalize calendar features
        self.context_std[:, :, calendar_indices] = 1.0
        self.context = self._normalize_array(raw_context, self.context_mean, self.context_std)

        self.load = self.data.get_series("load")
        self.solar = self.data.get_series("solar")
        self.wind = self.data.get_series("wind")
        self.load_mean, self.load_std = self._array_stats(self.load, axis=0)
        self.solar_mean, self.solar_std = self._array_stats(self.solar, axis=0)
        self.wind_mean, self.wind_std = self._array_stats(self.wind, axis=0)
        self.load_normalized = self._normalize_array(self.load, self.load_mean, self.load_std)
        self.solar_normalized = self._normalize_array(self.solar, self.solar_mean, self.solar_std)
        self.wind_normalized = self._normalize_array(self.wind, self.wind_mean, self.wind_std)

        ndata = self.load.shape[0]
        # Rolling data uses every possible start hour; daily data uses 0, T, 2T, ...
        step = 1 if rolling else T
        self.sample_start_hour_indices = list(range(0, ndata - T + 1, step))

    def __len__(self) -> int:
        return len(self.sample_start_hour_indices)

    @staticmethod
    def _array_stats(
        values: np.ndarray,
        axis: int | tuple[int, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        mean = values.mean(axis=axis, keepdims=True)
        std = values.std(axis=axis, keepdims=True)
        std = np.where(std < 1e-6, 1.0, std)
        return mean, std

    @staticmethod
    def _normalize_array(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        return (values - mean) / std

    @staticmethod
    def _normalize_tensor(
        values: torch.Tensor,
        mean: np.ndarray,
        std: np.ndarray,
    ) -> torch.Tensor:
        mean_tensor = torch.as_tensor(mean, dtype=values.dtype, device=values.device)
        std_tensor = torch.as_tensor(std, dtype=values.dtype, device=values.device)
        return (values - mean_tensor) / std_tensor

    @staticmethod
    def _denormalize_tensor(
        values: torch.Tensor,
        mean: np.ndarray,
        std: np.ndarray,
    ) -> torch.Tensor:
        mean_tensor = torch.as_tensor(mean, dtype=values.dtype, device=values.device)
        std_tensor = torch.as_tensor(std, dtype=values.dtype, device=values.device)
        return values * std_tensor + mean_tensor

    def denormalize_forecasts(
        self,
        load_normalized: torch.Tensor,
        solar_normalized: torch.Tensor,
        wind_normalized: torch.Tensor,
        *,
        nonnegative: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        load = self._denormalize_tensor(load_normalized, self.load_mean, self.load_std)
        solar = self._denormalize_tensor(solar_normalized, self.solar_mean, self.solar_std)
        wind = self._denormalize_tensor(wind_normalized, self.wind_mean, self.wind_std)
        if nonnegative:
            load = torch.clamp_min(load, 0.0)
            solar = torch.clamp_min(solar, 0.0)
            wind = torch.clamp_min(wind, 0.0)
        return load, solar, wind

    def normalize_forecasts(
        self,
        load: torch.Tensor,
        solar: torch.Tensor,
        wind: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self._normalize_tensor(load, self.load_mean, self.load_std),
            self._normalize_tensor(solar, self.solar_mean, self.solar_std),
            self._normalize_tensor(wind, self.wind_mean, self.wind_std),
        )

    def __getitem__(self, index: int) -> ForecastSample:
        # DataLoader/Subset pass a positional index here; the returned sample
        # carries the corresponding global start-hour label separately.
        start = self.sample_start_hour_indices[index]
        end = start + self.T
        return ForecastSample(
            sample_start_hour_index=start,
            context=torch.tensor(self.context[start:end], dtype=self.dtype), # (T, bus, feature)
            load=torch.tensor(self.load[start:end], dtype=self.dtype),       # (T, bus, no_load)
            solar=torch.tensor(self.solar[start:end], dtype=self.dtype),
            wind=torch.tensor(self.wind[start:end], dtype=self.dtype),
            load_normalized=torch.tensor(self.load_normalized[start:end], dtype=self.dtype),
            solar_normalized=torch.tensor(self.solar_normalized[start:end], dtype=self.dtype),
            wind_normalized=torch.tensor(self.wind_normalized[start:end], dtype=self.dtype),
        )


def collate_forecast_samples(samples: list[ForecastSample]) -> dict[str, torch.Tensor]:
    # Keep the dict format expected by the training/evaluation loops.
    return {
        "sample_start_hour_index": torch.tensor(
            [sample.sample_start_hour_index for sample in samples],
            dtype=torch.long,
        ),
        "context": torch.stack([sample.context for sample in samples]),
        "load": torch.stack([sample.load for sample in samples]),
        "solar": torch.stack([sample.solar for sample in samples]),
        "wind": torch.stack([sample.wind for sample in samples]),
        "load_normalized": torch.stack([sample.load_normalized for sample in samples]),
        "solar_normalized": torch.stack([sample.solar_normalized for sample in samples]),
        "wind_normalized": torch.stack([sample.wind_normalized for sample in samples]),
    }
