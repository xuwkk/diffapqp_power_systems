"""CNN forecaster used by both accuracy and decision-focused training."""

from __future__ import annotations

import torch
from torch import nn


class ContextForecastNet(nn.Module):
    """One shared CNN encoder with separate normalized forecast heads."""

    def __init__(
        self,
        *,
        T: int,
        n_context_bus: int,
        n_context_feature: int,
        n_load: int,
        n_solar: int,
        n_wind: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.T = T
        self.n_load = n_load
        self.n_solar = n_solar
        self.n_wind = n_wind

        num_layers = max(1, int(num_layers))
        layers: list[nn.Module] = []
        in_channels = n_context_feature
        for layer_idx in range(num_layers):
            out_channels = hidden_dim
            if num_layers > 1 and layer_idx == 0:
                out_channels = max(16, hidden_dim // 2)
            layers.extend([
                # the padding makes the time and bus dimensions unchanged after the convolution.
                nn.Conv2d(in_channels, out_channels, kernel_size=(3, 5), padding=(1, 2)),
                nn.ReLU(),
            ])
            in_channels = out_channels
        self.encoder = nn.Sequential(*layers)
        self.load_head = nn.Conv1d(hidden_dim, n_load, kernel_size=1)
        self.solar_head = nn.Conv1d(hidden_dim, n_solar, kernel_size=1)
        self.wind_head = nn.Conv1d(hidden_dim, n_wind, kernel_size=1)
        self._reset_output_heads()

    def _reset_output_heads(self) -> None:
        for head in [self.load_head, self.solar_head, self.wind_head]:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Input: (batch, T, context_bus, context_feature). Conv2d expects
        # channels first, so the feature dimension becomes the channel axis.
        # the context_feature is considered as the channel dimension.
        if context.ndim == 3:
            context = context.unsqueeze(0)
        x = context.permute(0, 3, 1, 2)  # (batch, context_feature, T, context_bus)
        # Encoder kernels scan over time and bus; bus pooling leaves one
        # hidden vector per time step for the per-asset 1x1 heads.
        z = self.encoder(x).mean(dim=3)  # (batch, hidden_dim, T, bus) -> (batch, hidden_dim, T)
        load = self.load_head(z).transpose(1, 2)  # (batch, n_load, T) -> (batch, T, n_load)
        solar = self.solar_head(z).transpose(1, 2)
        wind = self.wind_head(z).transpose(1, 2)
        return load, solar, wind
