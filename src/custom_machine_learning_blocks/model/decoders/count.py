from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from custom_machine_learning_blocks.model.base.numerical import PiecewiseLinearEncoding


class ZeroInflatedGammaPoissonDecoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        size_factor_dim: int = 32,
        *,
        size_factor_min: float = 0.0,
        size_factor_max: float = 1.0,
    ) -> None:
        super().__init__()

        self.size_factor_encoding = PiecewiseLinearEncoding(
            embedding_dim=size_factor_dim,
            min_value=size_factor_min,
            max_value=size_factor_max,
        )

        self.network = nn.Sequential(
            nn.Linear(input_dim + size_factor_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

        self.zero_head = nn.Linear(hidden_dim, output_dim)
        self.mean_head = nn.Linear(hidden_dim, output_dim)
        self.variance_head = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        z: torch.Tensor,
        log_total_counts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        z:                [B, K, DIM]
        log_total_counts: [B]

        Returns:
            zero_logits: [B, K, N_GENES]
            mu:          [B, K, N_GENES]
            variance:    [B, K, N_GENES]
        """
        B, K, _ = z.shape

        size_factor = self.size_factor_encoding(
            log_total_counts.reshape(B, 1)
        ).expand(-1, K, -1)

        h = torch.cat([z, size_factor], dim=-1)
        h = self.network(h)

        zero_logits = self.zero_head(h).clamp(-15.0, 15.0)
        mu = F.softplus(self.mean_head(h)).clamp(1e-5, 1e4)
        variance = F.softplus(self.variance_head(h)).clamp(1e-4, 1e4)

        return zero_logits, mu, variance
