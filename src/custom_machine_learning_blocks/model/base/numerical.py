
import torch
from torch import nn
import torch.nn.functional as F


class PeriodicLinearReLU(nn.Module):
    def __init__(
        self,
        num_features: int,
        embedding_dim: int,
        num_frequencies: int = 16,
        frequency_scale: float = 1.0,
    ):
        super().__init__()

        self.num_features = num_features
        self.num_frequencies = num_frequencies

        # Independent trainable frequencies for each feature.
        self.frequencies = nn.Parameter(
            torch.randn(num_features, num_frequencies) * frequency_scale
        )

        # Independent Linear projection for each feature.
        self.projections = nn.ModuleList([
            nn.Linear(2 * num_frequencies, embedding_dim)
            for _ in range(num_features)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (..., F)

        Returns:
            (..., F, D)
        """
        if x.shape[-1] != self.num_features:
            raise ValueError(
                f"Expected {self.num_features} features, got {x.shape[-1]}"
            )

        # (..., F, K)
        angles = 2 * torch.pi * x.unsqueeze(-1) * self.frequencies

        # (..., F, 2K)
        periodic = torch.cat(
            [torch.sin(angles), torch.cos(angles)],
            dim=-1,
        )

        # Project each feature independently.
        embeddings = [
            torch.relu(self.projections[i](periodic[..., i, :]))
            for i in range(self.num_features)
        ]

        # (..., F, D)
        return torch.stack(embeddings, dim=-2)


class PiecewiseLinearEncoding(nn.Module):

    def __init__(
        self,
        num_knots=32,
        embedding_dim=16,
        min_value=0.0,
        max_value=1.0,
    ):
        super().__init__()

        self.register_buffer(
            "knots",
            torch.linspace(min_value, max_value, num_knots),
        )

        self.embeddings = nn.Parameter(
            torch.randn(num_knots, embedding_dim) * 0.02
        )

    def forward(self, x):
        # x: (...,)

        # Find interval.
        idx = torch.searchsorted(self.knots, x.contiguous())
        idx = idx.clamp(1, len(self.knots) - 1)

        left = self.knots[idx - 1]
        right = self.knots[idx]

        # Interpolation coefficient.
        alpha = (x - left) / (right - left)

        # Interpolate embeddings.
        e0 = self.embeddings[idx - 1]
        e1 = self.embeddings[idx]

        return (
            (1 - alpha.unsqueeze(-1)) * e0
            + alpha.unsqueeze(-1) * e1
        )



class LearnableRoPE(nn.Module):
    def __init__(self, head_dim, base=10000):
        super().__init__()

        assert head_dim % 2 == 0

        inv_freq = 1.0 / (
            base ** (
                torch.arange(0, head_dim, 2).float() / head_dim
            )
        )

        self.log_freq = nn.Parameter(inv_freq.log())

    def forward(self, x, magnitude):
        """
        x:         [..., seq_len, head_dim]
        magnitude: [..., seq_len]
        """

        freq = self.log_freq.exp()

        angles = magnitude.unsqueeze(-1) * freq

        cos = angles.cos()
        sin = angles.sin()

        x1 = x[..., 0::2]
        x2 = x[..., 1::2]

        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos

        return torch.stack(
            (out1, out2), dim=-1
        ).flatten(-2)



class RoPE(nn.Module):
    def __init__(
        self,
        head_dim: int,
        base: float = 10000,
        learnable: bool = False,
    ):
        super().__init__()

        assert head_dim % 2 == 0

        inv_freq = base ** (
            -torch.arange(0, head_dim, 2).float() / head_dim
        )

        if learnable:
            self.log_freq = nn.Parameter(inv_freq.log())
        else:
            self.register_buffer("inv_freq", inv_freq)

        self.learnable = learnable

    def frequencies(self):
        if self.learnable:
            return self.log_freq.exp()

        return self.inv_freq

    def forward(self, x, magnitude):
        """
        x:         [..., seq_len, head_dim]
        magnitude: [..., seq_len]
        """

        freq = self.frequencies()

        angles = magnitude.unsqueeze(-1) * freq

        cos = angles.cos()
        sin = angles.sin()

        x1 = x[..., 0::2]
        x2 = x[..., 1::2]

        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos

        return torch.stack((out1, out2), dim=-1).flatten(-2)
