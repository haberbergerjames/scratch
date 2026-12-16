from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from custom_machine_learning_blocks.model.blocks.rope import LearnableRoPEMHA


class LearnableRoPETransformer(nn.Module):
    def __init__(
        self,
        n_layers: int = 6,
        n_heads: int = 4,
        dim: int = 64,
        keep_fraction: float = 1.0,
        *,
        use_sdpa: bool = True,
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()

        self.keep_fraction = keep_fraction
        self.grad_checkpoint = grad_checkpoint

        self.layers = nn.ModuleList(
            [
                LearnableRoPEMHA(dim=dim, num_heads=n_heads, use_sdpa=use_sdpa)
                for _ in range(n_layers)
            ]
        )

    def random_mask(self, B: int, N: int, device: torch.device) -> torch.Tensor:
        n_keep = max(1, int(N * self.keep_fraction))

        scores = torch.rand(B, N, device=device)
        indices = scores.topk(n_keep, dim=1).indices

        mask = torch.zeros(
            B,
            N,
            dtype=torch.bool,
            device=device,
        )
        mask.scatter_(1, indices, True)

        return mask

    def forward(
        self,
        tokens: torch.Tensor,
        magnitude: torch.Tensor,
        *,
        preserve_first: bool = False,
        preserve_last: bool = False,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        tokens:    [B, N, DIM]
        magnitude: [B, N]
        """
        B, N, D = tokens.shape

        # 1. Randomly select tokens
        if self.keep_fraction < 1.0:
            if preserve_first or preserve_last:
                start = 1 if preserve_first else 0
                end = N - 1 if preserve_last else N
                mid_n = max(1, end - start)
                mid_mask = self.random_mask(B, mid_n, tokens.device)
                mid_tokens = tokens[:, start:end][mid_mask].reshape(B, -1, D)
                mid_mag = magnitude[:, start:end][mid_mask].reshape(B, -1)

                tok_parts = []
                mag_parts = []
                if preserve_first:
                    tok_parts.append(tokens[:, :1])
                    mag_parts.append(magnitude[:, :1])
                tok_parts.append(mid_tokens)
                mag_parts.append(mid_mag)
                if preserve_last:
                    tok_parts.append(tokens[:, -1:])
                    mag_parts.append(magnitude[:, -1:])
                tokens = torch.cat(tok_parts, dim=1)
                magnitude = torch.cat(mag_parts, dim=1)
            else:
                mask = self.random_mask(B, N, tokens.device)
                tokens = tokens[mask].reshape(B, -1, D)
                magnitude = magnitude[mask].reshape(B, -1)

        # 2. Transformer layers
        x = tokens

        for layer in self.layers:
            if self.grad_checkpoint and self.training:
                x = checkpoint(layer, x, magnitude, attn_mask, use_reentrant=False)
            else:
                x = layer(x, magnitude, attn_mask=attn_mask)

        return x
