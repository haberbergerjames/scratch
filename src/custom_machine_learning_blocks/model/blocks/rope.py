from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnableRoPE(nn.Module):
    def __init__(self, head_dim: int) -> None:
        super().__init__()

        assert head_dim % 2 == 0, "head_dim must be even"

        self.log_freq = nn.Parameter(torch.zeros(head_dim // 2))

    def forward(self, x: torch.Tensor, magnitude: torch.Tensor) -> torch.Tensor:
        """
        x:         [B, H, N, HEAD_DIM]
        magnitude: [B, N]
        """
        freq = self.log_freq.exp()  # [HEAD_DIM // 2]

        angles = magnitude.unsqueeze(-1) * freq  # [B, N, HEAD_DIM // 2]

        cos = angles.cos().unsqueeze(1)  # [B, 1, N, HEAD_DIM // 2]
        sin = angles.sin().unsqueeze(1)  # [B, 1, N, HEAD_DIM // 2]

        x1 = x[..., 0::2]
        x2 = x[..., 1::2]

        rotated_1 = x1 * cos - x2 * sin
        rotated_2 = x1 * sin + x2 * cos

        return torch.stack((rotated_1, rotated_2), dim=-1).flatten(-2)


class LearnableRoPEMHA(nn.Module):
    def __init__(self, dim: int, num_heads: int, *, use_sdpa: bool = True) -> None:
        super().__init__()

        assert dim % num_heads == 0

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_sdpa = use_sdpa

        assert self.head_dim % 2 == 0

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)

        self.rope = LearnableRoPE(self.head_dim)

        self.out_proj = nn.Linear(dim, dim)

    def forward(
        self,
        tokens: torch.Tensor,
        magnitude: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        tokens:    [B, N, DIM]
        magnitude: [B, N]

        returns:   [B, N, DIM]
        """
        B, N, D = tokens.shape

        # 1. Project Q, K, V
        Q = self.q_proj(tokens)
        K = self.k_proj(tokens)
        V = self.v_proj(tokens)

        # 2. Split into heads -> [B, H, N, HEAD_DIM]
        Q = Q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. Apply magnitude-dependent RoPE to Q and K
        Q = self.rope(Q, magnitude)
        K = self.rope(K, magnitude)

        # 4-5. Scaled dot-product attention (FlashAttention/SDPA is mathematically equivalent with O(N) memory)
        if self.use_sdpa:
            out = F.scaled_dot_product_attention(Q, K, V, attn_mask=attn_mask)
        else:
            scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask, float("-inf"))
            attention = torch.softmax(scores, dim=-1)
            out = attention @ V

        # 6. Merge heads
        out = out.transpose(1, 2).contiguous().view(B, N, D)

        # 7. Final projection
        return self.out_proj(out)
