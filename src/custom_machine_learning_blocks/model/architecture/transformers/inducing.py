from __future__ import annotations

import torch
from torch import nn

from ...blocks.inducing import (
    InducingSetAttentionBlock,
    InducingSetSlotAttentionBlock,
    InducingSetTopicSelfAttentionBlock,
    InducingSetPersistentTopicAttentionBlock,
    InducingSetPersistentSlotAttentionBlock
)
from ...utils.compact import compact_tokens


class InducingSetAttentionTransformer(nn.Module):
    def __init__(
        self,
        dim=128,
        hidden_dim=512,
        heads=4,
        depth=4,
        n_inducing_points=64,
        dropout=0.1,
    ):
        super().__init__()

        self.dim = dim
        self.n_inducing_points = n_inducing_points

        self.layers = nn.ModuleList([
            InducingSetAttentionBlock(
                dim=dim,
                hidden_dim=hidden_dim,
                heads=heads,
                n_inducing_points=n_inducing_points,
                dropout=dropout,
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(dim)

    def forward(self, x, key_padding_mask=None):
        """
        x: (B, N, D)
        key_padding_mask: optional (B, N) bool tensor where True indicates masked tokens.

        Returns:
            x: (B, N, D) with masked positions zeroed.
        """
        packed = compact_tokens(x, key_padding_mask)
        if packed.is_empty:
            return x.new_zeros(x.shape)

        h = packed.tokens
        for layer in self.layers:
            h = layer(h, key_padding_mask=packed.mask)

        return packed.restore(h, transform=self.norm)



class InducingSetSlotAttentionTransformer(nn.Module):
    def __init__(
        self,
        dim=128,
        hidden_dim=512,
        heads=4,
        depth=4,
        n_inducing_points=64,
        dropout=0.1,
    ):
        super().__init__()

        self.dim = dim
        self.n_inducing_points = n_inducing_points

        self.layers = nn.ModuleList([
            InducingSetAttentionBlock(
                dim=dim,
                hidden_dim=hidden_dim,
                heads=heads,
                n_inducing_points=n_inducing_points,
                dropout=dropout,
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(dim)

    def forward(self, x, key_padding_mask=None):
        """
        x: (B, N, D)
        key_padding_mask: optional (B, N) bool tensor where True indicates masked tokens.

        Returns:
            x: (B, N, D) with masked positions zeroed.
        """
        packed = compact_tokens(x, key_padding_mask)
        if packed.is_empty:
            return x.new_zeros(x.shape)

        h = packed.tokens
        for layer in self.layers:
            h = layer(h, key_padding_mask=packed.mask)

        return packed.restore(h, transform=self.norm)




class InducingSetTopicSelfAttentionTransformer(nn.Module):
    """Stacks of ISAB-TSA blocks"""

    def __init__(
        self,
        dim=128,
        hidden_dim=512,
        heads=4,
        depth=4,
        n_inducing_points=64,
        dropout=0.1,
    ):
        super().__init__()

        self.layers = nn.ModuleList([
            InducingSetTopicSelfAttentionBlock(
                dim=dim,
                hidden_dim=hidden_dim,
                heads=heads,
                n_inducing_points=n_inducing_points,
                dropout=dropout,
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(dim)

    def forward(self, x, key_padding_mask=None):
        """
        x: (B, N, D)
        key_padding_mask: optional (B, N) bool tensor where True indicates masked tokens.

        Returns:
            x: (B, N, D) with masked positions zeroed.
        """
        packed = compact_tokens(x, key_padding_mask)
        if packed.is_empty:
            return x.new_zeros(x.shape)

        h = packed.tokens
        for layer in self.layers:
            h = layer(h, key_padding_mask=packed.mask)

        return packed.restore(h, transform=self.norm)



class PersistentInducingSetTopicSelfAttentionTransformer(nn.Module):

    def __init__(
        self,
        dim=128,
        hidden_dim=512,
        heads=4,
        depth=4,
        n_inducing_points=64,
        dropout=0.1,
    ):
        super().__init__()

        self.dim = dim
        self.n_inducing_points = n_inducing_points

        # Shared initial topic state
        self.initial_topics = nn.Parameter(
            torch.randn(1, n_inducing_points, dim) * 0.02
        )

        self.layers = nn.ModuleList([
            InducingSetPersistentTopicAttentionBlock(
                dim=dim,
                hidden_dim=hidden_dim,
                heads=heads,
                n_inducing_points=n_inducing_points,
                dropout=dropout,
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(dim)

    def forward(self, x, key_padding_mask=None, return_topics=False):
        """
        x: (B, N, D)
        key_padding_mask: optional (B, N) bool tensor where True indicates masked tokens.
        return_topics: whether to also return the final persistent topic state.

        Returns:
            x:       (B, N, D) with masked positions zeroed
            topics:  (B, M, D), optionally
        """
        packed = compact_tokens(x, key_padding_mask)
        if packed.is_empty and not return_topics:
            return x.new_zeros(x.shape)

        # Initialize persistent topic state once
        topics = self.initial_topics.expand(x.shape[0], -1, -1)

        # Recurrently update tokens and topics
        h = packed.tokens
        for layer in self.layers:
            h, topics = layer(h, topics, key_padding_mask=packed.mask)

        out = packed.restore(h, transform=self.norm)
        return (out, topics) if return_topics else out




class PersistentInducingSetSlotSelfAttention(nn.Module):

    def __init__(
        self,
        dim=128,
        hidden_dim=512,
        heads=4,
        depth=4,
        n_inducing_points=64,
        iterations=3,
        dropout=0.1,
    ):
        super().__init__()

        self.dim = dim
        self.n_inducing_points = n_inducing_points

        # Shared initial topic state
        self.initial_topics = nn.Parameter(
            torch.randn(1, n_inducing_points, dim) * 0.02
        )

        self.layers = nn.ModuleList([
            InducingSetPersistentSlotAttentionBlock(
                dim=dim,
                hidden_dim=hidden_dim,
                heads=heads,
                n_inducing_points=n_inducing_points,
                iterations=iterations,
                dropout=dropout,
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(dim)

    def forward(self, x, key_padding_mask=None, return_topics=False):
        """
        x: (B, N, D)
        key_padding_mask: optional (B, N) bool tensor where True indicates masked tokens.
        return_topics: whether to also return the final persistent topic state.

        Returns:
            x:      (B, N, D), with masked positions zeroed
            topics: (B, M, D), optionally
        """

        packed = compact_tokens(x, key_padding_mask)

        if packed.is_empty:
            out = x.new_zeros(x.shape)
            topics = self.initial_topics.expand(x.shape[0], -1, -1)

            return (out, topics) if return_topics else out

        # Initialize persistent topic state once
        topics = self.initial_topics.expand(x.shape[0], -1, -1)

        # Recurrently update tokens and topics
        h = packed.tokens

        for layer in self.layers:
            h, topics = layer(
                h,
                topics,
                key_padding_mask=packed.mask,
            )

        out = packed.restore(h, transform=self.norm)

        return (out, topics) if return_topics else out
