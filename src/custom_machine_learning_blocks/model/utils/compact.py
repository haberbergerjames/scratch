from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn


def _validate_key_padding_mask(
    x: torch.Tensor, key_padding_mask: torch.Tensor
) -> None:
    if key_padding_mask.dtype != torch.bool:
        raise TypeError(
            "key_padding_mask must be a boolean tensor where True indicates masked positions"
        )
    expected_shape = x.shape[:2]
    if key_padding_mask.shape != expected_shape:
        raise ValueError(
            f"Expected key_padding_mask of shape {expected_shape}, "
            f"got {tuple(key_padding_mask.shape)}"
        )


@dataclass(frozen=True)
class CompactedTokens:
    """Compact representation of a `(B, N, D)` token batch with masked tokens removed.

    Attributes:
        tokens: `(B, K, D)` tensor where `K` is the max active count across the batch
            (with any residual masked slots zeroed).
        mask: `(B, K)` boolean mask (`True` = masked), or `None` when all slots in
            `tokens` are active.
        orig_shape: Original `(B, N, D)` shape before compaction.
        empty_rows: `(B,)` boolean mask marking batch items with zero active tokens,
            or `None` when every batch item has at least one active token.
        is_empty: `True` when every token in the entire batch is masked (`K == 0`).
    """

    tokens: torch.Tensor
    mask: torch.Tensor | None
    orig_shape: torch.Size
    empty_rows: torch.Tensor | None = None
    is_empty: bool = False
    _restore_idx: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def apply_to_active(
        self,
        fn: Callable[..., torch.Tensor],
        *tensors: torch.Tensor,
    ) -> torch.Tensor:
        """Apply a token-wise function only to active tokens, keeping masked slots zeroed."""
        inputs = tensors if tensors else (self.tokens,)
        if self.is_empty or inputs[0].shape[1] == 0:
            return inputs[0]

        if self.mask is None:
            return fn(*inputs)

        active = ~self.mask
        active_out = fn(*(t[active] for t in inputs))

        out = active_out.new_zeros(*inputs[0].shape[:2], active_out.shape[-1])
        out[active] = active_out
        return out

    def restore(
        self,
        tokens: torch.Tensor | None = None,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Scatter active tokens back to `orig_shape` with masked positions zeroed.

        If `transform` is provided (e.g., a final `LayerNorm` or projection), it is
        applied only to active tokens before scattering.
        """
        src = self.tokens if tokens is None else tokens

        if self.is_empty:
            return src.new_zeros(*self.orig_shape[:2], src.shape[-1])

        if self._restore_idx is not None:
            batch_idx, token_idx, slot_idx = self._restore_idx
            active = src[batch_idx, slot_idx]
            if transform is not None:
                active = transform(active)
            out = active.new_zeros(*self.orig_shape[:2], active.shape[-1])
            out[batch_idx, token_idx] = active
            return out

        if self.mask is None:
            return transform(src) if transform is not None else src

        active_mask = ~self.mask
        active = src[active_mask]
        if transform is not None:
            active = transform(active)
        out = active.new_zeros(*src.shape[:2], active.shape[-1])
        out[active_mask] = active
        return out


def compact_tokens(
    x: torch.Tensor, key_padding_mask: torch.Tensor | None = None
) -> CompactedTokens:
    """Compact unmasked tokens of `x: (B, N, D)` into `(B, K, D)`.

    Args:
        x: Input token tensor of shape `(B, N, D)`.
        key_padding_mask: Optional `(B, N)` bool tensor where `True` marks tokens to
            exclude from all downstream calculations.

    Returns:
        A `CompactedTokens` bundle for running downstream layers and restoring the
        original `(B, N, D)` layout.
    """
    if key_padding_mask is None:
        return CompactedTokens(tokens=x, mask=None, orig_shape=x.shape)

    _validate_key_padding_mask(x, key_padding_mask)

    batch_size, seq_len, dim = x.shape
    if batch_size == 0:
        return CompactedTokens(tokens=x, mask=None, orig_shape=x.shape)
    if seq_len == 0:
        return CompactedTokens(tokens=x, mask=None, orig_shape=x.shape, is_empty=True)

    active_mask = ~key_padding_mask
    lengths = active_mask.sum(dim=1)
    min_len, max_len = torch.stack(torch.aminmax(lengths)).tolist()

    if max_len == 0:
        return CompactedTokens(
            tokens=x.new_zeros(batch_size, 0, dim),
            mask=None,
            orig_shape=x.shape,
            is_empty=True,
        )

    if min_len == seq_len:
        return CompactedTokens(tokens=x, mask=None, orig_shape=x.shape)

    empty_rows = (lengths == 0) if min_len == 0 else None

    if max_len == seq_len:
        # Width cannot shrink; zero masked slots safely so masked values
        # (including NaNs) never affect keys/values or gradients.
        x_safe = torch.where(key_padding_mask.unsqueeze(-1), x.new_zeros(()), x)
        return CompactedTokens(
            tokens=x_safe,
            mask=key_padding_mask,
            orig_shape=x.shape,
            empty_rows=empty_rows,
        )

    batch_idx, token_idx = active_mask.nonzero(as_tuple=True)
    slot_idx = (active_mask.cumsum(dim=1) - 1)[active_mask]

    x_compact = x.new_zeros(batch_size, max_len, dim)
    x_compact[batch_idx, slot_idx] = x[batch_idx, token_idx]

    compact_mask = (
        None
        if min_len == max_len
        else torch.arange(max_len, device=x.device).unsqueeze(0) >= lengths.unsqueeze(1)
    )

    return CompactedTokens(
        tokens=x_compact,
        mask=compact_mask,
        orig_shape=x.shape,
        empty_rows=empty_rows,
        _restore_idx=(batch_idx, token_idx, slot_idx),
    )


def masked_cross_attention(
    attn: nn.MultiheadAttention,
    query: torch.Tensor,
    packed: CompactedTokens,
    key_value: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run cross-attention where `packed` supplies masked keys/values without NaNs.

    Safely handles empty sequences (`K == 0`) and batch items where every key is
    masked (`packed.empty_rows`), returning zeros for those rows in both forward
    and backward passes.
    """
    kv = packed.tokens if key_value is None else key_value
    if packed.is_empty or kv.shape[1] == 0:
        return query.new_zeros(query.shape)

    attn_mask = packed.mask
    if packed.empty_rows is not None and packed.mask is not None:
        # Unmask slot 0 (guaranteed zero) to prevent softmax(-inf) NaNs, then
        # zero out the attention output for those rows.
        attn_mask = packed.mask.clone()
        attn_mask[packed.empty_rows, 0] = False

    out, _ = attn(query, kv, kv, key_padding_mask=attn_mask, need_weights=False)

    if packed.empty_rows is not None:
        out = out.masked_fill(packed.empty_rows[:, None, None], 0.0)

    return out
