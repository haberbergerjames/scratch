from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from pyro.distributions import GammaPoisson, ZeroInflatedDistribution
from torch.utils.checkpoint import checkpoint

from custom_machine_learning_blocks.model.architecture.transformers.rope import (
    LearnableRoPETransformer,
)
from custom_machine_learning_blocks.model.base.embedding import EmbeddingBagDict
from custom_machine_learning_blocks.model.decoders.count import (
    ZeroInflatedGammaPoissonDecoder,
)
from custom_machine_learning_blocks.model.flows.variational import VariationalFlow


def populate_embedding_bag_dict(
    bag: EmbeddingBagDict,
    keys: Sequence,
    *,
    std: float = 0.02,
) -> EmbeddingBagDict:
    """Populate an EmbeddingBagDict in O(N) without modifying EmbeddingBagDict base code."""
    existing = dict(bag._indices)
    new_keys = [k for k in keys if k not in existing]
    if not new_keys:
        return bag

    old_eb = bag.embedding_bag
    old_n = old_eb.num_embeddings
    total_n = old_n + len(new_keys)
    device = old_eb.weight.device
    dtype = old_eb.weight.dtype

    weight = torch.empty(total_n, bag.embedding_dim, device=device, dtype=dtype)
    with torch.no_grad():
        weight[:old_n].copy_(old_eb.weight)
        nn.init.normal_(weight[old_n:], mean=0.0, std=std)

    bag.embedding_bag = nn.EmbeddingBag(
        total_n,
        bag.embedding_dim,
        mode=bag.mode,
        _weight=weight,
        device=device,
        dtype=dtype,
    )
    for offset, k in enumerate(new_keys):
        bag._indices[k] = old_n + offset
    return bag


class _GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_adv: float) -> torch.Tensor:
        ctx.lambda_adv = float(lambda_adv)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.lambda_adv * grad_output, None


def grad_reverse(x: torch.Tensor, lambda_adv: float = 1.0) -> torch.Tensor:
    return _GradientReversalFn.apply(x, lambda_adv)


@dataclass
class CountBaseOutput:
    loss: torch.Tensor
    base_reconstruction: torch.Tensor
    guide_reconstruction: torch.Tensor
    kl: torch.Tensor
    kl_base: torch.Tensor
    base_ll_per_cell: torch.Tensor
    guide_ll_per_cell: torch.Tensor
    kl_per_cell: torch.Tensor
    kl_base_per_cell: torch.Tensor
    c_base: torch.Tensor
    c_guided: torch.Tensor
    z_base: torch.Tensor
    z_guided: torch.Tensor


class CountBaseModel(nn.Module):
    """Refactored implementation of `count-base-model.ipynb` with FairGNN Batch_ID adversary on CLS.

    Objective (unchanged from `count-base-model.ipynb`):
        loss = -base_reconstruction - guide_reconstruction + kl

    FairGNN batch invariance:
        `batch_adv_head` predicts `Batch_ID` from the CLS representations (`c_base`, `c_guided`).
    """

    def __init__(
        self,
        *,
        n_genes: int,
        n_batches: int = 56,
        gene_keys: Sequence | None = None,
        guide_keys: Sequence | None = None,
        dim: int = 128,
        n_layers: int = 6,
        n_heads: int = 4,
        keep_fraction: float = 1.0,
        flow_hidden_features: int = 256,
        flow_type: str = "spline_coupling",
        decoder_hidden_dim: int = 256,
        size_factor_dim: int = 32,
        size_factor_min: float = 0.0,
        size_factor_max: float = 15.0,
        adv_hidden_dim: int = 256,
        use_sdpa: bool = True,
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.n_batches = n_batches
        self.dim = dim
        self.grad_checkpoint = grad_checkpoint

        self.model = LearnableRoPETransformer(
            n_layers=n_layers,
            n_heads=n_heads,
            dim=dim,
            keep_fraction=keep_fraction,
            use_sdpa=use_sdpa,
            grad_checkpoint=grad_checkpoint,
        )
        self.gene_embedding_bag = EmbeddingBagDict(embedding_dim=dim)
        self.guide_embedding_bag = EmbeddingBagDict(embedding_dim=dim)
        if gene_keys is not None:
            populate_embedding_bag_dict(self.gene_embedding_bag, gene_keys)
        if guide_keys is not None:
            populate_embedding_bag_dict(self.guide_embedding_bag, guide_keys)

        self.vf = VariationalFlow(
            features=dim,
            context_features=dim,
            hidden_features=flow_hidden_features,
            flow_type=flow_type,
        )
        self.cls_token = nn.Parameter(torch.zeros(dim))

        self.zigpd = ZeroInflatedGammaPoissonDecoder(
            input_dim=dim,
            hidden_dim=decoder_hidden_dim,
            output_dim=n_genes,
            size_factor_dim=size_factor_dim,
            size_factor_min=size_factor_min,
            size_factor_max=size_factor_max,
        )

        # FairGNN batch adversary acting on the CLS representations (c_base and c_guided)
        self.batch_adv_head = nn.Sequential(
            nn.Linear(dim, adv_hidden_dim),
            nn.LayerNorm(adv_hidden_dim),
            nn.GELU(),
            nn.Linear(adv_hidden_dim, n_batches),
        )

    def lookup_gene_indices(self, gene_idx: torch.Tensor) -> torch.Tensor:
        """Fast GPU index lookup into `gene_embedding_bag` (row 0 is default, 1..n_genes are genes)."""
        return F.embedding(gene_idx + 1, self.gene_embedding_bag.embedding_bag.weight)

    def lookup_guide_indices(self, guide_idx: torch.Tensor) -> torch.Tensor:
        """Fast GPU index lookup into `guide_embedding_bag` (row 0 is default, 1..n_guides are guides)."""
        return F.embedding(guide_idx + 1, self.guide_embedding_bag.embedding_bag.weight)

    def build_tokens_from_indices(
        self,
        gene_indices: torch.Tensor,
        gene_magnitudes: torch.Tensor,
        guide_indices: torch.Tensor,
        guide_magnitude: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Construct baseline and guided token/magnitude tensors from pre-selected (possibly masked) gene indices.

        gene_indices:    [B, M]  (0..n_genes-1)
        gene_magnitudes: [B, M]  (log1p CPM)
        guide_indices:   [B]     (0..n_guides-1, or -1 for unassigned -> default row 0)
        guide_magnitude: [B, 1]  (log1p max guide count)
        """
        B = gene_indices.shape[0]
        device = gene_magnitudes.device
        dtype = gene_magnitudes.dtype

        gene_tokens = self.lookup_gene_indices(gene_indices)  # [B, M, D]
        guide_token = self.lookup_guide_indices(guide_indices.clamp_min(-1)).unsqueeze(1)  # [B, 1, D]

        cls = self.cls_token.view(1, 1, -1).expand(B, 1, -1)
        cls_magnitude = torch.full(
            (B, 1),
            math.log1p(1e6),
            device=device,
            dtype=dtype,
        )

        base_tokens = torch.cat([cls, gene_tokens], dim=1)
        base_magnitude = torch.cat([cls_magnitude, gene_magnitudes], dim=1)

        guided_tokens = torch.cat([cls, gene_tokens, guide_token], dim=1)
        guided_magnitude = torch.cat([cls_magnitude, gene_magnitudes, guide_magnitude], dim=1)

        return base_tokens, base_magnitude, guided_tokens, guided_magnitude

    def encode(
        self,
        base_tokens: torch.Tensor,
        base_magnitude: torch.Tensor,
        guided_tokens: torch.Tensor,
        guided_magnitude: torch.Tensor,
        *,
        attn_mask_base: torch.Tensor | None = None,
        attn_mask_guided: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Step 3: run LearnableRoPETransformer and extract CLS contexts c_base, c_guided."""
        base_output = self.model(
            base_tokens,
            base_magnitude,
            preserve_first=True,
            preserve_last=False,
            attn_mask=attn_mask_base,
        )
        guided_output = self.model(
            guided_tokens,
            guided_magnitude,
            preserve_first=True,
            preserve_last=True,
            attn_mask=attn_mask_guided,
        )
        c_base = base_output[:, 0, :]
        c_guided = guided_output[:, 0, :]
        return c_base, c_guided

    def sample_latents(
        self,
        c_base: torch.Tensor,
        c_guided: torch.Tensor,
        *,
        num_samples: int = 100,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Step 4: sample K latent particles from the conditional VariationalFlow.

        Uses reparameterized sampling through `vf.transform.inverse(eps, context)` so
        gradients flow cleanly from the reconstruction & KL terms back into `vf` and `c_*`
        (matching `vf.flow.sample_and_log_prob` mathematically, while guaranteeing gradients
        even in nflows versions where `Flow.sample_and_log_prob` wraps `_sample` in `no_grad`).
        """
        B, D = c_base.shape
        device = c_base.device

        def _rsample(context: torch.Tensor) -> torch.Tensor:
            with torch.amp.autocast(device.type, enabled=False):
                ctx_f = F.layer_norm(context.float(), (D,))
                eps = torch.randn(B * num_samples, D, device=device, dtype=torch.float32)
                ctx_rep = ctx_f[:, None, :].expand(-1, num_samples, -1).reshape(B * num_samples, D)
                z_flat, _ = self.vf.transform.inverse(eps, context=ctx_rep)
                return z_flat.reshape(B, num_samples, D)

        return _rsample(c_base), _rsample(c_guided)

    def _decode_chunk_ll(
        self,
        z_chunk: torch.Tensor,
        log_total_counts: torch.Tensor,
        rna_counts: torch.Tensor,
    ) -> torch.Tensor:
        """Steps 5-7 for a chunk of K_c particles -> [B, K_c] per-gene mean ZIGP log-likelihood.

        Runs strictly in float32 (autocast disabled) to avoid float16 overflow on T4.
        """
        with torch.amp.autocast(z_chunk.device.type, enabled=False):
            # Soft-bound extreme latent draws ONLY at decoder input (never before compute_kl)
            z_dec = 20.0 * torch.tanh(z_chunk.float() / 20.0)
            zi_logit, mean, theta = self.zigpd(z_dec, log_total_counts.float())
            zi_logit = zi_logit.float().clamp(-15.0, 15.0)
            mean = mean.float().clamp(1e-5, 1e4)
            theta = theta.float().clamp(1e-4, 1e4)
            rate = (theta / mean).clamp(1e-6, 1e6)

            likelihood = ZeroInflatedDistribution(
                gate_logits=zi_logit,
                base_dist=GammaPoisson(
                    concentration=theta,
                    rate=rate,
                ),
            )
            counts = rna_counts.float()[:, None, :].expand(-1, z_chunk.shape[1], -1)
            return likelihood.log_prob(counts).mean(dim=-1)

    def decode_log_likelihood(
        self,
        z: torch.Tensor,
        log_total_counts: torch.Tensor,
        rna_counts: torch.Tensor,
        *,
        k_chunk_size: int = 25,
    ) -> torch.Tensor:
        """Exact ZIGP log-likelihood over all K particles, chunked along K to prevent VRAM OOM."""
        K = z.shape[1]
        if k_chunk_size <= 0 or k_chunk_size >= K:
            if self.grad_checkpoint and self.training:
                return checkpoint(
                    self._decode_chunk_ll, z, log_total_counts, rna_counts, use_reentrant=False
                )
            return self._decode_chunk_ll(z, log_total_counts, rna_counts)

        chunks: list[torch.Tensor] = []
        for start in range(0, K, k_chunk_size):
            z_c = z[:, start : start + k_chunk_size, :]
            if self.grad_checkpoint and self.training:
                ll_c = checkpoint(
                    self._decode_chunk_ll, z_c, log_total_counts, rna_counts, use_reentrant=False
                )
            else:
                ll_c = self._decode_chunk_ll(z_c, log_total_counts, rna_counts)
            chunks.append(ll_c)
        return torch.cat(chunks, dim=1)

    @torch.no_grad()
    def predict_expected_counts(
        self,
        z: torch.Tensor,
        log_total_counts: torch.Tensor,
        *,
        k_chunk_size: int = 25,
    ) -> torch.Tensor:
        """Compute Monte Carlo expected reconstructed counts E[X] = mean_k[(1 - pi_k) * mu_k]."""
        B, K, _ = z.shape
        acc = torch.zeros(B, self.n_genes, device=z.device, dtype=torch.float32)
        with torch.amp.autocast(z.device.type, enabled=False):
            for start in range(0, K, max(1, k_chunk_size)):
                z_c = 20.0 * torch.tanh(z[:, start : start + k_chunk_size, :].float() / 20.0)
                zi_logit, mean, _ = self.zigpd(z_c, log_total_counts.float())
                # Pyro ZeroInflatedDistribution: gate = sigmoid(gate_logits) is zero-inflation probability
                gate = torch.sigmoid(zi_logit.float())
                expected_c = (1.0 - gate) * mean.float()
                acc += expected_c.sum(dim=1)
        return acc / float(K)

    def compute_kl(
        self,
        z_guided: torch.Tensor,
        c_guided: torch.Tensor,
        c_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Steps 8-9: Unbiased, pointwise non-negative Schulman k3 KL(q(z | c_guided) || p(z | c_base)).

        k3 = (r - 1) - log(r) = expm1(log_p - log_q) - (log_p - log_q) >= 0 pointwise.
        Only the upper bound is clamped (expm1(x) is bounded in [-1, 0] for all x < 0),
        so gradients stay live even for large positive KL.
        """
        B, K, D = z_guided.shape
        with torch.amp.autocast(z_guided.device.type, enabled=False):
            z_flat = z_guided.float().reshape(B * K, -1)
            c_guided_n = F.layer_norm(c_guided.float(), (D,))
            c_base_n = F.layer_norm(c_base.float(), (D,))
            c_guided_flat = c_guided_n[:, None, :].expand(-1, K, -1).reshape(B * K, -1)
            c_base_flat = c_base_n[:, None, :].expand(-1, K, -1).reshape(B * K, -1)

            log_q = self.vf.flow.log_prob(z_flat, context=c_guided_flat).reshape(B, K)
            log_p = self.vf.flow.log_prob(z_flat, context=c_base_flat).reshape(B, K)

            log_ratio = (log_p - log_q).clamp(max=15.0)
            kl_k3 = torch.expm1(log_ratio) - log_ratio
            kl_per_cell = kl_k3.mean(dim=-1)
            kl = kl_k3.mean()
            return kl, kl_per_cell

    def compute_base_kl(
        self,
        z_base: torch.Tensor,
        c_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Standard-VAE KL(p(z | c_base) || N(0, I_D)) using pointwise non-negative Schulman k3."""
        B, K, D = z_base.shape
        with torch.amp.autocast(z_base.device.type, enabled=False):
            z_flat = z_base.float().reshape(B * K, -1)
            c_base_n = F.layer_norm(c_base.float(), (D,))
            c_base_flat = c_base_n[:, None, :].expand(-1, K, -1).reshape(B * K, -1)

            log_p_base = self.vf.flow.log_prob(z_flat, context=c_base_flat).reshape(B, K)
            log_prior = self.vf.base_distribution.log_prob(z_flat).reshape(B, K)

            log_ratio = (log_prior - log_p_base).clamp(max=15.0)
            kl_k3 = torch.expm1(log_ratio) - log_ratio
            kl_base_per_cell = kl_k3.mean(dim=-1)
            kl_base = kl_k3.mean()
            return kl_base, kl_base_per_cell

    def forward(
        self,
        *,
        gene_indices: torch.Tensor,
        gene_magnitudes: torch.Tensor,
        guide_indices: torch.Tensor,
        guide_magnitude: torch.Tensor,
        rna_counts: torch.Tensor,
        log_total_counts: torch.Tensor,
        num_samples: int = 100,
        k_chunk_size: int = 25,
    ) -> CountBaseOutput:
        """Full forward pass: per-gene mean ZIGP reconstruction + KL(q_guided || p_base) + KL(p_base || N(0, I))."""
        base_tokens, base_magnitude, guided_tokens, guided_magnitude = (
            self.build_tokens_from_indices(
                gene_indices=gene_indices,
                gene_magnitudes=gene_magnitudes,
                guide_indices=guide_indices,
                guide_magnitude=guide_magnitude,
            )
        )
        c_base, c_guided = self.encode(
            base_tokens,
            base_magnitude,
            guided_tokens,
            guided_magnitude,
        )
        z_base, z_guided = self.sample_latents(
            c_base,
            c_guided,
            num_samples=num_samples,
        )

        # Guard against rare autoregressive inverse non-finite particle before Pyro GammaPoisson validation
        if not (torch.isfinite(z_base).all() and torch.isfinite(z_guided).all()):
            nan_scalar = z_base.new_tensor(float("nan"))
            nan_vec = z_base.new_full((z_base.shape[0],), float("nan"))
            return CountBaseOutput(
                loss=nan_scalar,
                base_reconstruction=nan_scalar,
                guide_reconstruction=nan_scalar,
                kl=nan_scalar,
                kl_base=nan_scalar,
                base_ll_per_cell=nan_vec,
                guide_ll_per_cell=nan_vec,
                kl_per_cell=nan_vec,
                kl_base_per_cell=nan_vec,
                c_base=c_base,
                c_guided=c_guided,
                z_base=z_base,
                z_guided=z_guided,
            )

        base_ll = self.decode_log_likelihood(
            z_base, log_total_counts, rna_counts, k_chunk_size=k_chunk_size
        )
        guide_ll = self.decode_log_likelihood(
            z_guided, log_total_counts, rna_counts, k_chunk_size=k_chunk_size
        )

        base_reconstruction = base_ll.mean()
        guide_reconstruction = guide_ll.mean()
        kl, kl_per_cell = self.compute_kl(z_guided, c_guided, c_base)
        kl_base, kl_base_per_cell = self.compute_base_kl(z_base, c_base)

        # Exact ELBO divided uniformly by n_genes (beta=1.0, exact same optimum as summed ELBO)
        inv_g = 1.0 / float(self.n_genes)
        loss = (
            -base_reconstruction
            - guide_reconstruction
            + (kl * inv_g)
            + (kl_base * inv_g)
        )

        return CountBaseOutput(
            loss=loss,
            base_reconstruction=base_reconstruction,
            guide_reconstruction=guide_reconstruction,
            kl=kl,
            kl_base=kl_base,
            base_ll_per_cell=base_ll.mean(dim=-1),
            guide_ll_per_cell=guide_ll.mean(dim=-1),
            kl_per_cell=kl_per_cell,
            kl_base_per_cell=kl_base_per_cell,
            c_base=c_base,
            c_guided=c_guided,
            z_base=z_base,
            z_guided=z_guided,
        )
