#!/usr/bin/env python3
"""Colab GPU training script for the refactored `count-base-model.ipynb` architecture.

Preserves the exact architecture and objective from `count-base-model.ipynb`:
  - LearnableRoPETransformer (FlashAttention/SDPA + optional gradient checkpointing)
  - EmbeddingBagDict for genes & guides
  - VariationalFlow (2-layer conditional MAF in nflows)
  - ZeroInflatedGammaPoissonDecoder + Pyro ZeroInflatedDistribution(GammaPoisson)
  - Exact objective: loss = -base_reconstruction - guide_reconstruction + kl

Adds:
  - Random gene token masking (keeping CLS and guide intact, shared mask between base & guided)
  - Chunked K-particle decoding to run full K=100 x 36,518 genes with zero OOMs
  - FairGNN style batch invariance correction against Batch_ID on CLS (c_base & c_guided)
  - Per-batch Trackio logging of base reconstruction, guide reconstruction, KL, and batch adversary
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_SRC = SCRIPT_DIR.parent / "src"
if REPO_SRC.exists():
    sys.path.insert(0, str(REPO_SRC))
if Path("/content/src").exists():
    sys.path.insert(0, "/content/src")

from custom_machine_learning_blocks.model.architecture.count_base import (
    CountBaseModel,
    grad_reverse,
)


class SparseCSRCountBaseDataset:
    """Memory-mapped CSR dataset providing random-masked gene tokens + dense RNA targets."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.indptr = np.load(self.data_dir / "indptr.npy")
        self.indices = np.load(self.data_dir / "indices.npy")
        self.values = np.load(self.data_dir / "values.npy")
        self.cell_totals = np.load(self.data_dir / "cell_totals.npy")
        self.guide_labels = np.load(self.data_dir / "guide_labels.npy")
        self.gene_labels = np.load(self.data_dir / "gene_labels.npy")
        self.batch_labels = np.load(self.data_dir / "batch_labels.npy")
        self.cell_line_labels = np.load(self.data_dir / "cell_line_labels.npy")
        self.splits = np.load(self.data_dir / "splits.npy")
        self.ensg_ids = np.load(self.data_dir / "ensg_ids.npy", allow_pickle=True)

        guide_max_path = self.data_dir / "guide_max_counts.npy"
        if guide_max_path.exists():
            self.guide_max_counts = np.load(guide_max_path).astype(np.float32)
        else:
            # Fallback constant guide count when CSR bundle was exported with include_guides=False
            self.guide_max_counts = np.full(len(self.guide_labels), 10.0, dtype=np.float32)

        self.n_genes = int(len(self.ensg_ids))
        self.n_guides = int(self.guide_labels.max()) + 1
        self.n_batches = int(self.batch_labels.max()) + 1
        self.n_cell_lines = int(self.cell_line_labels.max()) + 1

        # Precompute per-gene detection rate once for gene-embedding UMAP coloring
        gene_nnz = np.bincount(self.indices, minlength=self.n_genes).astype(np.float64)
        self.gene_det_rate = (gene_nnz / max(float(len(self.indptr) - 1), 1.0)).astype(np.float32)

        self.train_idx = np.flatnonzero(self.splits == 0).astype(np.int64)
        self.val_idx = np.flatnonzero(self.splits == 1).astype(np.int64)
        self.test_idx = np.flatnonzero(self.splits == 2).astype(np.int64)

    def make_batch(
        self,
        cell_ids: np.ndarray,
        *,
        max_gene_tokens: int,
        gene_keep_prob: float,
        rng: np.random.Generator,
        is_train: bool,
    ) -> dict[str, torch.Tensor]:
        B = len(cell_ids)
        gene_indices = np.empty((B, max_gene_tokens), dtype=np.int64)
        gene_magnitudes = np.zeros((B, max_gene_tokens), dtype=np.float32)
        rna_dense = np.zeros((B, self.n_genes), dtype=np.float32)
        lib_sizes = np.empty(B, dtype=np.float32)

        for row_i, cid in enumerate(cell_ids):
            s = int(self.indptr[cid])
            e = int(self.indptr[cid + 1])
            g_idx = self.indices[s:e].astype(np.int64, copy=False)
            raw_v = self.values[s:e].astype(np.float32, copy=False)
            tot = float(max(self.cell_totals[cid], 1.0))
            lib_sizes[row_i] = tot
            rna_dense[row_i, g_idx] = raw_v

            # CPM log1p magnitudes matching count-base-model.ipynb: (rna * (1e6 / lib.clamp_min(1))).log1p()
            mags = np.log1p(raw_v * (1e6 / tot))

            # Random token masking over expressed genes + fill remainder with random zero genes
            if is_train and gene_keep_prob < 1.0 and len(g_idx) > 1:
                keep_mask = rng.random(len(g_idx)) < gene_keep_prob
                if not keep_mask.any():
                    keep_mask[rng.integers(0, len(g_idx))] = True
                g_sel = g_idx[keep_mask]
                m_sel = mags[keep_mask]
            else:
                g_sel = g_idx
                m_sel = mags

            n_exp = len(g_sel)
            if n_exp >= max_gene_tokens:
                pick = rng.choice(n_exp, size=max_gene_tokens, replace=False) if is_train else np.argsort(-m_sel)[:max_gene_tokens]
                gene_indices[row_i] = g_sel[pick]
                gene_magnitudes[row_i] = m_sel[pick]
            else:
                gene_indices[row_i, :n_exp] = g_sel
                gene_magnitudes[row_i, :n_exp] = m_sel
                n_pad = max_gene_tokens - n_exp
                # Sample random background genes (magnitude 0.0 -> unexpressed)
                rand_bg = rng.integers(0, self.n_genes, size=n_pad, dtype=np.int64)
                gene_indices[row_i, n_exp:] = rand_bg
                gene_magnitudes[row_i, n_exp:] = 0.0

        guide_idx = self.guide_labels[cell_ids].astype(np.int64)
        guide_mag = np.log1p(self.guide_max_counts[cell_ids]).astype(np.float32)[:, None]
        batch_ids = self.batch_labels[cell_ids].astype(np.int64)
        cell_lines = self.cell_line_labels[cell_ids].astype(np.int64)

        return {
            "gene_indices": torch.from_numpy(gene_indices),
            "gene_magnitudes": torch.from_numpy(gene_magnitudes),
            "guide_indices": torch.from_numpy(guide_idx),
            "guide_magnitude": torch.from_numpy(guide_mag),
            "rna_counts": torch.from_numpy(rna_dense),
            "log_total_counts": torch.from_numpy(np.log1p(lib_sizes)),
            "library_size": torch.from_numpy(lib_sizes),
            "batch_ids": torch.from_numpy(batch_ids),
            "cell_lines": torch.from_numpy(cell_lines),
        }


def iter_batches(
    indices: np.ndarray,
    batch_size: int,
    *,
    shuffle: bool,
    drop_last: bool,
    rng: np.random.Generator,
):
    order = rng.permutation(indices) if shuffle else indices
    n = len(order)
    for start in range(0, n, batch_size):
        end = start + batch_size
        if end > n and drop_last:
            break
        yield order[start:end]


def prefetch_batches(batch_iter, make_fn, max_prefetch: int = 3):
    q: queue.Queue = queue.Queue(maxsize=max_prefetch)
    sentinel = object()

    def _worker() -> None:
        try:
            for item in batch_iter:
                q.put(make_fn(item))
        except Exception as exc:
            q.put(exc)
        finally:
            q.put(sentinel)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    while True:
        val = q.get()
        if val is sentinel:
            break
        if isinstance(val, Exception):
            raise val
        yield val


@torch.no_grad()
def recon_pearson_and_nz_mae(pred_counts: torch.Tensor, rna_target: torch.Tensor) -> tuple[float, float]:
    log_pred = torch.log1p(pred_counts.float().clamp_min(0.0))
    log_true = torch.log1p(rna_target.float())

    p_c = log_pred - log_pred.mean(dim=-1, keepdim=True)
    t_c = log_true - log_true.mean(dim=-1, keepdim=True)
    denom = (p_c.square().sum(dim=-1) * t_c.square().sum(dim=-1)).clamp_min(1e-12).sqrt()
    pearson = float(((p_c * t_c).sum(dim=-1) / denom).mean().item())

    nz_mask = rna_target > 0
    nz_mae = float((log_pred[nz_mask] - log_true[nz_mask]).abs().mean().item()) if nz_mask.any() else 0.0
    return pearson, nz_mae


def uniform_kl_and_entropy(logits: torch.Tensor, n_classes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """KL(Uniform || p) >= 0 (bounded gradient p_k - 1/K) and Shannon entropy H(p)."""
    log_p = F.log_softmax(logits.float(), dim=-1)
    p = log_p.exp()
    kl_u = (-log_p.mean(dim=-1) - math.log(n_classes)).mean()
    ent = -(p * log_p).sum(dim=-1).mean()
    return kl_u, ent


def save_periodic_snapshot(
    *,
    epoch: int,
    out_dir: Path,
    c_base: np.ndarray,
    batches: np.ndarray,
    cell_lines: np.ndarray,
    base_ll: np.ndarray,
    guide_ll: np.ndarray,
    kl_vals: np.ndarray,
    n_batches: int,
    n_cell_lines: int,
    seed: int = 42,
) -> tuple[Path | None, dict[str, float]]:
    """Save a periodic 2x2 UMAP (Batch_ID & Cell_Line on CLS) + Recon + KL snapshot."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.neighbors import NearestNeighbors
        import umap as umap_lib
    except Exception as exc:
        print(f"[snapshot] Skipping periodic UMAP plot (missing dependency: {exc})", flush=True)
        return None, {}

    k = min(15, max(1, len(c_base) - 2))
    nn_idx = NearestNeighbors(n_neighbors=k + 1, metric="cosine", n_jobs=-1).fit(c_base).kneighbors(c_base, return_distance=False)
    knn_bt = float((batches[nn_idx[:, 1:]] == batches[:, None]).mean())
    knn_cl = float((cell_lines[nn_idx[:, 1:]] == cell_lines[:, None]).mean())

    emb2d = umap_lib.UMAP(
        n_neighbors=min(30, max(5, len(c_base) // 10)),
        min_dist=0.3,
        metric="cosine",
        random_state=seed,
    ).fit_transform(c_base)

    snap_dir = out_dir / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap_path = snap_dir / f"snapshot_ep{epoch:02d}.png"

    rng = np.random.default_rng(seed)
    perm_bt = rng.permutation(n_batches)

    fig, axes = plt.subplots(2, 2, figsize=(13, 11), dpi=160)
    fig.suptitle(
        f"Epoch {epoch:02d} Snapshot (N={len(c_base):,} val cells) | "
        f"CLS kNN({k}): Batch={knn_bt*100:.1f}% (chance {100.0/n_batches:.1f}%), Cell_Line={knn_cl*100:.1f}% | "
        f"Mean ΔLL={(guide_ll - base_ll).mean():+.2f} | Mean KL={kl_vals.mean():.3f}",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )

    ax = axes[0, 0]
    ax.scatter(emb2d[:, 0], emb2d[:, 1], c=perm_bt[batches], cmap="turbo", s=5, alpha=0.65, linewidths=0)
    ax.set_title(f"c_base CLS UMAP — Batch_ID ({n_batches} batches, kNN={knn_bt*100:.1f}%)")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")

    ax = axes[0, 1]
    cmap_cl = plt.get_cmap("tab20")
    extra_cl = plt.get_cmap("Dark2")
    cl_pal = np.array([cmap_cl(i % 20) if i < 20 else extra_cl((i - 20) % 8) for i in range(n_cell_lines)])
    ax.scatter(emb2d[:, 0], emb2d[:, 1], c=cl_pal[cell_lines], s=5, alpha=0.65, linewidths=0)
    ax.set_title(f"c_base CLS UMAP — Cell_Line ({n_cell_lines} cell lines, kNN={knn_cl*100:.1f}%)")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")

    ax = axes[1, 0]
    p1, p99 = np.percentile(np.concatenate([base_ll, guide_ll]), [1, 99])
    bins = np.linspace(p1, p99, 50) if p99 > p1 else 30
    ax.hist(base_ll, bins=bins, alpha=0.55, color="#1f77b4", label=f"Base LL ({base_ll.mean():.4f})")
    ax.hist(guide_ll, bins=bins, alpha=0.55, color="#2ca02c", label=f"Guided LL ({guide_ll.mean():.4f})")
    ax.legend(framealpha=0.9)
    ax.set_title("Base vs Guide-Conditioned Per-Gene Mean Log-Likelihood")
    ax.set_xlabel("Per-Gene Mean ZIGP Log-Likelihood")

    ax = axes[1, 1]
    kp1, kp99 = np.percentile(kl_vals, [1, 99])
    sub_kl = kl_vals[(kl_vals >= kp1) & (kl_vals <= kp99)] if kp99 > kp1 else kl_vals
    ax.hist(sub_kl, bins=50, color="#d62728", alpha=0.75)
    ax.axvline(kl_vals.mean(), color="black", lw=1.5, label=f"Mean={kl_vals.mean():.3f}")
    ax.axvline(np.median(kl_vals), color="blue", linestyle="--", lw=1.3, label=f"Median={np.median(kl_vals):.3f}")
    ax.legend(framealpha=0.9)
    ax.set_title("KL(q(z | c_guided) || p(z | c_base))")
    ax.set_xlabel("KL (nats)")

    for ax_i in axes.flat:
        ax_i.spines["top"].set_visible(False)
        ax_i.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(snap_path, dpi=160)
    plt.close(fig)
    print(f"[snapshot] Saved {snap_path} (CLS kNN Batch={knn_bt*100:.1f}%, Cell_Line={knn_cl*100:.1f}%)", flush=True)
    return snap_path, {"cls_knn_batch_base": knn_bt, "cls_knn_cell_line_base": knn_cl}


def save_gene_guide_embedding_umap(
    *,
    step: int,
    epoch: int,
    out_dir: Path,
    gene_emb: np.ndarray,
    guide_emb: np.ndarray,
    gene_det_rate: np.ndarray,
) -> tuple[int, Path | None]:
    """Plot UMAP of all gene & guide embeddings using full parallelism (no random_state seed)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import umap as umap_lib
    except Exception as exc:
        print(f"[embed_umap] Skipping (missing dependency: {exc})", flush=True)
        return step, None

    t0 = time.perf_counter()
    # Intentionally omit random_state so umap-learn runs with full multi-core parallelism (n_jobs=-1)
    # Use Euclidean metric so embedding norm (learned signal vs near-origin unupdated genes/guides) is preserved
    gene_2d = umap_lib.UMAP(
        n_neighbors=15,
        min_dist=0.3,
        metric="euclidean",
        n_jobs=-1,
        low_memory=True,
    ).fit_transform(gene_emb)
    guide_2d = umap_lib.UMAP(
        n_neighbors=15,
        min_dist=0.3,
        metric="euclidean",
        n_jobs=-1,
        low_memory=True,
    ).fit_transform(guide_emb)

    gene_norms = np.linalg.norm(gene_emb, axis=1)
    guide_norms = np.linalg.norm(guide_emb, axis=1)

    umap_dir = out_dir / "embed_umaps"
    umap_dir.mkdir(parents=True, exist_ok=True)
    png_path = umap_dir / f"embed_umap_step{step:05d}.png"

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), dpi=160)
    fig.suptitle(
        f"Gene & Guide Embedding UMAPs — Ep {epoch:02d}, Step {step} "
        f"(Gene norm={gene_norms.mean():.3f}±{gene_norms.std():.3f} | Guide norm={guide_norms.mean():.3f}±{guide_norms.std():.3f})",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    order_g = np.argsort(gene_det_rate)
    ax = axes[0]
    sc1 = ax.scatter(
        gene_2d[order_g, 0],
        gene_2d[order_g, 1],
        c=np.log10(gene_det_rate[order_g] + 1e-5),
        cmap="viridis",
        s=1.8,
        alpha=0.65,
        linewidths=0,
    )
    cb1 = fig.colorbar(sc1, ax=ax, fraction=0.046, pad=0.04)
    cb1.set_label("log10(Detection Rate + 1e-5)")
    ax.set_title(f"Gene Embeddings ({len(gene_emb):,} genes, 128D -> UMAP cosine)")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")

    order_gd = np.argsort(guide_norms)
    ax = axes[1]
    sc2 = ax.scatter(
        guide_2d[order_gd, 0],
        guide_2d[order_gd, 1],
        c=guide_norms[order_gd],
        cmap="magma",
        s=4.0,
        alpha=0.7,
        linewidths=0,
    )
    cb2 = fig.colorbar(sc2, ax=ax, fraction=0.046, pad=0.04)
    cb2.set_label("Embedding L2 Norm")
    ax.set_title(f"Guide Embeddings ({len(guide_emb):,} guides, 128D -> UMAP cosine)")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")

    for ax_i in axes.flat:
        ax_i.spines["top"].set_visible(False)
        ax_i.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(png_path, dpi=160)
    plt.close(fig)
    print(f"[embed_umap] Saved {png_path} in {time.perf_counter() - t0:.1f}s", flush=True)
    return step, png_path


@torch.no_grad()
def evaluate(
    model: CountBaseModel,
    dataset: SparseCSRCountBaseDataset,
    split_indices: np.ndarray,
    *,
    batch_size: int,
    max_gene_tokens: int,
    num_samples: int,
    k_chunk_size: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    max_eval_cells: int = 0,
    collect_viz: bool = False,
) -> tuple[dict[str, float], dict[str, np.ndarray] | None]:
    model.eval()
    eval_rng = np.random.default_rng(12345)
    if max_eval_cells > 0 and len(split_indices) > max_eval_cells:
        eval_ids = eval_rng.choice(split_indices, size=max_eval_cells, replace=False)
    else:
        eval_ids = split_indices

    tot_loss = tot_base_rec = tot_guide_rec = tot_kl = tot_kl_base = 0.0
    tot_base_r = tot_guide_r = tot_base_mae = tot_guide_mae = 0.0
    tot_adv_loss_base = tot_adv_loss_guided = 0.0
    tot_adv_ent_base = tot_adv_ent_guided = 0.0
    tot_adv_hits_base = tot_adv_hits_guided = 0
    tot_n = 0

    viz_c_base: list[np.ndarray] = []
    viz_batches: list[np.ndarray] = []
    viz_cl: list[np.ndarray] = []
    viz_base_ll: list[np.ndarray] = []
    viz_guide_ll: list[np.ndarray] = []
    viz_kl: list[np.ndarray] = []

    eval_iter = prefetch_batches(
        iter_batches(eval_ids, batch_size, shuffle=False, drop_last=False, rng=eval_rng),
        lambda ids: dataset.make_batch(
            ids,
            max_gene_tokens=max_gene_tokens,
            gene_keep_prob=1.0,
            rng=np.random.default_rng(int(ids[0]) + 17),
            is_train=False,
        ),
    )

    for batch in eval_iter:
        gene_indices = batch["gene_indices"].to(device, non_blocking=True)
        gene_magnitudes = batch["gene_magnitudes"].to(device, non_blocking=True)
        guide_indices = batch["guide_indices"].to(device, non_blocking=True)
        guide_magnitude = batch["guide_magnitude"].to(device, non_blocking=True)
        rna_counts = batch["rna_counts"].to(device, non_blocking=True)
        log_total_counts = batch["log_total_counts"].to(device, non_blocking=True)
        batch_ids = batch["batch_ids"].to(device, non_blocking=True)
        n = len(batch_ids)

        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(
                gene_indices=gene_indices,
                gene_magnitudes=gene_magnitudes,
                guide_indices=guide_indices,
                guide_magnitude=guide_magnitude,
                rna_counts=rna_counts,
                log_total_counts=log_total_counts,
                num_samples=num_samples,
                k_chunk_size=k_chunk_size,
            )

        base_pred = model.predict_expected_counts(
            out.z_base, log_total_counts, k_chunk_size=k_chunk_size
        )
        guide_pred = model.predict_expected_counts(
            out.z_guided, log_total_counts, k_chunk_size=k_chunk_size
        )
        base_r, base_mae = recon_pearson_and_nz_mae(base_pred, rna_counts)
        guide_r, guide_mae = recon_pearson_and_nz_mae(guide_pred, rna_counts)

        adv_logits_base = model.batch_adv_head(out.c_base.float())
        adv_logits_guided = model.batch_adv_head(out.c_guided.float())
        adv_loss_b = float(F.cross_entropy(adv_logits_base, batch_ids).item())
        adv_loss_g = float(F.cross_entropy(adv_logits_guided, batch_ids).item())
        _, ent_b = uniform_kl_and_entropy(adv_logits_base, dataset.n_batches)
        _, ent_g = uniform_kl_and_entropy(adv_logits_guided, dataset.n_batches)

        tot_loss += float(out.loss.item()) * n
        tot_base_rec += float(out.base_reconstruction.item()) * n
        tot_guide_rec += float(out.guide_reconstruction.item()) * n
        tot_kl += float(out.kl.item()) * n
        tot_kl_base += float(out.kl_base.item()) * n
        tot_base_r += base_r * n
        tot_guide_r += guide_r * n
        tot_base_mae += base_mae * n
        tot_guide_mae += guide_mae * n
        tot_adv_loss_base += adv_loss_b * n
        tot_adv_loss_guided += adv_loss_g * n
        tot_adv_ent_base += float(ent_b.item()) * n
        tot_adv_ent_guided += float(ent_g.item()) * n
        tot_adv_hits_base += int((adv_logits_base.argmax(dim=-1) == batch_ids).sum().item())
        tot_adv_hits_guided += int((adv_logits_guided.argmax(dim=-1) == batch_ids).sum().item())
        tot_n += n

        if collect_viz:
            viz_c_base.append(out.c_base.float().cpu().numpy())
            viz_batches.append(batch["batch_ids"].numpy())
            viz_cl.append(batch["cell_lines"].numpy())
            viz_base_ll.append(out.base_ll_per_cell.float().cpu().numpy())
            viz_guide_ll.append(out.guide_ll_per_cell.float().cpu().numpy())
            viz_kl.append(out.kl_per_cell.float().cpu().numpy())

    d = max(tot_n, 1)
    base_rec = tot_base_rec / d
    guide_rec = tot_guide_rec / d
    metrics = {
        "loss": tot_loss / d,
        "base_reconstruction": base_rec,
        "guide_reconstruction": guide_rec,
        "delta_reconstruction": guide_rec - base_rec,
        "kl": tot_kl / d,
        "kl_base": tot_kl_base / d,
        "base_pearson": tot_base_r / d,
        "guide_pearson": tot_guide_r / d,
        "base_nz_mae": tot_base_mae / d,
        "guide_nz_mae": tot_guide_mae / d,
        "batch_adv_loss_base": tot_adv_loss_base / d,
        "batch_adv_loss_guided": tot_adv_loss_guided / d,
        "batch_adv_top1_base": tot_adv_hits_base / d,
        "batch_adv_top1_guided": tot_adv_hits_guided / d,
        "batch_adv_entropy_base": tot_adv_ent_base / d,
        "batch_adv_entropy_guided": tot_adv_ent_guided / d,
    }
    viz_payload = None
    if collect_viz and viz_c_base:
        viz_payload = {
            "c_base": np.concatenate(viz_c_base, axis=0),
            "batches": np.concatenate(viz_batches, axis=0),
            "cell_lines": np.concatenate(viz_cl, axis=0),
            "base_ll": np.concatenate(viz_base_ll, axis=0),
            "guide_ll": np.concatenate(viz_guide_ll, axis=0),
            "kl_vals": np.concatenate(viz_kl, axis=0),
        }
    return metrics, viz_payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train refactored CountBaseModel with FairGNN Batch_ID correction")
    p.add_argument("--data-dir", type=Path, default=Path("/content/csr_bundle"))
    p.add_argument("--out-dir", type=Path, default=Path("/content/runs/count_base_fairgnn"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--micro-batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max-steps-per-epoch", type=int, default=0, help="0 = full epoch")
    p.add_argument("--max-eval-cells", type=int, default=2048, help="0 = all val cells")
    p.add_argument("--num-samples", type=int, default=100, help="K Monte Carlo particles (notebook K=100)")
    p.add_argument("--k-chunk-size", type=int, default=25, help="Chunk K particles in decoder to save VRAM")
    p.add_argument("--max-gene-tokens", type=int, default=1536, help="Randomly masked gene token budget per cell")
    p.add_argument("--gene-keep-prob", type=float, default=0.80, help="Random token retention probability (~20%% masking)")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--flow-hidden", type=int, default=256)
    p.add_argument("--flow-type", type=str, choices=("spline_coupling", "maf"), default="spline_coupling")
    p.add_argument("--decoder-hidden", type=int, default=256)
    p.add_argument("--size-factor-dim", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=5e-6)
    p.add_argument("--adv-lr", type=float, default=3e-4)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--adv-mode", type=str, choices=("maxent", "grl"), default="maxent")
    p.add_argument("--lambda-adv", type=float, default=0.5, help="Weight on FairGNN CLS batch invariance term (O(1) scale)")
    p.add_argument("--adv-warmup-epochs", type=float, default=1.0)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--print-every", type=int, default=10)
    p.add_argument("--plot-every", type=int, default=2, help="Generate periodic CLS UMAP+KL snapshot every N epochs")
    p.add_argument("--embed-umap-every", type=int, default=10, help="Plot gene & guide embedding UMAP every N batches (0=off)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trackio-project", type=str, default="count-base-model")
    p.add_argument("--run-name", type=str, default="count_base_rope_flow_fairgnn")
    p.add_argument("--trackio-share", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and device.type == "cuda"
    has_native_bf16 = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_capability(0)[0] >= 8
    )
    amp_dtype = torch.bfloat16 if has_native_bf16 else torch.float16

    args.out_dir.mkdir(parents=True, exist_ok=True)
    micro_bs = min(args.micro_batch_size, args.batch_size)
    grad_accum = max(1, math.ceil(args.batch_size / micro_bs))

    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)
    print(
        f"Precision: {'amp ' + str(amp_dtype) if use_amp else 'fp32'} | "
        f"Effective batch={args.batch_size} (micro={micro_bs}, accum={grad_accum}) | "
        f"K={args.num_samples} (chunk={args.k_chunk_size}) | "
        f"Random token budget={args.max_gene_tokens} (keep_prob={args.gene_keep_prob})",
        flush=True,
    )

    t0 = time.perf_counter()
    dataset = SparseCSRCountBaseDataset(args.data_dir)
    print(
        f"Loaded CSR dataset in {time.perf_counter() - t0:.1f}s: "
        f"train={len(dataset.train_idx):,}, val={len(dataset.val_idx):,}, test={len(dataset.test_idx):,} | "
        f"genes={dataset.n_genes:,}, guides={dataset.n_guides:,}, batches={dataset.n_batches}, cell_lines={dataset.n_cell_lines}",
        flush=True,
    )

    model = CountBaseModel(
        n_genes=dataset.n_genes,
        n_batches=dataset.n_batches,
        gene_keys=[str(g) for g in dataset.ensg_ids],
        guide_keys=list(range(dataset.n_guides)),
        dim=args.dim,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        keep_fraction=1.0,  # Random token masking is applied cleanly per cell with shared base/guided mask
        flow_hidden_features=args.flow_hidden,
        flow_type=args.flow_type,
        decoder_hidden_dim=args.decoder_hidden,
        size_factor_dim=args.size_factor_dim,
        size_factor_min=0.0,
        size_factor_max=15.0,
        use_sdpa=True,
        grad_checkpoint=args.grad_checkpoint,
    ).to(device)

    adv_param_ids = {id(p) for p in model.batch_adv_head.parameters()}
    main_params = [p for p in model.parameters() if id(p) not in adv_param_ids]
    adv_params = list(model.batch_adv_head.parameters())

    n_params = sum(p.numel() for p in model.parameters())
    n_adv_params = sum(p.numel() for p in adv_params)
    print(
        f"Model parameters: {n_params:,} (main={n_params - n_adv_params:,}, FairGNN batch_adv={n_adv_params:,}) | "
        f"adv_mode={args.adv_mode}, lambda_adv={args.lambda_adv}",
        flush=True,
    )

    optimizer = AdamW(main_params, lr=args.lr, weight_decay=args.weight_decay)
    adv_optimizer = AdamW(adv_params, lr=args.adv_lr, weight_decay=1e-2)

    full_steps_per_epoch = math.ceil(len(dataset.train_idx) / args.batch_size)
    steps_per_epoch = (
        min(full_steps_per_epoch, args.max_steps_per_epoch)
        if args.max_steps_per_epoch > 0
        else full_steps_per_epoch
    )
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    adv_warmup_steps = int(args.adv_warmup_epochs * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-3, (step + 1) / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_ratio = args.min_lr / args.lr
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    # Trackio setup
    trackio_mod = None
    track_dir = (args.out_dir / ".trackio").resolve()
    track_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TRACKIO_DIR"] = str(track_dir)
    try:
        import trackio as _trackio

        _trackio.init(
            project=args.trackio_project,
            name=args.run_name,
            config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
            | {"n_params": n_params},
            auto_log_gpu=False,
            auto_log_cpu=False,
        )
        trackio_mod = _trackio
        print(f"Trackio initialized -> {track_dir} (project={args.trackio_project}, run={args.run_name})", flush=True)
        if args.trackio_share:
            try:
                _trackio.show(
                    project=args.trackio_project,
                    open_browser=False,
                    block_thread=False,
                    share=True,
                )
            except Exception as exc:
                print(f"Warning: Trackio share dashboard failed ({exc})", flush=True)
    except Exception as exc:
        print(f"Warning: Trackio init failed ({exc})", flush=True)

    jsonl_path = args.out_dir / "metrics.jsonl"
    best_val_loss = float("inf")
    best_val_metrics: dict[str, float] = {}
    best_epoch = 0
    global_step = 0
    train_start = time.perf_counter()

    # Background single-worker pool for non-blocking gene & guide embedding UMAPs every N batches
    umap_pool = ThreadPoolExecutor(max_workers=1)
    pending_embed_umap: Future | None = None

    def _flush_embed_umap(wait: bool = False) -> None:
        nonlocal pending_embed_umap
        if pending_embed_umap is None:
            return
        if not wait and not pending_embed_umap.done():
            return
        try:
            snap_step, png_path = pending_embed_umap.result()
            if png_path is not None and trackio_mod is not None and hasattr(trackio_mod, "Image"):
                try:
                    trackio_mod.log(
                        {
                            "viz/gene_guide_embedding_umap": trackio_mod.Image(
                                str(png_path),
                                caption=f"Gene & Guide Embeddings UMAP (step {snap_step})",
                            )
                        },
                        step=snap_step,
                    )
                except Exception:
                    pass
        except Exception as exc:
            print(f"[embed_umap] Warning: background UMAP failed ({exc})", flush=True)
        pending_embed_umap = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        rng = np.random.default_rng(args.seed + epoch)
        ep_t0 = time.perf_counter()

        ep_loss = ep_base_rec = ep_guide_rec = ep_kl = ep_kl_base = 0.0
        ep_adv_loss = ep_adv_ent = ep_conf_kl = 0.0
        ep_adv_hits = ep_n = 0

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        # Yield effective batches as lists of micro-batches
        eff_batches = list(iter_batches(dataset.train_idx, args.batch_size, shuffle=True, drop_last=False, rng=rng))
        if args.max_steps_per_epoch > 0:
            eff_batches = eff_batches[: args.max_steps_per_epoch]

        def _make_micros(ids_all: np.ndarray) -> list[dict[str, torch.Tensor]]:
            sub_rng = np.random.default_rng(int(ids_all[0]) * 31 + epoch * 997)
            mbs = []
            for s in range(0, len(ids_all), micro_bs):
                mbs.append(
                    dataset.make_batch(
                        ids_all[s : s + micro_bs],
                        max_gene_tokens=args.max_gene_tokens,
                        gene_keep_prob=args.gene_keep_prob,
                        rng=sub_rng,
                        is_train=True,
                    )
                )
            return mbs

        train_iter = prefetch_batches(iter(eff_batches), _make_micros, max_prefetch=2)

        for step, microbatches in enumerate(train_iter, start=1):
            optimizer.zero_grad(set_to_none=True)
            adv_optimizer.zero_grad(set_to_none=True)
            batch_n = sum(len(mb["batch_ids"]) for mb in microbatches)

            lambda_adv_now = (
                args.lambda_adv * min(1.0, global_step / adv_warmup_steps)
                if adv_warmup_steps > 0
                else args.lambda_adv
            )

            s_loss = s_base_rec = s_guide_rec = s_kl = s_kl_base = 0.0
            s_adv_loss = s_adv_ent = s_conf_kl = 0.0
            s_adv_hits = 0
            step_nonfinite = False

            for mb in microbatches:
                mb_n = len(mb["batch_ids"])
                w = mb_n / batch_n

                gene_indices = mb["gene_indices"].to(device, non_blocking=True)
                gene_magnitudes = mb["gene_magnitudes"].to(device, non_blocking=True)
                guide_indices = mb["guide_indices"].to(device, non_blocking=True)
                guide_magnitude = mb["guide_magnitude"].to(device, non_blocking=True)
                rna_counts = mb["rna_counts"].to(device, non_blocking=True)
                log_total_counts = mb["log_total_counts"].to(device, non_blocking=True)
                batch_ids = mb["batch_ids"].to(device, non_blocking=True)

                # 1. Forward CountBaseModel (log-compressed per-gene ZIGP + k3 KL)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model(
                        gene_indices=gene_indices,
                        gene_magnitudes=gene_magnitudes,
                        guide_indices=guide_indices,
                        guide_magnitude=guide_magnitude,
                        rna_counts=rna_counts,
                        log_total_counts=log_total_counts,
                        num_samples=args.num_samples,
                        k_chunk_size=args.k_chunk_size,
                    )

                if not (torch.isfinite(out.loss) and torch.isfinite(out.kl) and torch.isfinite(out.kl_base)):
                    step_nonfinite = True
                    break

                # 2. FairGNN batch adversary update (on detached CLS: c_base & c_guided)
                adv_logits_b_det = model.batch_adv_head(out.c_base.detach().float())
                adv_logits_g_det = model.batch_adv_head(out.c_guided.detach().float())
                adv_loss = 0.5 * (
                    F.cross_entropy(adv_logits_b_det, batch_ids)
                    + F.cross_entropy(adv_logits_g_det, batch_ids)
                )
                (adv_loss * w).backward()

                # 3. Encoder/Flow/Decoder backward: EXACT notebook objective + FairGNN CLS batch invariance
                for p in adv_params:
                    p.requires_grad_(False)

                if args.adv_mode == "maxent":
                    conf_logits_b = model.batch_adv_head(out.c_base.float())
                    conf_logits_g = model.batch_adv_head(out.c_guided.float())
                    kl_u_b, ent_b = uniform_kl_and_entropy(conf_logits_b, dataset.n_batches)
                    kl_u_g, ent_g = uniform_kl_and_entropy(conf_logits_g, dataset.n_batches)
                    b_conf_kl = 0.5 * (kl_u_b + kl_u_g)
                    b_adv_ent = 0.5 * (ent_b + ent_g)
                    total_main_loss = out.loss + lambda_adv_now * b_conf_kl
                else:
                    # Standard FairGNN GRL on CLS representations
                    grl_b = model.batch_adv_head(grad_reverse(out.c_base.float(), lambda_adv_now))
                    grl_g = model.batch_adv_head(grad_reverse(out.c_guided.float(), lambda_adv_now))
                    grl_ce = 0.5 * (F.cross_entropy(grl_b, batch_ids) + F.cross_entropy(grl_g, batch_ids))
                    kl_u_b, ent_b = uniform_kl_and_entropy(grl_b.detach(), dataset.n_batches)
                    kl_u_g, ent_g = uniform_kl_and_entropy(grl_g.detach(), dataset.n_batches)
                    b_conf_kl = 0.5 * (kl_u_b + kl_u_g)
                    b_adv_ent = 0.5 * (ent_b + ent_g)
                    total_main_loss = out.loss + grl_ce

                scaled_main = total_main_loss * w
                if scaler.is_enabled():
                    scaler.scale(scaled_main).backward()
                else:
                    scaled_main.backward()

                for p in adv_params:
                    p.requires_grad_(True)

                with torch.no_grad():
                    hits_b = int((adv_logits_b_det.argmax(dim=-1) == batch_ids).sum().item())
                    hits_g = int((adv_logits_g_det.argmax(dim=-1) == batch_ids).sum().item())

                s_loss += float(out.loss.item()) * mb_n
                s_base_rec += float(out.base_reconstruction.item()) * mb_n
                s_guide_rec += float(out.guide_reconstruction.item()) * mb_n
                s_kl += float(out.kl.item()) * mb_n
                s_kl_base += float(out.kl_base.item()) * mb_n
                s_adv_loss += float(adv_loss.item()) * mb_n
                s_adv_ent += float(b_adv_ent.item()) * mb_n
                s_conf_kl += float(b_conf_kl.item()) * mb_n
                s_adv_hits += 0.5 * (hits_b + hits_g)

            if step_nonfinite:
                print(f"[warn] Ep {epoch:02d} Step {step:04d}: non-finite forward loss -> skipping optimizer step", flush=True)
                optimizer.zero_grad(set_to_none=True)
                adv_optimizer.zero_grad(set_to_none=True)
                continue

            # Separate gradient clipping & finite-grad guard so one freak batch can never poison weights
            adv_norm = torch.nn.utils.clip_grad_norm_(adv_params, max_norm=1.0)
            if torch.isfinite(adv_norm):
                adv_optimizer.step()

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
                main_norm = torch.nn.utils.clip_grad_norm_(main_params, max_norm=1.0)
                if torch.isfinite(main_norm):
                    scaler.step(optimizer)
                else:
                    print(f"[warn] Ep {epoch:02d} Step {step:04d}: non-finite grad norm -> skipping step", flush=True)
                scaler.update()
            else:
                main_norm = torch.nn.utils.clip_grad_norm_(main_params, max_norm=1.0)
                if torch.isfinite(main_norm):
                    optimizer.step()
                else:
                    print(f"[warn] Ep {epoch:02d} Step {step:04d}: non-finite grad norm -> skipping step", flush=True)

            scheduler.step()
            global_step += 1

            ep_loss += s_loss
            ep_base_rec += s_base_rec
            ep_guide_rec += s_guide_rec
            ep_kl += s_kl
            ep_kl_base += s_kl_base
            ep_adv_loss += s_adv_loss
            ep_adv_ent += s_adv_ent
            ep_conf_kl += s_conf_kl
            ep_adv_hits += s_adv_hits
            ep_n += batch_n

            if step % args.log_every == 0 or (args.smoke_test and step == 3):
                lr_now = scheduler.get_last_lr()[0]
                peak_gb = (
                    torch.cuda.max_memory_allocated(device) / (1024**3)
                    if device.type == "cuda"
                    else 0.0
                )
                b_base = s_base_rec / batch_n
                b_guide = s_guide_rec / batch_n
                step_metrics = {
                    "loss": s_loss / batch_n,
                    "base_reconstruction": b_base,
                    "guide_reconstruction": b_guide,
                    "delta_reconstruction": b_guide - b_base,
                    "kl": s_kl / batch_n,
                    "kl_base": s_kl_base / batch_n,
                    "batch_adv_loss": s_adv_loss / batch_n,
                    "batch_adv_top1_acc": s_adv_hits / batch_n,
                    "batch_adv_entropy": s_adv_ent / batch_n,
                    "batch_conf_kl": s_conf_kl / batch_n,
                    "lambda_adv": lambda_adv_now,
                    "lr": lr_now,
                    "peak_vram_gb": peak_gb,
                }
                inv_g = 1.0 / float(dataset.n_genes)
                if step % args.print_every == 0 or step == 1 or (args.smoke_test and step == 3):
                    print(
                        f"Ep {epoch:02d}/{args.epochs} | Step {step:04d}/{steps_per_epoch} | "
                        f"loss={step_metrics['loss']:.4f} | "
                        f"base_rec={b_base:.4f} | guide_rec={b_guide:.4f} (Δ={b_guide - b_base:+.5f}) | "
                        f"kl/G={step_metrics['kl']*inv_g:.5f} (raw={step_metrics['kl']:.2f}) | "
                        f"kl_b/G={step_metrics['kl_base']*inv_g:.5f} (raw={step_metrics['kl_base']:.1f}) | "
                        f"bAdv={step_metrics['batch_adv_loss']:.2f}({step_metrics['batch_adv_top1_acc']*100:.1f}%,H={step_metrics['batch_adv_entropy']:.2f}) | "
                        f"lr={lr_now:.2e} | vram={peak_gb:.1f}GB",
                        flush=True,
                    )
                if trackio_mod is not None:
                    trackio_mod.log({f"train_step/{k}": v for k, v in step_metrics.items()}, step=global_step)

            # Check if a background gene/guide embedding UMAP finished and log it safely on the main thread
            _flush_embed_umap(wait=False)
            if (
                not args.smoke_test
                and args.embed_umap_every > 0
                and (global_step == 1 or global_step % args.embed_umap_every == 0)
                and pending_embed_umap is None
            ):
                gene_w = model.gene_embedding_bag.embedding_bag.weight[1 : dataset.n_genes + 1].detach().float().cpu().numpy().copy()
                guide_w = model.guide_embedding_bag.embedding_bag.weight[1 : dataset.n_guides + 1].detach().float().cpu().numpy().copy()
                pending_embed_umap = umap_pool.submit(
                    save_gene_guide_embedding_umap,
                    step=global_step,
                    epoch=epoch,
                    out_dir=args.out_dir,
                    gene_emb=gene_w,
                    guide_emb=guide_w,
                    gene_det_rate=dataset.gene_det_rate,
                )

            if args.smoke_test and step >= 3:
                break

        ep_time = time.perf_counter() - ep_t0
        do_plot = (not args.smoke_test) and args.plot_every > 0 and (
            epoch == 1 or epoch == args.epochs or (epoch % args.plot_every == 0)
        )
        val_metrics, viz_payload = evaluate(
            model,
            dataset,
            dataset.val_idx,
            batch_size=micro_bs,
            max_gene_tokens=args.max_gene_tokens,
            num_samples=args.num_samples,
            k_chunk_size=args.k_chunk_size,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            max_eval_cells=micro_bs * 2 if args.smoke_test else args.max_eval_cells,
            collect_viz=do_plot,
        )

        snap_path = None
        if do_plot and viz_payload is not None:
            snap_path, knn_stats = save_periodic_snapshot(
                epoch=epoch,
                out_dir=args.out_dir,
                c_base=viz_payload["c_base"],
                batches=viz_payload["batches"],
                cell_lines=viz_payload["cell_lines"],
                base_ll=viz_payload["base_ll"],
                guide_ll=viz_payload["guide_ll"],
                kl_vals=viz_payload["kl_vals"],
                n_batches=dataset.n_batches,
                n_cell_lines=dataset.n_cell_lines,
                seed=args.seed,
            )
            val_metrics.update(knn_stats)

        tr_base = ep_base_rec / max(ep_n, 1)
        tr_guide = ep_guide_rec / max(ep_n, 1)
        row = {
            "epoch": epoch,
            "elapsed_s": round(ep_time, 2),
            "samples_per_sec": round(ep_n / max(ep_time, 1e-6), 1),
            "train_loss": ep_loss / max(ep_n, 1),
            "train_base_reconstruction": tr_base,
            "train_guide_reconstruction": tr_guide,
            "train_delta_reconstruction": tr_guide - tr_base,
            "train_kl": ep_kl / max(ep_n, 1),
            "train_kl_base": ep_kl_base / max(ep_n, 1),
            "train_batch_adv_loss": ep_adv_loss / max(ep_n, 1),
            "train_batch_adv_top1_acc": ep_adv_hits / max(ep_n, 1),
            "train_batch_adv_entropy": ep_adv_ent / max(ep_n, 1),
            "train_batch_conf_kl": ep_conf_kl / max(ep_n, 1),
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        with open(jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        if trackio_mod is not None:
            log_dict = {f"epoch/{k}": v for k, v in row.items() if k != "epoch"}
            if snap_path is not None and hasattr(trackio_mod, "Image"):
                try:
                    log_dict["viz/umap_recon_kl_snapshot"] = trackio_mod.Image(
                        str(snap_path), caption=f"Epoch {epoch} CLS UMAP + Recon + KL"
                    )
                except Exception:
                    pass
            trackio_mod.log(log_dict, step=global_step)

        inv_g = 1.0 / float(dataset.n_genes)
        print(
            f"{'=' * 100}\n"
            f"Epoch {epoch:02d}/{args.epochs} ({ep_time:.1f}s, {row['samples_per_sec']:.1f} cells/s)\n"
            f"  TRAIN | loss={row['train_loss']:.4f} | base_rec={tr_base:.4f} | guide_rec={tr_guide:.4f} "
            f"(Δ={tr_guide - tr_base:+.5f}) | kl/G={row['train_kl']*inv_g:.5f} ({row['train_kl']:.2f}) | "
            f"kl_b/G={row['train_kl_base']*inv_g:.5f} ({row['train_kl_base']:.1f}) | "
            f"bAdv={row['train_batch_adv_loss']:.3f} ({row['train_batch_adv_top1_acc']*100:.1f}%, H={row['train_batch_adv_entropy']:.2f})\n"
            f"  VAL   | loss={val_metrics['loss']:.4f} | base_rec={val_metrics['base_reconstruction']:.4f} "
            f"(r={val_metrics['base_pearson']:.3f}, nz_mae={val_metrics['base_nz_mae']:.3f}) | "
            f"guide_rec={val_metrics['guide_reconstruction']:.4f} (r={val_metrics['guide_pearson']:.3f}, "
            f"Δ={val_metrics['delta_reconstruction']:+.5f}) | kl/G={val_metrics['kl']*inv_g:.5f} ({val_metrics['kl']:.2f}) | "
            f"kl_b/G={val_metrics['kl_base']*inv_g:.5f} ({val_metrics['kl_base']:.1f})\n"
            f"  VAL FairGNN CLS | c_base bAdv={val_metrics['batch_adv_loss_base']:.3f} "
            f"({val_metrics['batch_adv_top1_base']*100:.1f}%, H={val_metrics['batch_adv_entropy_base']:.2f}) | "
            f"c_guided bAdv={val_metrics['batch_adv_loss_guided']:.3f} "
            f"({val_metrics['batch_adv_top1_guided']*100:.1f}%, H={val_metrics['batch_adv_entropy_guided']:.2f})\n"
            f"{'=' * 100}",
            flush=True,
        )

        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "val_metrics": val_metrics,
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        }
        torch.save(ckpt_payload, args.out_dir / "latest.pt")
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_val_metrics = dict(val_metrics)
            best_epoch = epoch
            torch.save(ckpt_payload, args.out_dir / "best.pt")

        if args.smoke_test:
            print("Smoke test passed!", flush=True)
            break

    _flush_embed_umap(wait=True)
    umap_pool.shutdown(wait=True)

    summary = {
        "run_name": args.run_name,
        "best_epoch": best_epoch,
        "total_elapsed_s": round(time.perf_counter() - train_start, 2),
        "n_params": n_params,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "best_val_metrics": best_val_metrics,
    }
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if trackio_mod is not None:
        try:
            trackio_mod.finish()
        except Exception:
            pass


if __name__ == "__main__":
    main()
