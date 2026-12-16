#!/usr/bin/env python3
"""Generate CountBaseModel visualizations on Colab GPU:
  1. viz_reconstructions.png: Base vs Guide-Conditioned count reconstructions & log-likelihoods
  2. viz_kl_divergence.png:   KL(q(z | c_guided) || p(z | c_base)) curves, distribution & top perturbations
  3. viz_cls_fairgnn.png:     FairGNN Batch_ID invariance diagnostics & UMAPs of c_base and c_guided CLS
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
import umap

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_SRC = SCRIPT_DIR.parent / "src"
if REPO_SRC.exists():
    sys.path.insert(0, str(REPO_SRC))
if Path("/content/src").exists():
    sys.path.insert(0, "/content/src")
sys.path.insert(0, str(SCRIPT_DIR))

from custom_machine_learning_blocks.model.architecture.count_base import CountBaseModel
from train_count_base_colab import SparseCSRCountBaseDataset, iter_batches


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize CountBaseModel reconstructions, KL, and FairGNN CLS")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--metrics-jsonl", type=Path, default=None)
    p.add_argument("--data-dir", type=Path, default=Path("/content/csr_bundle"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-cells", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-samples", type=int, default=100)
    p.add_argument("--k-chunk-size", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def knn_same_rate(emb: np.ndarray, labels: np.ndarray, k: int = 15) -> float:
    idx = NearestNeighbors(n_neighbors=k + 1, metric="cosine", n_jobs=-1).fit(emb).kneighbors(emb, return_distance=False)
    return float((labels[idx[:, 1:]] == labels[:, None]).mean())


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    saved_args = ckpt.get("args", {})
    ckpt_epoch = ckpt.get("epoch", "?")

    ds = SparseCSRCountBaseDataset(args.data_dir)
    max_gene_tokens = int(saved_args.get("max_gene_tokens", 1536))

    model = CountBaseModel(
        n_genes=ds.n_genes,
        n_batches=ds.n_batches,
        gene_keys=[str(g) for g in ds.ensg_ids],
        guide_keys=list(range(ds.n_guides)),
        dim=int(saved_args.get("dim", 128)),
        n_layers=int(saved_args.get("n_layers", 6)),
        n_heads=int(saved_args.get("n_heads", 4)),
        keep_fraction=1.0,
        flow_hidden_features=int(saved_args.get("flow_hidden", 256)),
        flow_type=str(saved_args.get("flow_type", "spline_coupling")),
        decoder_hidden_dim=int(saved_args.get("decoder_hidden", 256)),
        size_factor_dim=int(saved_args.get("size_factor_dim", 32)),
        size_factor_min=0.0,
        size_factor_max=15.0,
        use_sdpa=True,
        grad_checkpoint=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"[viz] Loaded epoch {ckpt_epoch} model on {device} in {time.perf_counter() - t0:.1f}s", flush=True)

    rng = np.random.default_rng(args.seed)
    pool = np.concatenate([ds.val_idx, ds.test_idx])
    n_cells = min(args.n_cells, len(pool))
    chosen = rng.choice(pool, size=n_cells, replace=False)

    use_amp = device.type == "cuda"
    has_native_bf16 = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_capability(0)[0] >= 8
    )
    amp_dtype = torch.bfloat16 if has_native_bf16 else torch.float16

    base_ll_all, guide_ll_all, kl_all = [], [], []
    base_r_all, guide_r_all = [], []
    c_base_all, c_guided_all = [], []
    batches_all, cl_all, lib_all, tgene_all = [], [], [], []

    # Gene-level pseudo-bulk mean observed vs predicted counts across all 36,518 genes
    gene_obs_sum = np.zeros(ds.n_genes, dtype=np.float64)
    gene_base_sum = np.zeros(ds.n_genes, dtype=np.float64)
    gene_guide_sum = np.zeros(ds.n_genes, dtype=np.float64)

    print(f"[viz] Evaluating {n_cells:,} held-out cells (K={args.num_samples})...", flush=True)
    with torch.no_grad():
        for ids in iter_batches(chosen, args.batch_size, shuffle=False, drop_last=False, rng=rng):
            batch = ds.make_batch(
                ids,
                max_gene_tokens=max_gene_tokens,
                gene_keep_prob=1.0,
                rng=np.random.default_rng(int(ids[0]) + 17),
                is_train=False,
            )
            gene_indices = batch["gene_indices"].to(device, non_blocking=True)
            gene_magnitudes = batch["gene_magnitudes"].to(device, non_blocking=True)
            guide_indices = batch["guide_indices"].to(device, non_blocking=True)
            guide_magnitude = batch["guide_magnitude"].to(device, non_blocking=True)
            rna_counts = batch["rna_counts"].to(device, non_blocking=True)
            log_total_counts = batch["log_total_counts"].to(device, non_blocking=True)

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

            base_pred = model.predict_expected_counts(out.z_base, log_total_counts, k_chunk_size=args.k_chunk_size)
            guide_pred = model.predict_expected_counts(out.z_guided, log_total_counts, k_chunk_size=args.k_chunk_size)

            # Per-cell Pearson r in log1p space
            lt = torch.log1p(rna_counts.float())
            lb = torch.log1p(base_pred.clamp_min(0.0))
            lg = torch.log1p(guide_pred.clamp_min(0.0))
            lt_c = lt - lt.mean(dim=-1, keepdim=True)
            lb_c = lb - lb.mean(dim=-1, keepdim=True)
            lg_c = lg - lg.mean(dim=-1, keepdim=True)
            rb = (lb_c * lt_c).sum(dim=-1) / (lb_c.square().sum(dim=-1) * lt_c.square().sum(dim=-1)).clamp_min(1e-12).sqrt()
            rg = (lg_c * lt_c).sum(dim=-1) / (lg_c.square().sum(dim=-1) * lt_c.square().sum(dim=-1)).clamp_min(1e-12).sqrt()

            gene_obs_sum += rna_counts.float().sum(dim=0).cpu().numpy()
            gene_base_sum += base_pred.sum(dim=0).cpu().numpy()
            gene_guide_sum += guide_pred.sum(dim=0).cpu().numpy()

            base_ll_all.append(out.base_ll_per_cell.float().cpu().numpy())
            guide_ll_all.append(out.guide_ll_per_cell.float().cpu().numpy())
            kl_all.append(out.kl_per_cell.float().cpu().numpy())
            base_r_all.append(rb.cpu().numpy())
            guide_r_all.append(rg.cpu().numpy())
            c_base_all.append(out.c_base.float().cpu().numpy())
            c_guided_all.append(out.c_guided.float().cpu().numpy())
            batches_all.append(batch["batch_ids"].numpy())
            cl_all.append(batch["cell_lines"].numpy())
            lib_all.append(batch["library_size"].numpy())
            tgene_all.append(ds.gene_labels[ids].astype(np.int32))

    base_ll = np.concatenate(base_ll_all)
    guide_ll = np.concatenate(guide_ll_all)
    delta_ll = guide_ll - base_ll
    kl_vals = np.concatenate(kl_all)
    base_r = np.concatenate(base_r_all)
    guide_r = np.concatenate(guide_r_all)
    c_base = np.concatenate(c_base_all)
    c_guided = np.concatenate(c_guided_all)
    batches = np.concatenate(batches_all)
    cell_lines = np.concatenate(cl_all)
    lib_sizes = np.concatenate(lib_all)
    target_genes = np.concatenate(tgene_all)

    gene_obs_mean = np.log1p(gene_obs_sum / n_cells)
    gene_base_mean = np.log1p(gene_base_sum / n_cells)
    gene_guide_mean = np.log1p(gene_guide_sum / n_cells)

    bulk_r_base = float(np.corrcoef(gene_obs_mean, gene_base_mean)[0, 1])
    bulk_r_guide = float(np.corrcoef(gene_obs_mean, gene_guide_mean)[0, 1])

    # Load epoch history if present
    hist: list[dict] = []
    if args.metrics_jsonl is not None and args.metrics_jsonl.exists():
        with open(args.metrics_jsonl, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    hist.append(json.loads(line))

    # =========================================================================
    # FIGURE 1: Base vs Guide-Conditioned Reconstruction
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15, 12.5), dpi=220)
    fig.suptitle(
        f"CountBaseModel Reconstruction: Base vs Guide-Conditioned (Epoch {ckpt_epoch}, N={n_cells:,} held-out cells, K={args.num_samples})\n"
        f"Base mean r={base_r.mean():.3f} (pseudo-bulk r={bulk_r_base:.4f}) | "
        f"Guided mean r={guide_r.mean():.3f} (pseudo-bulk r={bulk_r_guide:.4f}) | "
        f"Mean ΔLL (Guided - Base)={delta_ll.mean():+.5f}",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    lim = max(float(gene_obs_mean.max()), float(gene_base_mean.max()), float(gene_guide_mean.max())) * 1.04

    ax = axes[0, 0]
    ax.scatter(gene_obs_mean, gene_base_mean, s=2.5, alpha=0.35, color="#1f77b4", linewidths=0)
    ax.plot([0, lim], [0, lim], "r--", lw=1.2, alpha=0.8)
    ax.set_xlim(-0.05, lim)
    ax.set_ylim(-0.05, lim)
    ax.set_title(f"Base Model: Mean Gene Expression (36,518 genes, r={bulk_r_base:.4f})")
    ax.set_xlabel("Observed log1p(mean count)")
    ax.set_ylabel("Base Predicted log1p(mean count)")

    ax = axes[0, 1]
    ax.scatter(gene_obs_mean, gene_guide_mean, s=2.5, alpha=0.35, color="#2ca02c", linewidths=0)
    ax.plot([0, lim], [0, lim], "r--", lw=1.2, alpha=0.8)
    ax.set_xlim(-0.05, lim)
    ax.set_ylim(-0.05, lim)
    ax.set_title(f"Guide-Conditioned Model: Mean Gene Expression (36,518 genes, r={bulk_r_guide:.4f})")
    ax.set_xlabel("Observed log1p(mean count)")
    ax.set_ylabel("Guided Predicted log1p(mean count)")

    ax = axes[1, 0]
    p1, p99 = np.percentile(np.concatenate([base_ll, guide_ll]), [1, 99])
    bins = np.linspace(p1, p99, 60)
    ax.hist(base_ll, bins=bins, alpha=0.55, color="#1f77b4", label=f"Base LL ({base_ll.mean():.4f})")
    ax.hist(guide_ll, bins=bins, alpha=0.55, color="#2ca02c", label=f"Guided LL ({guide_ll.mean():.4f})")
    ax.legend(framealpha=0.9)
    ax.set_title("Per-Cell Mean ZIGP Reconstruction Log-Likelihood (Base vs Guided)")
    ax.set_xlabel("Per-Gene Mean ZIGP Log-Likelihood (36,518 genes)")
    ax.set_ylabel("Cell Count")

    ax = axes[1, 1]
    dp1, dp99 = np.percentile(delta_ll, [1, 99])
    ax.hist(delta_ll[(delta_ll >= dp1) & (delta_ll <= dp99)], bins=60, color="#9467bd", alpha=0.75)
    ax.axvline(0.0, color="black", linestyle="--", lw=1.2)
    ax.axvline(delta_ll.mean(), color="red", linestyle="-", lw=1.5, label=f"Mean ΔLL = {delta_ll.mean():+.5f}")
    frac_pos = float((delta_ll > 0).mean()) * 100.0
    ax.legend(framealpha=0.9)
    ax.set_title(f"Reconstruction Gain: Guided LL - Base LL ({frac_pos:.1f}% cells improved)")
    ax.set_xlabel("Δ Log-Likelihood (Guided - Base)")
    ax.set_ylabel("Cell Count")

    for ax_i in axes.flat:
        ax_i.spines["top"].set_visible(False)
        ax_i.spines["right"].set_visible(False)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(args.out_dir / "viz_reconstructions.png", dpi=220)
    plt.close(fig)
    print(f"[viz] Saved viz_reconstructions.png", flush=True)

    # =========================================================================
    # FIGURE 2: KL(q(z | c_guided) || p(z | c_base))
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15, 12.5), dpi=220)
    fig.suptitle(
        f"Variational Flow KL Divergence: KL(q(z | c_guided) || p(z | c_base)) (Epoch {ckpt_epoch}, N={n_cells:,})\n"
        f"Mean KL={kl_vals.mean():.3f} | Median={np.median(kl_vals):.3f} | 95th pct={np.percentile(kl_vals, 95):.3f}",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    ax = axes[0, 0]
    if hist:
        eps = [r["epoch"] for r in hist]
        ax.plot(eps, [-r["train_base_reconstruction"] for r in hist], "o-", color="#1f77b4", label="Train Base NLL")
        ax.plot(eps, [-r["val_base_reconstruction"] for r in hist], "s--", color="#1f77b4", alpha=0.7, label="Val Base NLL")
        ax.plot(eps, [-r["train_guide_reconstruction"] for r in hist], "o-", color="#2ca02c", label="Train Guided NLL")
        ax.plot(eps, [-r["val_guide_reconstruction"] for r in hist], "s--", color="#2ca02c", alpha=0.7, label="Val Guided NLL")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Negative Log-Likelihood (-Reconstruction)")
        ax.set_title("Base vs Guided Reconstruction NLL Over Training")
        ax.legend(fontsize=8.5, framealpha=0.9)
    else:
        ax.text(0.5, 0.5, "No metrics.jsonl history", ha="center", va="center")

    ax = axes[0, 1]
    if hist:
        eps = [r["epoch"] for r in hist]
        ax.plot(eps, [r["train_kl"] for r in hist], "o-", color="#d62728", label="Train KL(q_guided || p_base)")
        ax.plot(eps, [r["val_kl"] for r in hist], "s--", color="#ff7f0e", label="Val KL(q_guided || p_base)")
        if "val_kl_base" in hist[0]:
            ax.plot(eps, [r["val_kl_base"] for r in hist], "^:", color="#9467bd", label="Val KL(p_base || N(0,I))")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("KL Divergence (nats)")
        ax.set_title("KL Divergence Trajectories Over Epochs")
        ax.legend(fontsize=8.5, framealpha=0.9)
    else:
        ax.text(0.5, 0.5, "No metrics.jsonl history", ha="center", va="center")

    ax = axes[1, 0]
    kp1, kp99 = np.percentile(kl_vals, [1, 99])
    ax.hist(kl_vals[(kl_vals >= kp1) & (kl_vals <= kp99)], bins=60, color="#d62728", alpha=0.75)
    ax.axvline(kl_vals.mean(), color="black", linestyle="-", lw=1.5, label=f"Mean={kl_vals.mean():.3f}")
    ax.axvline(np.median(kl_vals), color="blue", linestyle="--", lw=1.5, label=f"Median={np.median(kl_vals):.3f}")
    ax.legend(framealpha=0.9)
    ax.set_title("Per-Cell KL(q(z | c_guided) || p(z | c_base)) Distribution")
    ax.set_xlabel("KL Divergence (nats)")
    ax.set_ylabel("Cell Count")

    ax = axes[1, 1]
    # Top-15 perturbed target genes with >= 10 held-out cells, ranked by mean KL
    uniq_g, cnt_g = np.unique(target_genes[target_genes >= 0], return_counts=True)
    elig = uniq_g[cnt_g >= 10]
    if len(elig) > 0:
        g_means = np.array([kl_vals[target_genes == g].mean() for g in elig])
        top_order = np.argsort(-g_means)[:15]
        top_g = elig[top_order]
        top_m = g_means[top_order]
        y_pos = np.arange(len(top_g))
        ax.barh(y_pos, top_m[::-1], color="#d62728", alpha=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"Target #{g} (n={int((target_genes == g).sum())})" for g in top_g[::-1]], fontsize=8.5)
        ax.set_xlabel("Mean KL(q || p) (nats)")
        ax.set_title("Top-15 Perturbed Target Genes by Mean KL Shift (n >= 10)")
    else:
        ax.scatter(kl_vals, delta_ll, s=4, alpha=0.4, color="#d62728")
        ax.set_xlabel("KL(q || p)")
        ax.set_ylabel("Δ Reconstruction LL")
        ax.set_title("KL Divergence vs Reconstruction Gain")

    for ax_i in axes.flat:
        ax_i.spines["top"].set_visible(False)
        ax_i.spines["right"].set_visible(False)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(args.out_dir / "viz_kl_divergence.png", dpi=220)
    plt.close(fig)
    print(f"[viz] Saved viz_kl_divergence.png", flush=True)

    # =========================================================================
    # FIGURE 3: FairGNN Batch_ID Invariance on CLS (c_base & c_guided)
    # =========================================================================
    knn_bt_base = knn_same_rate(c_base, batches, k=15)
    knn_bt_guided = knn_same_rate(c_guided, batches, k=15)
    knn_cl_base = knn_same_rate(c_base, cell_lines, k=15)
    print(
        f"[viz] CLS kNN(15) same-label: c_base Batch={knn_bt_base*100:.1f}%, "
        f"c_guided Batch={knn_bt_guided*100:.1f}%, c_base Cell_Line={knn_cl_base*100:.1f}%",
        flush=True,
    )

    umap_base = umap.UMAP(n_neighbors=30, min_dist=0.3, metric="cosine", random_state=args.seed).fit_transform(c_base)
    umap_guided = umap.UMAP(n_neighbors=30, min_dist=0.3, metric="cosine", random_state=args.seed).fit_transform(c_guided)

    fig, axes = plt.subplots(2, 2, figsize=(15, 12.5), dpi=220)
    fig.suptitle(
        f"FairGNN Batch_ID Correction on CLS Representations (Epoch {ckpt_epoch}, N={n_cells:,})\n"
        f"kNN(15) Same-Batch Rate: c_base={knn_bt_base*100:.1f}% | c_guided={knn_bt_guided*100:.1f}% | "
        f"c_base Same-Cell_Line={knn_cl_base*100:.1f}%",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    perm_bt = rng.permutation(ds.n_batches)
    bt_col = perm_bt[batches]

    ax = axes[0, 0]
    ax.scatter(umap_base[:, 0], umap_base[:, 1], c=bt_col, cmap="turbo", s=5, alpha=0.65, linewidths=0)
    ax.set_title(f"c_base CLS UMAP colored by Batch_ID (56 batches, kNN={knn_bt_base*100:.1f}%)")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")

    ax = axes[0, 1]
    ax.scatter(umap_guided[:, 0], umap_guided[:, 1], c=bt_col, cmap="turbo", s=5, alpha=0.65, linewidths=0)
    ax.set_title(f"c_guided CLS UMAP colored by Batch_ID (56 batches, kNN={knn_bt_guided*100:.1f}%)")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")

    ax = axes[1, 0]
    cmap_cl = plt.get_cmap("tab20")
    extra_cl = plt.get_cmap("Dark2")
    cl_pal = np.array([cmap_cl(i % 20) if i < 20 else extra_cl((i - 20) % 8) for i in range(ds.n_cell_lines)])
    ax.scatter(umap_base[:, 0], umap_base[:, 1], c=cl_pal[cell_lines], s=5, alpha=0.65, linewidths=0)
    ax.set_title(f"c_base CLS UMAP colored by Cell_Line (24 cell lines, kNN={knn_cl_base*100:.1f}%)")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")

    ax = axes[1, 1]
    if hist:
        eps = [r["epoch"] for r in hist]
        ax.plot(eps, [r["val_batch_adv_top1_base"] * 100.0 for r in hist], "o-", color="#1f77b4", label="Val c_base Batch Top-1 (%)")
        ax.plot(eps, [r["val_batch_adv_top1_guided"] * 100.0 for r in hist], "s--", color="#2ca02c", label="Val c_guided Batch Top-1 (%)")
        ax.axhline(100.0 / ds.n_batches, color="red", linestyle=":", lw=1.3, label=f"Uniform Chance ({100.0/ds.n_batches:.2f}%)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Batch Adversary Top-1 Accuracy (%)")
        ax.set_title("FairGNN Batch_ID Adversary Accuracy on CLS Over Epochs")
        ax.legend(framealpha=0.9)
    else:
        ax.text(0.5, 0.5, "No metrics.jsonl history", ha="center", va="center")

    for ax_i in axes.flat:
        ax_i.spines["top"].set_visible(False)
        ax_i.spines["right"].set_visible(False)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(args.out_dir / "viz_cls_fairgnn.png", dpi=220)
    plt.close(fig)
    print(f"[viz] Saved viz_cls_fairgnn.png", flush=True)

    np.savez_compressed(
        args.out_dir / "viz_data.npz",
        cell_indices=chosen,
        base_ll=base_ll.astype(np.float32),
        guide_ll=guide_ll.astype(np.float32),
        delta_ll=delta_ll.astype(np.float32),
        kl_per_cell=kl_vals.astype(np.float32),
        base_pearson=base_r.astype(np.float32),
        guide_pearson=guide_r.astype(np.float32),
        umap_c_base=umap_base.astype(np.float32),
        umap_c_guided=umap_guided.astype(np.float32),
        batches=batches.astype(np.int32),
        cell_lines=cell_lines.astype(np.int32),
        lib_sizes=lib_sizes.astype(np.float32),
        target_genes=target_genes.astype(np.int32),
        gene_obs_mean=gene_obs_mean.astype(np.float32),
        gene_base_mean=gene_base_mean.astype(np.float32),
        gene_guide_mean=gene_guide_mean.astype(np.float32),
        knn_batch_base=np.array([knn_bt_base], dtype=np.float32),
        knn_batch_guided=np.array([knn_bt_guided], dtype=np.float32),
        knn_cell_line_base=np.array([knn_cl_base], dtype=np.float32),
    )
    print(f"[viz] All visualizations & viz_data.npz completed in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
