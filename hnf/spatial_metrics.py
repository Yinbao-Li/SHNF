# -*- coding: utf-8 -*-
"""
Spatial-sense metrics for SHNF (beyond completion CD).

Hard criteria used in train/eval:
  1) Morphogen ablation gap — CD(off) - CD(on); >0 means morphogen helps.
  2) Attractor consistency — same shape, two masks; CD(pred_a, pred_b) should be small.
  3) Category linear probe — frozen latent → synset accuracy (structure in representation).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def pairwise_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a (B,N,3), b (B,M,3) -> (B,N,M)."""
    return torch.cdist(a, b, p=2)


def chamfer_distance(pred: torch.Tensor, gt: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """Symmetric L2 Chamfer. pred/gt: (B, N, 3)."""
    d = pairwise_dist(pred, gt)
    cd = d.min(dim=2).values.mean(dim=1) + d.min(dim=1).values.mean(dim=1)
    if reduction == "none":
        return cd
    if reduction == "sum":
        return cd.sum()
    return cd.mean()


@torch.no_grad()
def morphogen_ablation_gap(
    model: torch.nn.Module,
    partial: torch.Tensor,
    partial_mask: torch.Tensor,
    complete: torch.Tensor,
) -> dict[str, float]:
    """Metric 1: does turning morphogen off hurt completion?"""
    model.eval()
    out_on = model(partial, partial_mask, use_morphogen=True)
    out_off = model(partial, partial_mask, use_morphogen=False)
    cd_on = chamfer_distance(out_on["pred"], complete, reduction="mean")
    cd_off = chamfer_distance(out_off["pred"], complete, reduction="mean")
    gap = cd_off - cd_on
    return {
        "cd_on": float(cd_on.item()),
        "cd_off": float(cd_off.item()),
        "ablation_gap": float(gap.item()),
    }


@torch.no_grad()
def attractor_consistency(
    model: torch.nn.Module,
    complete: torch.Tensor,
    keep_ratio_a: float = 0.3,
    keep_ratio_b: float = 0.6,
    seed: int = 0,
) -> dict[str, float]:
    """
    Metric 2: two incomplete cues of the same blueprint → similar completions / states.

    complete: (B, N, 3)
    """
    model.eval()
    b, n, _ = complete.shape
    g = torch.Generator(device=complete.device)
    g.manual_seed(seed)

    def mask_view(ratio: float) -> tuple[torch.Tensor, torch.Tensor]:
        k = max(32, int(n * ratio))
        partial = torch.zeros(b, k, 3, device=complete.device, dtype=complete.dtype)
        pmask = torch.ones(b, k, dtype=torch.bool, device=complete.device)
        for i in range(b):
            idx = torch.randperm(n, generator=g, device=complete.device)[:k]
            partial[i] = complete[i, idx]
        return partial, pmask

    pa, ma = mask_view(keep_ratio_a)
    pb, mb = mask_view(keep_ratio_b)
    oa = model(pa, ma, use_morphogen=True)
    ob = model(pb, mb, use_morphogen=True)
    cd_preds = chamfer_distance(oa["pred"], ob["pred"], reduction="mean")
    state_cos = F.cosine_similarity(oa["state"], ob["state"], dim=-1).mean()
    return {
        "attractor_cd": float(cd_preds.item()),
        "state_cosine": float(state_cos.item()),
    }


def fit_category_probe(
    latents: torch.Tensor,
    labels: torch.Tensor,
    n_classes: int,
    epochs: int = 200,
    lr: float = 1e-1,
) -> dict[str, float]:
    """
    Metric 3: linear probe on frozen latents (trained briefly with GD).

    Chance ≈ 1/n_classes. Well above chance ⇒ spatially structured codes.
    """
    device = latents.device
    x = latents.detach()
    y = labels.detach()
    # standardize
    mu, std = x.mean(0, keepdim=True), x.std(0, keepdim=True).clamp_min(1e-5)
    x = (x - mu) / std
    probe = torch.nn.Linear(x.shape[1], n_classes).to(device)
    opt = torch.optim.LBFGS(probe.parameters(), lr=lr, max_iter=20)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(probe(x), y)
        loss.backward()
        return loss

    for _ in range(max(1, epochs // 20)):
        opt.step(closure)

    with torch.no_grad():
        pred = probe(x).argmax(dim=-1)
        acc = (pred == y).float().mean().item()
    return {"probe_acc": float(acc), "chance": float(1.0 / max(1, n_classes))}


@torch.no_grad()
def collect_latents(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    zs, ys = [], []
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        partial = batch["partial"].to(device)
        mask = batch["partial_mask"].to(device)
        out = model(partial, mask, use_morphogen=True)
        zs.append(out["state"].detach().cpu())
        ys.append(batch["category_id"].cpu())
    return torch.cat(zs, dim=0), torch.cat(ys, dim=0)
