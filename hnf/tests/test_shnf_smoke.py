# -*- coding: utf-8 -*-
"""Smoke tests for SHNF prototype (CPU, tiny subset)."""

from __future__ import annotations

from pathlib import Path

import torch

from hnf.shapenet55_dataset import ShapeNet55CompletionDataset, collate_completion
from hnf.shnf_model import SpatialHNF
from hnf.spatial_metrics import (
    attractor_consistency,
    chamfer_distance,
    fit_category_probe,
    morphogen_ablation_gap,
)


DATA = Path(__file__).resolve().parents[2] / "data" / "ShapeNet55-34"


def test_dataset_and_forward():
    assert DATA.is_dir(), f"missing {DATA}"
    ds = ShapeNet55CompletionDataset(DATA, split="train", n_complete=128, max_samples=4, seed=0)
    batch = collate_completion([ds[i] for i in range(len(ds))])
    assert batch["complete"].shape == (4, 128, 3)
    assert batch["partial"].shape[0] == 4

    model = SpatialHNF(dim=32, n_out=128, morphogen_steps=2, num_hnf_layers=1)
    out = model(batch["partial"], batch["partial_mask"], use_morphogen=True)
    assert out["pred"].shape == (4, 128, 3)
    loss = chamfer_distance(out["pred"], batch["complete"])
    loss.backward()
    assert torch.isfinite(loss)


def test_spatial_metrics_run():
    ds = ShapeNet55CompletionDataset(DATA, split="train", n_complete=64, max_samples=2, seed=1)
    batch = collate_completion([ds[0], ds[1]])
    model = SpatialHNF(dim=32, n_out=64, morphogen_steps=2, num_hnf_layers=1)
    gap = morphogen_ablation_gap(model, batch["partial"], batch["partial_mask"], batch["complete"])
    assert "ablation_gap" in gap
    attr = attractor_consistency(model, batch["complete"], seed=0)
    assert "attractor_cd" in attr
    # probe on random latents
    z = torch.randn(16, 32)
    y = torch.randint(0, 3, (16,))
    probe = fit_category_probe(z, y, n_classes=3, epochs=40)
    assert 0.0 <= probe["probe_acc"] <= 1.0
