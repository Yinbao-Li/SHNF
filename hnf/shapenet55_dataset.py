# -*- coding: utf-8 -*-
"""ShapeNet55 completion pairs: incomplete cue → complete morphogenetic blueprint."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


def _fps_indices(points: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Farthest-point sample indices (O(n*N), fine for N<=8192)."""
    n = min(n, len(points))
    idxs = np.empty(n, dtype=np.int64)
    idxs[0] = int(rng.integers(0, len(points)))
    dist = np.full(len(points), np.inf, dtype=np.float64)
    for i in range(1, n):
        d = np.linalg.norm(points - points[idxs[i - 1]], axis=1)
        dist = np.minimum(dist, d)
        idxs[i] = int(np.argmax(dist))
    return idxs


class ShapeNet55CompletionDataset(Dataset):
    """
    Loads complete ShapeNet55 clouds and creates partial observations by random dropout.

    train.txt lines are filenames under shapenet_pc/ (e.g. ``02691156-....npy``).
    Category id = synset prefix before the first ``-``.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        n_complete: int = 1024,
        keep_ratio_min: float = 0.25,
        keep_ratio_max: float = 0.75,
        max_samples: Optional[int] = None,
        seed: int = 0,
        categories: Optional[list[str]] = None,
    ):
        self.root = Path(root)
        self.pc_dir = self.root / "shapenet_pc"
        split_name = "ShapeNet-55"
        list_path = self.root / split_name / f"{split}.txt"
        if not list_path.is_file():
            raise FileNotFoundError(list_path)

        names = [ln.strip() for ln in list_path.read_text().splitlines() if ln.strip()]
        if categories:
            cat_set = set(categories)
            names = [n for n in names if n.split("-", 1)[0] in cat_set]
        if max_samples is not None:
            names = names[: int(max_samples)]

        self.names = names
        self.n_complete = int(n_complete)
        self.keep_ratio_min = float(keep_ratio_min)
        self.keep_ratio_max = float(keep_ratio_max)
        self.seed = int(seed)

        synsets = sorted({n.split("-", 1)[0] for n in self.names})
        self.synset_to_id = {s: i for i, s in enumerate(synsets)}

    def __len__(self) -> int:
        return len(self.names)

    @property
    def num_categories(self) -> int:
        return len(self.synset_to_id)

    def _load_complete(self, name: str) -> np.ndarray:
        path = self.pc_dir / name
        if not path.is_file():
            # tolerate missing .npy suffix in list
            path = self.pc_dir / f"{name}.npy" if not name.endswith(".npy") else path
        pts = np.load(path).astype(np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"bad cloud {path}: {pts.shape}")
        return pts

    def __getitem__(self, index: int) -> dict:
        name = self.names[index]
        rng = np.random.default_rng(self.seed + index * 10007)
        complete = self._load_complete(name)

        # downsample complete
        if len(complete) > self.n_complete:
            # mixed: random subset then light FPS for coverage
            choice = rng.choice(len(complete), size=min(len(complete), self.n_complete * 2), replace=False)
            pool = complete[choice]
            fps = _fps_indices(pool, self.n_complete, rng)
            complete = pool[fps]
        elif len(complete) < self.n_complete:
            extra = rng.choice(len(complete), size=self.n_complete - len(complete), replace=True)
            complete = np.concatenate([complete, complete[extra]], axis=0)

        keep = float(rng.uniform(self.keep_ratio_min, self.keep_ratio_max))
        n_partial = max(32, int(round(self.n_complete * keep)))
        n_partial = min(n_partial, self.n_complete)
        p_idx = rng.choice(self.n_complete, size=n_partial, replace=False)
        partial = complete[p_idx]

        synset = name.split("-", 1)[0]
        return {
            "partial": torch.from_numpy(partial),
            "complete": torch.from_numpy(complete),
            "category_id": torch.tensor(self.synset_to_id[synset], dtype=torch.long),
            "synset": synset,
            "name": name,
            "keep_ratio": keep,
        }


def collate_completion(batch: list[dict]) -> dict:
    """Pad partials to max length in batch; completes are fixed-size."""
    max_p = max(b["partial"].shape[0] for b in batch)
    bsz = len(batch)
    partial = torch.zeros(bsz, max_p, 3, dtype=torch.float32)
    mask = torch.zeros(bsz, max_p, dtype=torch.bool)
    complete = torch.stack([b["complete"] for b in batch], dim=0)
    category_id = torch.stack([b["category_id"] for b in batch], dim=0)
    for i, b in enumerate(batch):
        n = b["partial"].shape[0]
        partial[i, :n] = b["partial"]
        mask[i, :n] = True
    return {
        "partial": partial,
        "partial_mask": mask,
        "complete": complete,
        "category_id": category_id,
        "synset": [b["synset"] for b in batch],
        "name": [b["name"] for b in batch],
    }
