# -*- coding: utf-8 -*-
"""Train Spatial HNF (SHNF) on ShapeNet55 morphogenetic-memory completion."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from hnf.shapenet55_dataset import ShapeNet55CompletionDataset, collate_completion
from hnf.shnf_model import SpatialHNF
from hnf.spatial_metrics import (
    attractor_consistency,
    chamfer_distance,
    collect_latents,
    fit_category_probe,
    morphogen_ablation_gap,
)


def parse_args():
    p = argparse.ArgumentParser(description="Train SHNF on ShapeNet55")
    p.add_argument(
        "--data-root",
        type=str,
        default="data/ShapeNet55-34",
        help="ShapeNet55-34 root with shapenet_pc/ and ShapeNet-55/",
    )
    p.add_argument("--output-dir", type=str, default="outputs/shnf_smoke")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--n-complete", type=int, default=512)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--morphogen-steps", type=int, default=3)
    p.add_argument("--max-train", type=int, default=256, help="cap train set for smoke; 0=all")
    p.add_argument("--max-val", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--categories",
        type=str,
        default="",
        help="optional comma-separated synset ids to subset",
    )
    return p.parse_args()


def setup_logger(log_path: Path) -> logging.Logger:
    """Console + append-to-file logger (train.log)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("shnf_train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.INFO)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    sh.setLevel(logging.INFO)
    logger.addHandler(sh)
    return logger


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    log_path = out / "train.log"
    logger = setup_logger(log_path)
    logger.info("=== SHNF training start ===")
    logger.info("time_utc=%s", datetime.now(timezone.utc).isoformat())
    logger.info("args=%s", json.dumps(vars(args), ensure_ascii=False))
    logger.info("device=%s torch=%s cuda_available=%s", device, torch.__version__, torch.cuda.is_available())
    if device.type == "cuda" and torch.cuda.is_available():
        logger.info("gpu=%s", torch.cuda.get_device_name(0))

    cats = [c.strip() for c in args.categories.split(",") if c.strip()] or None
    max_train = None if args.max_train <= 0 else args.max_train
    max_val = None if args.max_val <= 0 else args.max_val

    train_ds = ShapeNet55CompletionDataset(
        args.data_root,
        split="train",
        n_complete=args.n_complete,
        max_samples=max_train,
        seed=args.seed,
        categories=cats,
    )
    val_ds = ShapeNet55CompletionDataset(
        args.data_root,
        split="test",
        n_complete=args.n_complete,
        max_samples=max_val,
        seed=args.seed + 1,
        categories=cats,
    )
    logger.info(
        "dataset train=%d val=%d n_complete=%d categories=%d",
        len(train_ds),
        len(val_ds),
        args.n_complete,
        train_ds.num_categories,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_completion,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_completion,
    )

    model = SpatialHNF(
        dim=args.dim,
        n_out=args.n_complete,
        morphogen_steps=args.morphogen_steps,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("model_params=%d", n_params)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        n = 0
        for batch in tqdm(train_loader, desc=f"epoch {epoch}"):
            partial = batch["partial"].to(device)
            mask = batch["partial_mask"].to(device)
            complete = batch["complete"].to(device)
            out_m = model(partial, mask, use_morphogen=True)
            loss = chamfer_distance(out_m["pred"], complete)
            # mild attractor regularizer: consecutive morphogen states stay coherent
            traj = out_m["state_traj"]
            if traj.shape[1] > 1:
                loss = loss + 0.01 * (traj[:, 1:] - traj[:, :-1]).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.item()) * partial.shape[0]
            n += partial.shape[0]
        train_cd = total / max(1, n)

        model.eval()
        val_total = 0.0
        val_n = 0
        gap_acc = []
        attr_acc = []
        with torch.no_grad():
            for batch in val_loader:
                partial = batch["partial"].to(device)
                mask = batch["partial_mask"].to(device)
                complete = batch["complete"].to(device)
                pred = model(partial, mask, use_morphogen=True)["pred"]
                val_total += float(chamfer_distance(pred, complete).item()) * partial.shape[0]
                val_n += partial.shape[0]
                gap_acc.append(morphogen_ablation_gap(model, partial, mask, complete))
                attr_acc.append(attractor_consistency(model, complete, seed=args.seed + epoch))

        val_cd = val_total / max(1, val_n)
        ablation_gap = sum(g["ablation_gap"] for g in gap_acc) / max(1, len(gap_acc))
        attractor_cd = sum(a["attractor_cd"] for a in attr_acc) / max(1, len(attr_acc))
        state_cos = sum(a["state_cosine"] for a in attr_acc) / max(1, len(attr_acc))

        zs, ys = collect_latents(model, val_loader, device, max_batches=20)
        probe = fit_category_probe(zs.to(device), ys.to(device), n_classes=train_ds.num_categories)

        row = {
            "epoch": epoch,
            "train_cd": train_cd,
            "val_cd": val_cd,
            "ablation_gap": ablation_gap,
            "attractor_cd": attractor_cd,
            "state_cosine": state_cos,
            **probe,
        }
        history.append(row)
        logger.info("epoch_metrics %s", json.dumps(row, ensure_ascii=False))
        (out / "history.json").write_text(json.dumps(history, indent=2))
        torch.save({"model": model.state_dict(), "args": vars(args)}, out / "last.pt")
        logger.info("checkpoint saved → %s", out / "last.pt")

    logger.info("=== SHNF training done → %s ===", out)
    logger.info("log_file=%s history=%s", log_path, out / "history.json")


if __name__ == "__main__":
    main()
