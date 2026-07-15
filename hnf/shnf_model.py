# -*- coding: utf-8 -*-
"""Spatial HNF: HNF trunk + electro-morphogenesis modulation for point completion."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from hnf.kernel import HuygensKernel
from hnf.morphogen import MorphogenModulator, apply_film


class PointEncoder(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(3, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        return self.mlp(xyz)


class GeometricHuygensBlock(nn.Module):
    """Propagate features with a Huygens kernel on XYZ geometry."""

    def __init__(
        self,
        dim: int,
        gamma: float = 2.0,
        omega: float = 1.0,
        learnable: bool = True,
    ):
        super().__init__()
        self.kernel = HuygensKernel(
            gamma=gamma,
            omega=omega,
            causal=False,
            wave_speed=1.0,
            learnable_gamma=learnable,
            learnable_omega=learnable,
            distance_mode="feature",
            use_complex=True,
        )
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        coords: torch.Tensor,
        feats: torch.Tensor,
        rho: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # K: (B, N, N) from geometric coords
        k = self.kernel(coords, t=None, rho=rho)
        k = k.real if torch.is_complex(k) else k
        if mask is not None:
            # mask keys: (B, N) True = valid
            key_mask = mask.unsqueeze(1)  # (B, 1, N)
            k = k.masked_fill(~key_mask, -1e9)
        w = torch.softmax(k, dim=-1)
        if mask is not None:
            w = w * mask.unsqueeze(1).float()
            w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        out = torch.matmul(w, feats)
        return self.norm(feats + self.proj(out))


class FoldDecoder(nn.Module):
    """Folding-style decoder: global latent + 2D grid → XYZ."""

    def __init__(self, dim: int, n_out: int = 1024):
        super().__init__()
        self.n_out = int(n_out)
        g = int(n_out**0.5)
        if g * g < n_out:
            g += 1
        xs = torch.linspace(-1.0, 1.0, g)
        grid = torch.stack(torch.meshgrid(xs, xs, indexing="ij"), dim=-1).reshape(-1, 2)[:n_out]
        self.register_buffer("grid", grid, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(dim + 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 3),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        b = latent.shape[0]
        grid = self.grid.unsqueeze(0).expand(b, -1, -1)
        z = latent.unsqueeze(1).expand(-1, self.n_out, -1)
        return self.mlp(torch.cat([z, grid], dim=-1))


class SpatialHNF(nn.Module):
    """
    SHNF prototype.

    Morphogen emits FiLM + rho bias; HNF propagates on partial geometry;
    decoder reconstructs a complete point cloud (morphogenetic memory task).
    """

    def __init__(
        self,
        dim: int = 64,
        n_out: int = 1024,
        morphogen_steps: int = 3,
        num_hnf_layers: int = 2,
    ):
        super().__init__()
        self.dim = dim
        self.n_out = n_out
        self.morphogen_steps = morphogen_steps
        self.encoder = PointEncoder(dim)
        self.morphogen = MorphogenModulator(dim, hidden=dim * 2, steps=morphogen_steps)
        self.blocks = nn.ModuleList(
            [GeometricHuygensBlock(dim) for _ in range(num_hnf_layers)]
        )
        self.pool = nn.Linear(dim, dim)
        self.decoder = FoldDecoder(dim, n_out=n_out)
        self.rho_base = nn.Parameter(torch.tensor(1.0))

    def encode_partial(
        self,
        partial: torch.Tensor,
        partial_mask: Optional[torch.Tensor] = None,
        use_morphogen: bool = True,
        morphogen_steps: Optional[int] = None,
    ) -> dict[str, torch.Tensor]:
        feats = self.encoder(partial)  # (B, N, D)
        if partial_mask is None:
            partial_mask = torch.ones(partial.shape[:2], dtype=torch.bool, device=partial.device)

        # masked mean pool → sensory context
        m = partial_mask.unsqueeze(-1).float()
        context = (feats * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        context = self.pool(context)

        if use_morphogen:
            morph = self.morphogen(context, steps=morphogen_steps)
            feats = apply_film(feats, morph["film"])
            rho_bias = morph["rho_bias"]  # (B, 1)
            state = morph["state"]
            state_traj = morph["state_traj"]
        else:
            # zero morphogen: identity FiLM, no extra rho
            rho_bias = torch.zeros(partial.shape[0], 1, device=partial.device)
            state = context
            state_traj = context.unsqueeze(1)

        # rho: (B, N) — morphogen bias modulates medium density on each secondary source
        rho = F.softplus(self.rho_base + rho_bias).expand(-1, partial.shape[1])
        h = feats
        for blk in self.blocks:
            h = blk(partial, h, rho=rho, mask=partial_mask)

        m = partial_mask.unsqueeze(-1).float()
        latent = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        if use_morphogen:
            latent = latent + state
        return {
            "latent": latent,
            "state": state,
            "state_traj": state_traj,
            "rho": rho,
            "feats": h,
        }

    def forward(
        self,
        partial: torch.Tensor,
        partial_mask: Optional[torch.Tensor] = None,
        use_morphogen: bool = True,
        morphogen_steps: Optional[int] = None,
    ) -> dict[str, torch.Tensor]:
        enc = self.encode_partial(
            partial,
            partial_mask=partial_mask,
            use_morphogen=use_morphogen,
            morphogen_steps=morphogen_steps,
        )
        pred = self.decoder(enc["latent"])
        enc["pred"] = pred
        return enc
