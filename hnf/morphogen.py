# -*- coding: utf-8 -*-
"""Electro-morphogenesis modulator: slow bias / rho fields (not coordinate regression)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MorphogenCell(nn.Module):
    """One step of bioelectric-like state update → FiLM + density bias."""

    def __init__(self, dim: int, hidden: int = 128):
        super().__init__()
        self.upd = nn.GRUCell(dim, dim)
        self.to_film = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim * 2),
        )
        self.to_rho = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        state: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            state: (B, D) morphogenetic memory state
            context: (B, D) pooled sensory summary
        Returns:
            new_state, film (B, 2D) as scale|shift, rho_bias (B, 1)
        """
        new_state = self.upd(context, state)
        film = self.to_film(new_state)
        rho_bias = self.to_rho(new_state)
        return new_state, film, rho_bias


class MorphogenModulator(nn.Module):
    """
    Unrolled morphogen dynamics.

    Does not predict XYZ. Emits time-varying FiLM and a global rho bias that
    constrain / guide the HNF trunk toward spatially selective activity.
    """

    def __init__(self, dim: int, hidden: int = 128, steps: int = 3):
        super().__init__()
        self.steps = int(steps)
        self.cell = MorphogenCell(dim, hidden=hidden)
        self.state0 = nn.Parameter(torch.zeros(dim))

    def forward(
        self,
        context: torch.Tensor,
        steps: int | None = None,
    ) -> dict[str, torch.Tensor]:
        n_steps = self.steps if steps is None else int(steps)
        state = self.state0.unsqueeze(0).expand(context.shape[0], -1).contiguous()
        films: list[torch.Tensor] = []
        rhos: list[torch.Tensor] = []
        states: list[torch.Tensor] = []
        for _ in range(max(1, n_steps)):
            state, film, rho_bias = self.cell(state, context)
            films.append(film)
            rhos.append(rho_bias)
            states.append(state)
        # use final bias; keep trajectory for attractor / diagnostics
        return {
            "state": state,
            "film": films[-1],
            "rho_bias": rhos[-1],
            "state_traj": torch.stack(states, dim=1),  # (B, T, D)
            "film_traj": torch.stack(films, dim=1),
        }


def apply_film(feats: torch.Tensor, film: torch.Tensor) -> torch.Tensor:
    """FiLM: y = x * (1 + scale) + shift. film is (B, 2D)."""
    d = feats.shape[-1]
    scale, shift = film[:, :d], film[:, d:]
    while scale.dim() < feats.dim():
        scale = scale.unsqueeze(1)
        shift = shift.unsqueeze(1)
    return feats * (1.0 + torch.tanh(scale)) + shift
