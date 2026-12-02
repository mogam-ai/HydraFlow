"""Denoiser wrapper for HydraRNA."""

import math

import torch
import torch.nn as nn

from hydraflow.hydraRNA import build_hydraRNA


def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freq = torch.exp(-torch.arange(half, device=t.device, dtype=torch.float32) * (math.log(10000.0) / half))
    emb = t[:, None].float() * freq[None, :]
    return torch.cat([emb.sin(), emb.cos()], dim=-1)


class HydraDenoiser(nn.Module):
    """HydraRNA backbone with unified conditioning via adaLN.

    All conditioning signals (time, features) are projected to the same
    embedding space and summed into a single cond vector for adaLN.
    """

    def __init__(self, encoder, embed_dim: int = 1024, cond_dim: int = 256, n_cond_features: int = 0):
        """
        Args:
            encoder: HydraAttRNAEncoder with adaln=True
            embed_dim: model embedding dimension
            cond_dim: conditioning MLP hidden dimension
            n_cond_features: number of scalar conditioning features (e.g. MRL score).
                             0 = time-only conditioning.
        """
        super().__init__()
        self.encoder = encoder
        self.embed_dim = embed_dim

        # time → cond
        self.time_mlp = nn.Sequential(
            nn.Linear(embed_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, embed_dim),
        )
        nn.init.zeros_(self.time_mlp[-1].weight)
        nn.init.zeros_(self.time_mlp[-1].bias)

        # feature → cond (optional)
        self.cond_mlp = None
        if n_cond_features > 0:
            self.cond_mlp = nn.Sequential(
                nn.Linear(n_cond_features, cond_dim),
                nn.SiLU(),
                nn.Linear(cond_dim, embed_dim),
            )
            nn.init.zeros_(self.cond_mlp[-1].weight)
            nn.init.zeros_(self.cond_mlp[-1].bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond_features: torch.Tensor | None = None):
        """
        Args:
            x: [B, L] token ids
            t: [B] timestep in [0, 1]
            cond_features: [B, n_cond_features] optional conditioning features
        Returns:
            logits: [B, L, V]
        """
        cond = self.time_mlp(sinusoidal_embedding(t, self.embed_dim))
        if cond_features is not None and self.cond_mlp is not None:
            cond = cond + self.cond_mlp(cond_features)

        features, _ = self.encoder.extract_features(x, cond_emb=cond)
        return self.encoder.lm_head(features)


def build_denoiser(weight_path: str, adaln: bool = True, embed_dim: int = 1024, cond_dim: int = 256,
                   n_cond_features: int = 0) -> HydraDenoiser:
    encoder = build_hydraRNA(weight_path=weight_path, adaln=adaln, cond_dim=cond_dim)
    return HydraDenoiser(encoder, embed_dim=embed_dim, cond_dim=cond_dim,
                         n_cond_features=n_cond_features)
