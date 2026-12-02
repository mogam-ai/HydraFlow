"""Posterior-guided denoiser distribution for the two-moon toy benchmark.

Reweights the base model's per-position posterior p_1|t(. | x_t) by a learned
guidance value h, then renormalizes:

    q(y) propto p_1|t(y | x_t) * h(y | x_t) ** gamma

gamma = 1 is plain posterior guidance; gamma > 1 sharpens it. The exponent is
what the toy sweep varies, so it is a constructor argument rather than a
hard-coded 1.

Kept here rather than in the upstream ``utils.py`` (see fetch_upstream.sh) so
that file can be dropped in unmodified.
"""

from __future__ import annotations

import torch

EPS = 1e-16


def guided_posterior(x, t, posterior_model, guidance_model, guidance_strength: float = 1.0):
    """q(. | x_t) as above.

    x: (batch, length) current state
    t: (batch,) time
    posterior_model: returns (batch, length, vocab) probabilities
    guidance_model:  returns (batch, length, vocab) non-negative guidance values
    returns: (batch, length, vocab), rows summing to 1
    """
    probs = posterior_model(x, t)
    weights = guidance_model(x, t) ** guidance_strength
    out = weights * probs + EPS
    return out / out.sum(dim=-1, keepdim=True)


class WrappedConditionalProb:
    """Callable adapter so a guided posterior can stand in for a plain one."""

    def __init__(self, wrapped_probability_denoiser, guidance_model, guidance_strength: float = 1.0):
        self.wrapped_probability_denoiser = wrapped_probability_denoiser
        self.guidance_model = guidance_model
        self.guidance_strength = guidance_strength

    @torch.no_grad()
    def __call__(self, x, t, **extras):
        return guided_posterior(
            x, t, self.wrapped_probability_denoiser, self.guidance_model,
            self.guidance_strength,
        )
