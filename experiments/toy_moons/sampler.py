"""Predictor-free guidance sampler for masked discrete flow matching.

One masked-DFM Euler loop; the conditional/unconditional endpoint posteriors
(from the dropout conditional net) are combined at three different points,
selected by `method`:

  - "posterior_cfg": interpolate endpoint-posterior logits (= flow.py CFG),
                     softmax -> guided posterior, then standard unmask.
  - "dcfg":          geometric mix of the one-step transition P = delta + h*u
                     (includes the stay-masked atom; Schiff D-CFG, h-dependent).
  - "pfg":           geometric mix of the off-diagonal rate u ~ lambda*p (unnormalized).

gamma = 1 recovers the conditional (q); gamma > 1 extrapolates; gamma = 0 -> uncond.
"""
import torch
import torch.nn.functional as F

from utils import KOConvexScheduler
from flow_matching.path import MixtureDiscreteProbPath

GRID = 33
METHODS = ["posterior_cfg", "dcfg", "pfg"]


def geometric_mix(dist_cond, dist_uncond, gamma):
    """Per-token geometric interpolation exp(gamma*log q + (1-gamma)*log p)."""
    return torch.exp(gamma * torch.log(dist_cond + 1e-10)
                     + (1.0 - gamma) * torch.log(dist_uncond + 1e-10))


def _to_valid(next_dist, vocab):
    """Sanitize to a valid categorical: drop inf/nan/neg, uniform for empty rows."""
    next_dist = torch.nan_to_num(next_dist, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    row = next_dist.sum(-1, keepdim=True)
    return torch.where(row > 0, next_dist / row, torch.full_like(next_dist, 1.0 / vocab))


@torch.no_grad()
def sample_pf(cond_model, method, gamma, target_c1, n_samples, nfe,
              device="cpu", vocab=GRID + 1, mask_token=GRID, n_coords=2):
    """Sample under predictor-free guidance. cond_model(x, t, c1, cond_mask)."""
    assert method in METHODS
    path = MixtureDiscreteProbPath(scheduler=KOConvexScheduler())

    x = torch.full((n_samples, n_coords), mask_token, dtype=torch.long, device=device)
    c1 = torch.full((n_samples,), float(target_c1), device=device)
    cond_on = torch.ones(n_samples, device=device)      # cond_mask=1 -> conditional branch
    cond_off = torch.zeros(n_samples, device=device)    # cond_mask=0 -> unconditional (null) branch
    time_grid = torch.linspace(0, 1 - 1e-3, nfe + 1, device=device)

    for step in range(nfe):
        t = time_grid[step]
        h = (time_grid[step + 1] - time_grid[step]).item()
        t_batch = t.expand(n_samples)

        logit_cond = cond_model(x, t_batch, c1=c1, cond_mask=cond_on)       # (n,coords,vocab)
        logit_uncond = cond_model(x, t_batch, c1=c1, cond_mask=cond_off)
        p_cond = F.softmax(logit_cond, dim=-1)
        p_uncond = F.softmax(logit_uncond, dim=-1)

        sched = path.scheduler(t.unsqueeze(0))
        lambda_t = (sched.d_alpha_t / (1 - sched.alpha_t + 1e-8)).item()     # unmask-rate coefficient

        # guided endpoint posterior via stable logit interpolation (shared by cfg + final step)
        guided_post = F.softmax(gamma * logit_cond + (1.0 - gamma) * logit_uncond, dim=-1)

        if method == "posterior_cfg":
            next_dist = (lambda_t * h) * guided_post
            next_dist[..., mask_token] += (1.0 - lambda_t * h)              # + stay-masked atom
        elif method == "pfg":
            mixed_rate = geometric_mix(p_cond, p_uncond, gamma)            # ~p^g p^(1-g), UNnormalized
            mixed_rate[..., mask_token] = 0.0                              # no rate into mask
            next_dist = (h * lambda_t) * mixed_rate
            next_dist[..., mask_token] += (1.0 - next_dist.sum(-1))         # stay = 1 - total exit
        else:  # dcfg: mix the full one-step transition (incl. stay-masked atom)
            def transition(p):
                trans = ((lambda_t * h) * p).clamp(min=0.0)
                trans[..., mask_token] = (1.0 - trans.sum(-1)).clamp(min=0.0)   # stay-masked mass
                return trans
            next_dist = geometric_mix(transition(p_cond), transition(p_uncond), gamma)

        if step == nfe - 1:                                                # force full unmask
            next_dist = guided_post.clone()
            next_dist[..., mask_token] = 0.0                               # drop stay atom

        next_dist = _to_valid(next_dist, vocab)
        is_masked = (x == mask_token)
        drawn = torch.multinomial(next_dist.reshape(-1, vocab), 1).reshape(n_samples, n_coords)
        x = torch.where(is_masked, drawn, x)

    return x
