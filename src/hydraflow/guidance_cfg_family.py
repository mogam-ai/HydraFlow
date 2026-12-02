"""PFG and D-CFG samplers for classifier-free-guided discrete flow matching.

Both reuse the per-step conditional/unconditional logits that flow_sample's
CFG branch already computes; only the combination formula differs.
flow_sample's cfg_weight branch (logits_uncond + w*(logits - logits_uncond),
log-space linear interpolation of the two posteriors) already IS H-CFG. These
two mix at a different point in the step:

  PFG:   geometric-mix the off-diagonal RATE       u_q^gamma * u_p^(1-gamma)
  D-CFG: geometric-mix the finite-step TRANSITION  P_q^gamma * P_p^(1-gamma)
         (P_b = delta + h*u_b, so D-CFG is h-dependent and differs from PFG
         away from the h -> 0 limit)

gamma=1 recovers the plain conditional model, gamma=0 the unconditional one,
gamma>1 extrapolates past conditional. Neither needs new training: both run on
an existing CFG-conditional checkpoint, reusing the two forward passes per
step that plain CFG sampling already pays for.
"""

import torch
import torch.nn.functional as F


def _geometric_mix(dist_cond: torch.Tensor, dist_uncond: torch.Tensor, gamma: float) -> torch.Tensor:
    """Per-token geometric interpolation exp(gamma*log q + (1-gamma)*log p)."""
    return torch.exp(gamma * torch.log(dist_cond + 1e-10)
                     + (1.0 - gamma) * torch.log(dist_uncond + 1e-10))


def _to_valid(next_dist: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Sanitize to a valid categorical: drop inf/nan/neg, uniform for empty rows."""
    next_dist = torch.nan_to_num(next_dist, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    row = next_dist.sum(-1, keepdim=True)
    return torch.where(row > 0, next_dist / row, torch.full_like(next_dist, 1.0 / vocab_size))


@torch.no_grad()
def _sample_cfg_family(
    method: str, denoiser, path, seq_len: int, n_samples: int, n_steps: int,
    mask_idx: int, vocab_size: int, device, cond_features: torch.Tensor,
    gamma: float = 1.0, bos_idx: int = 0, epsilon: float = 1e-3,
    eos_idx: int | None = None, left_pad: bool = False, force_anchor: bool = True,
    amp_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """
    left_pad: see flow.py's flow_sample -- anchors eos_idx at the last column
        instead of bos_idx at the first, for a backbone trained on
        right-aligned (left-padded) batches. Requires eos_idx.
    force_anchor: if True (default), re-force the BOS/EOS anchor every step.
        If False, only set at t=0.

    The "stay" mass in next_dist sits at each row's own CURRENT token (scatter
    on x, not a fixed mask_idx column), so sampling from next_dist and
    committing lets any position change, not just still-masked ones.
    """
    assert method in ("pfg", "dcfg")
    x = torch.full((n_samples, seq_len + 1), mask_idx, device=device, dtype=torch.long)
    if left_pad:
        assert eos_idx is not None, "left_pad=True requires eos_idx"
        x[:, -1] = eos_idx
    else:
        x[:, 0] = bos_idx
    time_grid = torch.linspace(0, 1 - epsilon, n_steps + 1, device=device)

    for i in range(n_steps):
        t = time_grid[i]
        h = (time_grid[i + 1] - time_grid[i]).item()
        t_batch = t.expand(n_samples)

        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            logit_cond = denoiser(x, t_batch, cond_features=cond_features).float()
            logit_uncond = denoiser(x, t_batch, cond_features=None).float()

        sched = path.scheduler(t.unsqueeze(0))
        lambda_t = (sched.d_alpha_t / (1 - sched.alpha_t + 1e-8)).item()
        self_idx = x.unsqueeze(-1)  # [B, L, 1], each row's own current token

        if i == n_steps - 1:
            # Final step: commit everywhere, so no self-transition handling.
            guided_post = F.softmax(gamma * logit_cond + (1.0 - gamma) * logit_uncond, dim=-1)
            next_dist = guided_post.clone()
            next_dist[..., mask_idx] = 0.0
        else:
            p_cond = F.softmax(logit_cond, dim=-1)
            p_uncond = F.softmax(logit_uncond, dim=-1)
            if method == "pfg":
                mixed_rate = _geometric_mix(p_cond, p_uncond, gamma)
                mixed_rate.scatter_(-1, self_idx, torch.zeros_like(self_idx, dtype=mixed_rate.dtype))
                next_dist = (h * lambda_t) * mixed_rate
                remainder = (1.0 - next_dist.sum(-1, keepdim=True))
                next_dist.scatter_(-1, self_idx, next_dist.gather(-1, self_idx) + remainder)
            else:  # dcfg
                def transition(p):
                    trans = ((lambda_t * h) * p).clamp(min=0.0)
                    remainder = (1.0 - trans.sum(-1, keepdim=True)).clamp(min=0.0)
                    trans.scatter_(-1, self_idx, remainder)
                    return trans
                next_dist = _geometric_mix(transition(p_cond), transition(p_uncond), gamma)

        next_dist = _to_valid(next_dist, vocab_size)
        x = torch.multinomial(next_dist.reshape(-1, vocab_size), 1).reshape(n_samples, -1)
        if force_anchor:
            if left_pad:
                x[:, -1] = eos_idx
            else:
                x[:, 0] = bos_idx

    return x


@torch.no_grad()
def flow_sample_pfg(denoiser, path, seq_len, n_samples, n_steps, mask_idx, vocab_size,
                    device, cond_features, gamma=1.0, bos_idx=0, epsilon=1e-3,
                    eos_idx=None, left_pad=False, force_anchor=True,
                    amp_dtype: torch.dtype = torch.float16):
    """PFG sampling: geometric-mix the off-diagonal rate. gamma=1 -> plain conditional."""
    return _sample_cfg_family("pfg", denoiser, path, seq_len, n_samples, n_steps,
                              mask_idx, vocab_size, device, cond_features, gamma, bos_idx, epsilon,
                              eos_idx, left_pad, force_anchor, amp_dtype=amp_dtype)


@torch.no_grad()
def flow_sample_dcfg(denoiser, path, seq_len, n_samples, n_steps, mask_idx, vocab_size,
                     device, cond_features, gamma=1.0, bos_idx=0, epsilon=1e-3,
                     eos_idx=None, left_pad=False, force_anchor=True,
                     amp_dtype: torch.dtype = torch.float16):
    """D-CFG sampling: geometric-mix the finite-step transition (h-dependent).

    gamma=1 -> plain conditional.
    """
    return _sample_cfg_family("dcfg", denoiser, path, seq_len, n_samples, n_steps,
                              mask_idx, vocab_size, device, cond_features, gamma, bos_idx, epsilon,
                              eos_idx, left_pad, force_anchor, amp_dtype=amp_dtype)
