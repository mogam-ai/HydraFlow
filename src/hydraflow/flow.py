"""Discrete flow matching — training method and sampling.

Wraps Meta's flow_matching library (MixtureDiscreteProbPath + GeneralizedKL).
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from hydraflow.config import TrainConfig


@dataclass
class SampleOutput:
    """Unified output from method.sample()."""
    x_t: torch.Tensor  # [B, L] noised tokens
    t: torch.Tensor     # [B] timesteps


class FlowMethod:
    """Training interface: forward noising + loss for discrete flow matching."""

    def __init__(self, cfg: TrainConfig, mask_idx: int):
        from flow_matching.path import MixtureDiscreteProbPath
        from flow_matching.path.scheduler import PolynomialConvexScheduler
        from flow_matching.loss import MixturePathGeneralizedKL

        scheduler = PolynomialConvexScheduler(n=cfg.scheduler_n)
        self.path = MixtureDiscreteProbPath(scheduler=scheduler)
        self.loss_fn = MixturePathGeneralizedKL(path=self.path)
        self.mask_idx = mask_idx
        self.epsilon = cfg.epsilon

    def sample(self, x_1: torch.Tensor, device: torch.device) -> SampleOutput:
        B, L = x_1.shape
        x_0 = torch.full((B, L), self.mask_idx, device=device)
        t = torch.rand(B, device=device) * (1 - self.epsilon)
        s = self.path.sample(t=t, x_0=x_0, x_1=x_1)
        return SampleOutput(x_t=s.x_t, t=s.t)

    def compute_loss(self, logits: torch.Tensor, x_1: torch.Tensor,
                     x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.loss_fn(logits=logits, x_1=x_1, x_t=x_t, t=t)


@torch.no_grad()
def flow_sample(
    denoiser, path, seq_len, n_samples, n_steps, mask_idx, vocab_size,
    device, bos_idx=0, eos_idx=None, left_pad=False, epsilon=1e-3,
    cond_features=None, cfg_weight=1.0,
    fixed_suffix=None, force_fixed_suffix=True, force_anchor=True,
    seed_anchor=True,
    amp_dtype=torch.float16,
):
    """Flow matching Euler sampling with optional classifier-free guidance.

    Args:
        denoiser: model with forward(x, t, cond_features=...)
        path: MixtureDiscreteProbPath
        seq_len: sequence length (excluding BOS)
        cond_features: [n_samples, n_features] or None
        cfg_weight: guidance strength (1.0 = no guidance)
        amp_dtype: autocast dtype for the denoiser forward. fp16 by default;
            pass bfloat16 for a backbone that overflows it, since the rate
            blows up near t=1 and can give NaN/inf logits.
        left_pad: if True, anchor eos_idx at the last column instead of
            bos_idx at the first. A backbone trained on right-aligned
            (left-padded) batches has only one column at a fixed absolute
            position -- the last, always EOS -- so anchoring BOS at column 0
            would put it in a regime it saw only for max-length sequences.
            Requires eos_idx.
        fixed_suffix: optional 1D LongTensor [K] of token ids (e.g. a Kozak
            motif) placed in the K columns before the eos_idx anchor
            (left_pad=True only), unmasked from t=0.
        force_fixed_suffix: if True (default), re-clamp fixed_suffix after
            every step, preserving it by construction. If False, it is only
            set at t=0 and the model may overwrite it -- the update rule is
            not restricted to masked positions -- which is what the Kozak
            experiment measures.
        force_anchor: if True (default), re-force the BOS/EOS anchor after
            every step. If False, only set at t=0 and left to the model's own
            dynamics.
    Returns:
        x: [n_samples, seq_len + 1] generated tokens (BOS-anchored if
            left_pad=False, EOS-anchored if left_pad=True)
    """
    x = torch.full((n_samples, seq_len + 1), mask_idx, device=device, dtype=torch.long)
    # seed_anchor plants the anchor in the initial canvas.
    if seed_anchor:
        if left_pad:
            assert eos_idx is not None, "left_pad=True requires eos_idx"
            x[:, -1] = eos_idx
        else:
            x[:, 0] = bos_idx
    if fixed_suffix is not None:
        assert left_pad, "fixed_suffix requires left_pad=True (EOS-anchored)"
        K = fixed_suffix.numel()
        x[:, -1 - K:-1] = fixed_suffix.to(device=device, dtype=x.dtype)
    time_grid = torch.linspace(0, 1 - epsilon, n_steps + 1, device=device)

    for i in range(n_steps):
        t = time_grid[i]
        h = time_grid[i + 1] - time_grid[i]
        t_batch = t.expand(n_samples)

        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            logits = denoiser(x, t_batch, cond_features=cond_features).float()

        # CFG
        if cond_features is not None and cfg_weight != 1.0:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                logits_uncond = denoiser(x, t_batch, cond_features=None).float()
            logits = logits_uncond + cfg_weight * (logits - logits_uncond)

        # ignore mask prob
        logits[..., mask_idx] = -1e9
        probs = F.softmax(logits, dim=-1)
        sampled = torch.multinomial(probs.view(-1, vocab_size), 1).view(n_samples, -1)

        if i == n_steps - 1:
            # Final step
            x = sampled
        else:
            # Euler step
            sched = path.scheduler(t.unsqueeze(0))
            jump_prob = (sched.d_alpha_t / (1 - sched.alpha_t + 1e-8)) * h
            differs = (x != sampled)
            do_jump = torch.rand_like(x.float()) < jump_prob.item()
            update = differs & do_jump
            x = torch.where(update, sampled, x)

        # See force_anchor in the docstring.
        if force_anchor:
            if left_pad:
                x[:, -1] = eos_idx
            else:
                x[:, 0] = bos_idx
        if fixed_suffix is not None and force_fixed_suffix:
            K = fixed_suffix.numel()
            x[:, -1 - K:-1] = fixed_suffix.to(device=device, dtype=x.dtype)

    return x
