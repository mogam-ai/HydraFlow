"""Posterior-based guidance for discrete flow matching (Wan et al. 2026, §4.2 style).

Target-conditional: guidance head receives target MRL value as input,
enabling sampling toward any specific MRL at inference time.

Implements:
- FlowWithGuidance: shared backbone + frozen posterior head + trainable target-conditional guidance head
- ClassConditionalGuidanceLoss: Bregman loss with the exact class-conditional reward r=y
- flow_sample_guided: Algorithm 2 sampling with target conditioning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from hydraflow.denoiser import sinusoidal_embedding


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """AdaLN modulation: x [B, L, D], shift/scale [B, D]."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class GuidanceBlock(nn.Module):
    """One guidance mixer block (SSM or MHA) with AdaLN-Zero time conditioning.

    The norm is affine-free; scale/shift/gate are produced from the time
    embedding by a zero-initialised adaLN projection, so the block starts as
    the identity and gradually learns time-dependent modulation.
    """

    def __init__(self, embed_dim: int, kind: str = "ssm", n_heads: int = 8):
        super().__init__()
        self.kind = kind
        self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False)
        if kind == "ssm":
            from hydraflow.hydraRNA.hydra import Hydra
            self.mixer = Hydra(d_model=embed_dim, learnable_init_states=True, bias=False, use_mem_eff_path=True)
        elif kind == "mha":
            self.mixer = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        else:
            raise ValueError(f"Unknown guidance block kind: {kind!r} (expected 'ssm' or 'mha').")

        # AdaLN-Zero: time embedding → (shift, scale, gate)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, 3 * embed_dim))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.adaLN(t_emb).chunk(3, dim=-1)
        h = _modulate(self.norm(x), shift, scale)
        if self.kind == "ssm":
            h = self.mixer(h)
            if isinstance(h, tuple):
                h = h[0]
        else:
            h, _ = self.mixer(h, h, h, need_weights=False)
        return x + gate.unsqueeze(1) * h


class GuidanceHead(nn.Module):
    """Configurable guidance head: stack of SSM/MHA blocks + projection → log h_t [B, L, V].

    Each block carries AdaLN-Zero time conditioning so the head receives
    explicit timestep information (matching the DGM author's t-conditioned
    PosteriorGuidance). The block sequence is set by ``blocks`` (e.g.
    ("ssm",), ("ssm", "ssm"), ("ssm", "ssm", "mha")).
    """

    def __init__(self, embed_dim: int, vocab_size: int, hidden_dim: int = 256,
                 blocks: tuple[str, ...] = ("ssm",), n_heads: int = 8):
        super().__init__()
        self.embed_dim = embed_dim

        # Head-owned time embedding (independent of the frozen backbone time_mlp)
        self.time_mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, embed_dim),
        )

        self.blocks = nn.ModuleList(
            [GuidanceBlock(embed_dim, kind=k, n_heads=n_heads) for k in blocks]
        )
        self.norm_f = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, vocab_size)

        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, features: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """features: [B, L, D], t: [B] → log_h: [B, L, V]"""
        t_emb = self.time_mlp(sinusoidal_embedding(t, self.embed_dim))  # [B, D]
        x = features
        for block in self.blocks:
            x = block(x, t_emb)
        x = self.norm_f(x)
        return self.proj(x)


class FlowWithGuidance(nn.Module):
    """Pretrained flow model + target-conditional guidance head."""

    def __init__(self, denoiser, guidance_hidden: int = 256,
                 head_blocks: tuple[str, ...] = ("ssm",), head_n_heads: int = 8,
                 amp_dtype=torch.float16):
        super().__init__()
        self.denoiser = denoiser
        self.amp_dtype = amp_dtype
        vocab_size = denoiser.encoder.lm_head.weight.shape[0]
        embed_dim = denoiser.embed_dim

        self.guidance_head = GuidanceHead(
            embed_dim, vocab_size, guidance_hidden,
            blocks=tuple(head_blocks), n_heads=head_n_heads,
        )

        # Freeze denoiser and set to eval mode permanently
        for p in self.denoiser.parameters():
            p.requires_grad = False
        self.denoiser.eval()

    def train(self, mode=True):
        """Override: denoiser only trains if its params require grad."""
        self.guidance_head.train(mode)
        if any(p.requires_grad for p in self.denoiser.parameters()):
            self.denoiser.train(mode)
        return self

    def forward(self, x: torch.Tensor, t: torch.Tensor):
        """
        Args:
            x: [B, L] token ids
            t: [B] timestep
        Returns:
            posterior_logits: [B, L, V] (frozen pretrained output)
            log_h: [B, L, V] (guidance head output)
        """
        backbone_frozen = not any(p.requires_grad for p in self.denoiser.parameters())

        cond = self.denoiser.time_mlp(
            sinusoidal_embedding(t, self.denoiser.embed_dim)
        )
        with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
            if backbone_frozen:
                with torch.no_grad():
                    features, _ = self.denoiser.encoder.extract_features(x, cond_emb=cond)
                features = features.float()
            else:
                features, _ = self.denoiser.encoder.extract_features(x, cond_emb=cond)
                features = features.float()

        if backbone_frozen:
            with torch.no_grad():
                posterior_logits = self.denoiser.encoder.lm_head(features)
        else:
            posterior_logits = self.denoiser.encoder.lm_head(features)

        log_h = self.guidance_head(features.detach() if backbone_frozen else features, t)
        return posterior_logits, log_h


class RateGuidanceHead(nn.Module):
    """Scalar rate-guidance head: stack of SSM/MHA blocks + pad-aware pooling
    + projection to a single log h_t per sample.

    Returns ONE scalar E[r|x_t] for the whole state; the per-position,
    per-token correction is ``GuidanceHead`` / DGM-post's job. The solver
    evaluates this once at the current state and once per candidate-
    substituted state to form a rate ratio.

    Pooling must exclude pad positions, since batches are variable-length and
    how much padding one holds is unrelated to the reward. The caller must
    compute the pad mask from the ORIGINAL (pre-noising) token ids: at
    intermediate times a padded position can hold either the mask or the pad
    token depending on how the path interpolated it, so ``x_t`` alone cannot
    tell padding from a masked real position.
    """

    def __init__(self, embed_dim: int, hidden_dim: int = 256,
                 blocks: tuple[str, ...] = ("ssm",), n_heads: int = 8):
        super().__init__()
        self.embed_dim = embed_dim

        self.time_mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, embed_dim),
        )

        self.blocks = nn.ModuleList(
            [GuidanceBlock(embed_dim, kind=k, n_heads=n_heads) for k in blocks]
        )
        self.norm_f = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, 1)

        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, features: torch.Tensor, t: torch.Tensor,
                pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        """features: [B, L, D], t: [B], pad_mask: [B, L] bool (True = real, non-pad) -> log_h: [B]"""
        t_emb = self.time_mlp(sinusoidal_embedding(t, self.embed_dim))
        x = features
        for block in self.blocks:
            x = block(x, t_emb)
        x = self.norm_f(x)  # [B, L, D]

        if pad_mask is None:
            pooled = x.mean(dim=1)
        else:
            weight = pad_mask.unsqueeze(-1).to(x.dtype)  # [B, L, 1]
            pooled = (x * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0)

        return self.proj(pooled).squeeze(-1)  # [B]


class FlowWithRateGuidance(nn.Module):
    """Pretrained flow model + scalar rate-guidance head (serves PG and DGM-rate).

    Same trained net for both: sampling-time ``guidance_scale`` differs
    (PG extrapolates with gamma != 1, DGM-rate uses gamma=1, the exact
    class-conditional correction -- see ``flow_sample_rate_guided``).
    """

    def __init__(self, denoiser, guidance_hidden: int = 256,
                 head_blocks: tuple[str, ...] = ("ssm",), head_n_heads: int = 8,
                 amp_dtype=torch.float16):
        super().__init__()
        self.denoiser = denoiser
        self.amp_dtype = amp_dtype
        embed_dim = denoiser.embed_dim

        self.rate_head = RateGuidanceHead(
            embed_dim, guidance_hidden, blocks=tuple(head_blocks), n_heads=head_n_heads,
        )

        for p in self.denoiser.parameters():
            p.requires_grad = False
        self.denoiser.eval()

    def train(self, mode=True):
        self.rate_head.train(mode)
        if any(p.requires_grad for p in self.denoiser.parameters()):
            self.denoiser.train(mode)
        return self

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x: [B, L] token ids
            t: [B] timestep
            pad_mask: [B, L] bool, True = real (non-pad) position
        Returns:
            log_h: [B]
        """
        backbone_frozen = not any(p.requires_grad for p in self.denoiser.parameters())

        cond = self.denoiser.time_mlp(
            sinusoidal_embedding(t, self.denoiser.embed_dim)
        )
        with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
            if backbone_frozen:
                with torch.no_grad():
                    features, _ = self.denoiser.encoder.extract_features(x, cond_emb=cond)
                features = features.float()
            else:
                features, _ = self.denoiser.encoder.extract_features(x, cond_emb=cond)
                features = features.float()

        return self.rate_head(features.detach() if backbone_frozen else features, t, pad_mask=pad_mask)


class ClassConditionalGuidanceLoss(nn.Module):
    """Bregman loss with the exact class-conditional reward r(x1) = y (raw binary label).

    y = 1{score >= threshold}. r is used directly, with no log/exp transform
    of the reward itself. For the generalized-KL Bregman loss L(h) = E[exp(h) - (r/r_bar)*h],
    the optimum exp(h*(x_t)) = E[r(x1)|x_t] / r_bar holds for *any* choice of
    r. Choosing r=y (rather than approximating a fixed-target reward-tilt)
    makes this the exact Bayes-consistent class-conditional correction

        exp(h*(x_t)) = E[y|x_t] / P(y=1) = E[ p(y=1|x1) / p(y=1) | x_t ]

    matching Wan et al. eq (4.2) exactly, since y is itself the class label
    whose conditional expectation IS p(y=1|x1). r_bar = P(y=1) is set once over
    the training set (set_mean_reward_from_labels), not a per-batch quantity.

    L = E[ sum_d ( h_true - r * log_h_true ) ]
    """

    def __init__(self, threshold: float):
        super().__init__()
        self.threshold = threshold
        self.register_buffer("mean_reward", torch.tensor(0.5))  # P(y=1), set from data

    def _label(self, y: torch.Tensor) -> torch.Tensor:
        return (y[:, 0] >= self.threshold).float()

    @torch.no_grad()
    def set_mean_reward_from_labels(self, scores: torch.Tensor) -> None:
        """Set P(y=1) over the training set for a deterministic per-sample reward."""
        scores = torch.as_tensor(scores, dtype=torch.float32, device=self.mean_reward.device).flatten()
        label = (scores >= self.threshold).float()
        self.mean_reward.copy_(label.mean().clamp_min(1e-6))

    def forward(self, log_h: torch.Tensor, x1: torch.Tensor, y: torch.Tensor,
                extras: torch.Tensor | None = None, cfg=None) -> torch.Tensor:
        r = self._label(y) / self.mean_reward

        log_h_true = log_h.gather(dim=-1, index=x1.unsqueeze(-1)).squeeze(-1)  # [B, L]
        log_h_true = log_h_true.clamp(-10.0, 10.0)
        h_true = log_h_true.exp()

        loss = h_true - r.unsqueeze(-1) * log_h_true
        return loss.sum(dim=-1).mean()

    def forward_scalar(self, log_h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Scalar variant for FlowWithRateGuidance (PG/DGM-rate training).

        log_h here is [B] (one scalar per sample, from RateGuidanceHead's
        pad-aware pooling), not [B, L, V] -- so there is no per-position
        gather/sum, matching experiments/toy_moons/train_rate.py exactly. Reuses the same
        threshold/mean_reward as the per-position ``forward`` above, so one
        loss instance's reward normalization is shared between DGM-post
        (posterior-level, per-position) and PG/DGM-rate (rate-level, scalar)
        training.
        """
        r = self._label(y) / self.mean_reward
        log_h = log_h.clamp(-10.0, 10.0)
        return (log_h.exp() - r * log_h).mean()


@torch.no_grad()
def flow_sample_guided(
    model: FlowWithGuidance,
    path,
    seq_len: int,
    n_samples: int,
    n_steps: int,
    mask_idx: int,
    vocab_size: int,
    device: torch.device,
    bos_idx: int = 0,
    eos_idx: int | None = None,
    left_pad: bool = False,
    epsilon: float = 1e-3,
    guidance_scale: float = 1.0,
    force_anchor: bool = True,
    fixed_suffix=None,
    force_fixed_suffix: bool = True,
):
    """Algorithm 2: Posterior-guided CTMC sampling (DGM-faithful).

    Mirrors the DGM author solver (MixtureDiscreteEulerSolver_RateGuidance):
    each step forms the guided posterior over the clean sample x_1, draws one
    x_1, and jumps x_t toward it along the mixture-path velocity. The final
    step is a full denoise (x_t = x_1).

    Args:
        guidance_scale: omega multiplier on log_h (1.0 = as trained, 0.0 = unguided)
        left_pad: see flow_sample -- anchors eos_idx at the last column
            instead of bos_idx at the first, for a backbone trained on
            right-aligned (left-padded) batches. Requires eos_idx.
        force_anchor: if True (default), re-force the BOS/EOS anchor every
            step. If False, only set at t=0 and left to the model's own
            dynamics.
        fixed_suffix: optional 1D LongTensor [K] of token ids (e.g. a Kozak
            motif) placed immediately before the eos_idx anchor (left_pad=True
            only), seeded at t=0. See flow_sample for the same parameter.
        force_fixed_suffix: if True (default), re-clamp fixed_suffix after
            every step (guaranteed preservation). If False, only seeded at
            t=0 -- tests whether guided denoising naturally preserves it.
    """
    x = torch.full((n_samples, seq_len + 1), mask_idx, device=device, dtype=torch.long)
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

        posterior_logits, log_h = model(x, t_batch)
        posterior_logits = posterior_logits.float()
        log_h = log_h.float()

        # ignore mask prob
        posterior_logits[..., mask_idx] = -1e9

        # q_1|t  ∝  p_1|t * exp(scale * log_h)
        log_p = F.log_softmax(posterior_logits, dim=-1)
        log_q = log_p + guidance_scale * log_h
        log_q = log_q - log_q.logsumexp(dim=-1, keepdim=True)
        probs_q = log_q.exp()

        x_1 = torch.multinomial(probs_q.view(-1, vocab_size), 1).view(n_samples, -1)

        if i == n_steps - 1:
            # Final step
            x = x_1
        else:
            # Euler step
            sched = path.scheduler(t.unsqueeze(0))
            rate = sched.d_alpha_t / (1 - sched.alpha_t + 1e-8)
            jump_prob = (1.0 - torch.exp(-rate * h)).clamp(max=1.0)

            differs = (x != x_1)
            do_jump = torch.rand_like(x.float()) < jump_prob.item()
            update = differs & do_jump
            x = torch.where(update, x_1, x)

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


@torch.no_grad()
def flow_sample_rate_guided(
    base_denoiser,
    rate_model: FlowWithRateGuidance,
    path,
    seq_len: int,
    n_samples: int,
    n_steps: int,
    mask_idx: int,
    vocab_size: int,
    device: torch.device,
    pad_idx: int,
    bos_idx: int = 0,
    eos_idx: int | None = None,
    left_pad: bool = False,
    epsilon: float = 1e-3,
    guidance_scale: float = 1.0,
    max_positions_per_step: int | None = None,
    rate_chunk_size: int | None = None,
    force_anchor: bool = True,
    amp_dtype=torch.float16,
):
    """Per-coordinate rate-guided CTMC sampling (PG / DGM-rate).

    Each step draws one x_1 from ``base_denoiser``'s endpoint posterior
    p_1|t, then reweights the off-diagonal rate at position i by

        [ G(x_t[i <- x_1^i]) / G(x_t) ] ** guidance_scale

    where G = exp(rate_model's scalar log_h). Scoring a genuinely new state
    per position costs ~L backbone passes per step, against 2 for DGM-post or
    the CFG family.

    One trained ``rate_model`` serves both **PG** (``guidance_scale=gamma``,
    extrapolated) and **DGM-rate** (``guidance_scale=1``, exact).

    Args:
        base_denoiser: frozen pretrained denoiser, forward(x, t, cond_features=None) -> logits.
        rate_model: trained FlowWithRateGuidance, forward(x, t, pad_mask=None) -> log_h [B].
        pad_idx: pad token id, for the real/pad pooling mask RateGuidanceHead
            was trained with (``pad_mask = (x1 != pad_idx)``). There is no
            clean sequence at generation time, so the step's own ``x_1``
            stands in, the same mask serving the current-state and
            candidate-state evaluations.
        left_pad: see flow_sample. Requires eos_idx.
        guidance_scale: omega multiplier on the rate ratio's exponent (1.0 = as trained, 0.0 = unguided).
        rate_chunk_size: cap on rows per ``rate_model`` forward call. Splits
            the candidate batch into sequential chunks: exact, memory only.
        max_positions_per_step: re-score only this many random positions per
            step; the rest keep the unguided base rate. This CHANGES the
            result -- reach for rate_chunk_size first.
        force_anchor: if True (default), re-force the BOS/EOS anchor every
            step. If False, only set at t=0.
    """
    x = torch.full((n_samples, seq_len + 1), mask_idx, device=device, dtype=torch.long)
    if left_pad:
        assert eos_idx is not None, "left_pad=True requires eos_idx"
        x[:, -1] = eos_idx
    else:
        x[:, 0] = bos_idx
    time_grid = torch.linspace(0, 1 - epsilon, n_steps + 1, device=device)
    L = seq_len + 1

    for i in range(n_steps):
        t = time_grid[i]
        h = (time_grid[i + 1] - time_grid[i]).item()
        t_batch = t.expand(n_samples)

        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            posterior_logits = base_denoiser(x, t_batch, cond_features=None).float()
        # ignore mask prob
        posterior_logits[..., mask_idx] = -1e9
        p_1t = F.softmax(posterior_logits, dim=-1)
        x_1 = torch.multinomial(p_1t.view(-1, vocab_size), 1).view(n_samples, L)

        if i == n_steps - 1:
            # Final step
            x = x_1
        else:
            sched = path.scheduler(t.unsqueeze(0))
            base_rate_scale = (sched.d_alpha_t / (1 - sched.alpha_t + 1e-8)).item()

            if guidance_scale == 0.0:
                guidance_factor = torch.ones(n_samples, L, device=device)
            else:
                if max_positions_per_step is not None and max_positions_per_step < L:
                    eval_positions = torch.randperm(L, device=device)[:max_positions_per_step]
                else:
                    eval_positions = torch.arange(L, device=device)
                P = eval_positions.numel()

                pad_mask = (x_1 != pad_idx)  # [B, L], reused below (see docstring)
                log_h_current = rate_model(x, t_batch, pad_mask=pad_mask)  # [B]
                G_current = log_h_current.exp().clamp_min(1e-12)  # [B]

                # Candidate states x_t[i <- x_1^i] for each i in eval_positions,
                # batched into one [B*P, L] forward pass.
                x_expand = x.unsqueeze(1).expand(n_samples, P, L).clone()
                x1_expand = x_1.unsqueeze(1).expand(n_samples, P, L)
                pos_idx = eval_positions.view(1, P, 1).expand(n_samples, P, L)
                arange_L = torch.arange(L, device=device).view(1, 1, L).expand(n_samples, P, L)
                x_candidates = torch.where(arange_L == pos_idx, x1_expand, x_expand)
                x_candidates_flat = x_candidates.reshape(n_samples * P, L)
                t_candidates_flat = t_batch.repeat_interleave(P)
                pad_mask_flat = pad_mask.unsqueeze(1).expand(n_samples, P, L).reshape(n_samples * P, L)

                if rate_chunk_size is None or x_candidates_flat.shape[0] <= rate_chunk_size:
                    log_h_candidates = rate_model(x_candidates_flat, t_candidates_flat, pad_mask=pad_mask_flat)  # [B*P]
                else:
                    chunks = []
                    for s in range(0, x_candidates_flat.shape[0], rate_chunk_size):
                        e = s + rate_chunk_size
                        chunks.append(rate_model(x_candidates_flat[s:e], t_candidates_flat[s:e], pad_mask=pad_mask_flat[s:e]).cpu())
                    log_h_candidates = torch.cat(chunks, dim=0).to(device)
                    del chunks
                    torch.cuda.empty_cache()
                G_candidates = log_h_candidates.exp().view(n_samples, P)  # [B, P]

                factor_eval = (G_candidates / G_current.unsqueeze(1)) ** guidance_scale  # [B, P]
                guidance_factor = torch.ones(n_samples, L, device=device)
                guidance_factor.scatter_(1, eval_positions.unsqueeze(0).expand(n_samples, P), factor_eval)

            # All off-diagonal rate sits on x_1, so the guided intensity at
            # each position is the base scalar rate times its factor.
            rate = base_rate_scale * guidance_factor  # [B, L]
            jump_prob = (1.0 - torch.exp(-h * rate)).clamp(max=1.0)

            differs = (x != x_1)
            do_jump = torch.rand(n_samples, L, device=device) < jump_prob
            update = differs & do_jump
            x = torch.where(update, x_1, x)

        if force_anchor:
            if left_pad:
                x[:, -1] = eos_idx
            else:
                x[:, 0] = bos_idx

        if rate_chunk_size is not None:
            torch.cuda.empty_cache()

    return x
