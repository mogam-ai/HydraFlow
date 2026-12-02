"""Compare learned CFG and DGM-post guidance with an enumerated oracle.

The 2D state space is enumerated over revealed-coordinate masking patterns.
The 33x33 p1/q1 grids are empirical histograms from 200,000 samples, so
"exact" refers to the conditional enumeration, not to noise-free data.

For this absorbing-mask process, a revealed value equals its clean value;
the oracle posterior therefore depends on the mask pattern, not on time.
Time is still passed to each model to expose any learned time dependence.
At gamma=1, both methods share the same population target. This analysis
compares their learned posterior and guidance vectors directly, without
including downstream sampler or trajectory error.

Rows with no oracle mass are skipped. Guidance vectors are centered on the
row's shared positive support, and entries outside that support are excluded.
Summary metrics average uniformly over enumerated states; scalar metrics are
also reported with p1(revealed-state) weights.

Usage: python oracle_posterior_analysis.py --level clean --gamma 1
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from model_toy import ToyMLP, RateGuidance, PosteriorGuidance          # noqa: E402
from train_cond import CondToyMLP                                       # noqa: E402
from dataset.moons import inf_train_gen, MOON_LEVELS               # noqa: E402
from draw_toy import GRID_SIZE, MASK_TOKEN, VOCAB_SIZE, load_model     # noqa: E402

EPS = 1e-12


def kl(p, q):
    """KL(p || q), both 1D probability vectors (numpy), safe for zeros in p."""
    mask = p > 0
    return float(np.sum(p[mask] * (np.log(p[mask] + EPS) - np.log(q[mask] + EPS))))


def center(logv):
    return logv - logv.mean()


def center_supp(logv, supp):
    """Center only within the boolean support mask `supp`; entries outside
    `supp` are set to exactly 0 (excluded, not EPS-filled) rather than left
    to whatever an additive EPS happens to produce there."""
    out = np.zeros_like(logv)
    out[supp] = logv[supp] - logv[supp].mean()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="moons")
    ap.add_argument("--level", default="clean", choices=list(MOON_LEVELS))
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--ts", type=float, nargs="+", default=[0.2, 0.5, 0.8])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    device = args.device
    model_root = _HERE / "models" / "toy_mask" / args.env
    level_root = model_root / args.level

    # Build empirical base and target distributions on the discrete grid.
    clean_data, clean_c1, _, _ = inf_train_gen(args.env, batch_size=200_000, level="clean", seed=args.seed)
    clean_c1 = clean_c1.reshape(-1)
    alpha = MOON_LEVELS[args.level]
    true_weight = np.where(clean_c1 == 0.0, 2.0 * alpha, 2.0 * (1.0 - alpha))

    p1_grid = np.zeros((GRID_SIZE, GRID_SIZE))
    q1_grid = np.zeros((GRID_SIZE, GRID_SIZE))
    xi, yi = clean_data[:, 0], clean_data[:, 1]
    np.add.at(p1_grid, (xi, yi), 1.0)
    np.add.at(q1_grid, (xi, yi), true_weight)
    p1_grid /= p1_grid.sum()
    q1_grid /= q1_grid.sum()

    def exact_marginal(grid, revealed_coord, revealed_val):
        """p*(x1^{other} | x1^{revealed_coord}=revealed_val), the other coord's
        marginal. Returns None if this revealed state has ~zero mass under
        `grid` (e.g. a revealed value that never co-occurs with the target
        class at all) -- a degenerate test point with no meaningful target,
        not something to silently paper over with an EPS-normalized vector."""
        row = grid[revealed_val, :] if revealed_coord == 0 else grid[:, revealed_val]
        mass = row.sum()
        if mass <= EPS:
            return None
        return row / mass

    # Temper the joint distribution before taking conditional marginals.
    with np.errstate(divide="ignore"):
        q_gamma_grid = (p1_grid ** (1.0 - args.gamma)) * (q1_grid ** args.gamma)
    q_gamma_grid = np.nan_to_num(q_gamma_grid)
    q_gamma_grid /= q_gamma_grid.sum() + EPS

    # Load the trained base, conditional, and posterior models.
    base_model = load_model(ToyMLP, model_root / "base.pth").to(device).eval()
    conditional_model = load_model(CondToyMLP, level_root / "cond.pth", c_embed=128).to(device).eval()
    posterior_model = load_model(PosteriorGuidance, level_root / "posterior.pth").to(device).eval()
    target_class = 1.0

    results = {"CFG": {"kl": [], "l2": [], "cos": [], "leak": []},
               "DGM-post": {"kl": [], "l2": [], "cos": [], "leak": []},
               "DGM-post (true base)": {"kl": []},
               "DGM-post (true guidance)": {"kl": []}}
    G_cfg, G_dgm, G_star = [], [], []
    weights = []  # p1 mass for weighted scalar summaries
    naive_vs_proper_gap = []
    leak_true_base, leak_true_guidance = [], []
    n_skipped_empty = 0
    n_skipped_supp = 0
    n_masked_entries = 0
    n_total_entries = 0

    with torch.no_grad():
        for revealed_coord in (0, 1):
            masked_coord = 1 - revealed_coord
            for revealed_val in range(GRID_SIZE):
                p_star = exact_marginal(p1_grid, revealed_coord, revealed_val)
                q_star = exact_marginal(q1_grid, revealed_coord, revealed_val)
                q_star_gamma = exact_marginal(q_gamma_grid, revealed_coord, revealed_val)
                if p_star is None or q_star is None or q_star_gamma is None:
                    n_skipped_empty += 1
                    continue

                # Compare guidance only where both oracle distributions have mass.
                supp = (p_star > 0) & (q_star_gamma > 0)
                if supp.sum() < 2:
                    n_skipped_supp += 1
                    continue
                n_masked_entries += int((~supp).sum())
                n_total_entries += GRID_SIZE
                p_weight = float(p1_grid[revealed_val, :].sum() if revealed_coord == 0
                                  else p1_grid[:, revealed_val].sum())

                g_star = center_supp(np.log(q_star + EPS) - np.log(p_star + EPS), supp)
                g_star_gamma = center_supp(np.log(q_star_gamma + EPS) - np.log(p_star + EPS), supp)
                # Measure the error from scaling the gamma=1 marginal correction.
                g_star_naive_gamma = center_supp(args.gamma * g_star, supp)
                naive_vs_proper_gap.append(float(np.linalg.norm(g_star_naive_gamma - g_star_gamma)))

                for t_val in args.ts:
                    x = torch.full((1, 2), MASK_TOKEN, dtype=torch.long, device=device)
                    x[0, revealed_coord] = revealed_val
                    t = torch.tensor([t_val], device=device)

                    p_theta_u = F.softmax(base_model(x, t)[0, masked_coord, :GRID_SIZE], dim=-1).numpy()
                    q_theta_c = F.softmax(conditional_model(
                        x, t, torch.tensor([target_class], device=device),
                        cond_mask=torch.tensor([1.0], device=device),
                    )[0, masked_coord, :GRID_SIZE], dim=-1).numpy()
                    p_theta_c_uncond = F.softmax(conditional_model(
                        x, t, torch.tensor([target_class], device=device),
                        cond_mask=torch.tensor([0.0], device=device),
                    )[0, masked_coord, :GRID_SIZE], dim=-1).numpy()
                    log_h = posterior_model(x, t)[0, masked_coord, :GRID_SIZE].numpy()

                    # Use identical support for oracle and learned guidance vectors.
                    g_cfg = center_supp(np.log(q_theta_c + EPS) - np.log(p_theta_c_uncond + EPS), supp)
                    g_dgm = center_supp(log_h.copy(), supp)

                    # Reconstruct each method's guided distribution.
                    q_cfg_final = p_theta_c_uncond * np.exp(args.gamma * g_cfg)
                    q_cfg_final /= q_cfg_final.sum() + EPS
                    q_dgm_final = p_theta_u * np.exp(args.gamma * log_h)
                    q_dgm_final /= q_dgm_final.sum() + EPS
                    q_dgm_true_base = p_star * np.exp(args.gamma * log_h)
                    q_dgm_true_base /= q_dgm_true_base.sum() + EPS
                    # This oracle correction already includes gamma. Zero unsupported
                    # entries to prevent the learned base's full support from leaking.
                    logw = np.log(p_theta_u + EPS) + g_star_gamma
                    logw -= logw.max()
                    q_dgm_true_guidance = np.exp(logw)
                    q_dgm_true_guidance[~supp] = 0.0
                    q_dgm_true_guidance /= q_dgm_true_guidance.sum() + EPS

                    results["CFG"]["kl"].append(kl(q_star_gamma, q_cfg_final))
                    results["DGM-post"]["kl"].append(kl(q_star_gamma, q_dgm_final))
                    results["DGM-post (true base)"]["kl"].append(kl(q_star_gamma, q_dgm_true_base))
                    results["DGM-post (true guidance)"]["kl"].append(kl(q_star_gamma, q_dgm_true_guidance))

                    # Track probability assigned outside the oracle support.
                    results["CFG"]["leak"].append(float(q_cfg_final[~supp].sum()))
                    results["DGM-post"]["leak"].append(float(q_dgm_final[~supp].sum()))
                    leak_true_base.append(float(q_dgm_true_base[~supp].sum()))
                    leak_true_guidance.append(float(q_dgm_true_guidance[~supp].sum()))

                    for name, g in [("CFG", args.gamma * g_cfg), ("DGM-post", args.gamma * g_dgm)]:
                        results[name]["l2"].append(float(np.linalg.norm(g - g_star_gamma)))
                        denom = (np.linalg.norm(g) * np.linalg.norm(g_star_gamma) + EPS)
                        results[name]["cos"].append(float(np.dot(g, g_star_gamma) / denom))

                    G_cfg.append(args.gamma*g_cfg); G_dgm.append(args.gamma*g_dgm); G_star.append(g_star_gamma)
                    weights.append(p_weight)

    G_cfg, G_dgm, G_star = np.stack(G_cfg), np.stack(G_dgm), np.stack(G_star)
    weights = np.array(weights)
    E_cfg, E_dgm = G_cfg - G_star, G_dgm - G_star

    print(f"level={args.level} gamma={args.gamma} n_test_points={len(results['CFG']['kl'])}")
    print(f"skipped rows: {n_skipped_empty} empty (zero mass under p1/q1/q_gamma), "
          f"{n_skipped_supp} with <2 shared-support candidates; "
          f"masked entries: {n_masked_entries}/{n_total_entries} "
          f"({100*n_masked_entries/max(n_total_entries,1):.1f}%) excluded via partial support\n")
    print(f"exact target used: joint-tempered-then-marginalized q_gamma "
          f"(mean ||gamma*g_star(1) - g_star(gamma)|| = {np.mean(naive_vs_proper_gap):.4f} "
          f"-- the naive 'just scale the gamma=1 correction' shortcut would be off by this much)")
    print(f"{'method':28s} {'mean KL(q*||q)':>16s} {'mean ||g-g*||':>16s} {'mean cos(g,g*)':>16s} "
          f"{'mean leaked mass':>17s}")
    for name in ["CFG", "DGM-post"]:
        r = results[name]
        print(f"{name:28s} {np.mean(r['kl']):16.4f} {np.mean(r['l2']):16.4f} {np.mean(r['cos']):16.4f} "
              f"{np.mean(r['leak']):17.4f}")
    print(f"{'  (p1-weighted average)':28s}", end="")
    print(f" {np.average(results['CFG']['kl'], weights=weights):16.4f}"
          f" {np.average(results['CFG']['l2'], weights=weights):16.4f}"
          f" {np.average(results['CFG']['cos'], weights=weights):16.4f}"
          f" {np.average(results['CFG']['leak'], weights=weights):17.4f}  [CFG]")
    print(f"{'':28s} {np.average(results['DGM-post']['kl'], weights=weights):16.4f}"
          f" {np.average(results['DGM-post']['l2'], weights=weights):16.4f}"
          f" {np.average(results['DGM-post']['cos'], weights=weights):16.4f}"
          f" {np.average(results['DGM-post']['leak'], weights=weights):17.4f}  [DGM-post]")
    print("(leaked mass = probability assigned outside the exact target support; "
          "KL/L2/cos compare shape on shared support)")
    print(f"sanity check (should be ~0 by construction): leaked mass of "
          f"DGM-post (true base)={np.mean(leak_true_base):.6f}, "
          f"DGM-post (true guidance)={np.mean(leak_true_guidance):.6f}")
    print()
    print("DGM-post error decomposition (KL(q*||.) only, holding one side exact):")
    print(f"{'  learned base + learned guidance (as above)':44s} {np.mean(results['DGM-post']['kl']):.4f}")
    print(f"{'  TRUE base + learned guidance':44s} {np.mean(results['DGM-post (true base)']['kl']):.4f}")
    print(f"{'  learned base + TRUE guidance':44s} {np.mean(results['DGM-post (true guidance)']['kl']):.4f}")
    print("  (CFG has no analogous decomposition: its conditional branch is one")
    print("   fused network, not a base x guidance factorization, by construction.)")

    # Inspect dominant directions and effective rank of each total error matrix.
    print("\n=== SVD of guidance-error matrices (E = G_learned - G_star, "
          f"shape [{E_cfg.shape[0]}, {E_cfg.shape[1]}]) ===")
    ramp = np.arange(GRID_SIZE, dtype=np.float64)
    ramp = (ramp - ramp.mean()) / (np.linalg.norm(ramp - ramp.mean()) + EPS)
    for name, E in [("CFG", E_cfg), ("DGM-post", E_dgm)]:
        U, S, Vt = np.linalg.svd(E, full_matrices=False)
        energy = S ** 2
        frac = energy / energy.sum()
        eff_rank = float(np.exp(-np.sum(frac * np.log(frac + EPS))))
        top_v = Vt[0]
        ramp_align = abs(float(np.dot(top_v, ramp)))
        print(f"{name:10s} singular values (top 5): {np.round(S[:5], 2)}  "
              f"top-1 energy share: {frac[0]*100:.1f}%  effective rank: {eff_rank:.2f}  "
              f"|corr(top error dir, linear ramp)|: {ramp_align:.3f}")

    cos_top = abs(float(np.dot(np.linalg.svd(E_cfg, full_matrices=False)[2][0],
                               np.linalg.svd(E_dgm, full_matrices=False)[2][0])))
    print(f"\n|cos(top error direction of CFG, top error direction of DGM-post)| = {cos_top:.3f}")
    print("(near 1: both methods err the same way, just by different amounts;")
    print(" near 0: they fail in genuinely different, independent directions)")

    # Split each guidance matrix into a global mean and state-dependent residual.
    def decompose(G):
        mean_vec = G.mean(axis=0)
        R = G - mean_vec
        n = G.shape[0]
        mean_frac = (n * np.dot(mean_vec, mean_vec)) / (np.sum(G ** 2) + EPS)
        return mean_vec, R, mean_frac

    def report(tag, G_cfg_, G_dgm_, G_star_):
        m_cfg, R_cfg, mf_cfg = decompose(G_cfg_)
        m_dgm, R_dgm, mf_dgm = decompose(G_dgm_)
        m_star, R_star, mf_star = decompose(G_star_)
        print(f"\n=== global-mean / state-dependent-residual decomposition ({tag}, "
              f"n={G_star_.shape[0]}) ===")
        # Pair error magnitudes with cosine alignment to distinguish scale from direction.
        print(f"{'':10s} {'MeanFrac':>10s} {'E_mean':>10s} {'rho_mean':>10s} "
              f"{'E_detail':>10s} {'rho_detail':>11s} {'|mean|/|mean*|':>15s}")
        star_mean_norm = float(np.linalg.norm(m_star))
        for name, m, R, mf in [("CFG", m_cfg, R_cfg, mf_cfg), ("DGM-post", m_dgm, R_dgm, mf_dgm)]:
            e_mean = float(np.linalg.norm(m - m_star))
            e_detail = float(np.linalg.norm(R - R_star))
            rho_mean = float(np.dot(m, m_star)
                             / (np.linalg.norm(m) * star_mean_norm + EPS))
            rho_detail = float(np.dot(R.ravel(), R_star.ravel())
                                / (np.linalg.norm(R) * np.linalg.norm(R_star) + EPS))
            ratio = float(np.linalg.norm(m) / (star_mean_norm + EPS))
            print(f"{name:10s} {mf:10.3f} {e_mean:10.4f} {rho_mean:10.3f} "
                  f"{e_detail:10.4f} {rho_detail:11.3f} {ratio:15.3f}")
        print(f"{'star':10s} {mf_star:10.3f} {'--':>10s} {'--':>10s} "
              f"{'--':>10s} {'--':>11s} {'1.000':>15s}")

    report("all t pooled", G_cfg, G_dgm, G_star)

    # Check whether averaging over time replicates changes the decomposition.
    # This still pools the two revealed-coordinate groups.
    n_t = len(args.ts)
    if G_cfg.shape[0] % n_t == 0:
        reshape = lambda G: G.reshape(-1, n_t, GRID_SIZE).mean(axis=1)
        report("t-averaged per state", reshape(G_cfg), reshape(G_dgm), reshape(G_star))

    # Compare full-matrix alignment and total error magnitude.
    vec_cos = float(np.dot(E_cfg.ravel(), E_dgm.ravel())
                    / (np.linalg.norm(E_cfg) * np.linalg.norm(E_dgm) + EPS))
    fro_ratio = float(np.linalg.norm(E_dgm) / (np.linalg.norm(E_cfg) + EPS))
    print(f"\ncos(vec(E_CFG), vec(E_DGM-post)) = {vec_cos:.3f}  "
          f"(pointwise alignment across all {E_cfg.size} entries, not just the top mode)")
    print(f"||E_DGM-post||_F / ||E_CFG||_F = {fro_ratio:.3f}  "
          f"(DGM-post's total error is {fro_ratio*100:.0f}% of CFG's)")


if __name__ == "__main__":
    main()
