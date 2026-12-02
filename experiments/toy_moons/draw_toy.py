"""Compare guidance methods against the true conditional, across noise levels.

Columns:  p(x|y) [true conditional] | base | Logit-CFG | D-CFG | PFG (CFG
          family) | PG | DGM-rate | DGM-post (predictor-guided family)
Rows:     noise level  clean / soft / coarse

y is the class event C1=1 (already binary in moons). p(x|y) comes from
DATA (no model): p*(x|C1=1;alpha) = 2*alpha*p(x) on the upper moon, else
2*(1-alpha)*p(x) (README "Toy 2d data" section), with alpha the noise level's
flip probability -- the exact Bayes-optimal target given THAT level's noisy
label, not just the clean lower-moon subset. All rate/posterior predictors
are trained with the class-conditional specialization r=c1 (README §3 eq
4.2), so every guided method targets this same (level-dependent) p(x|y).
Each occupied grid cell is one dot, colored by its sample count (shared
viridis scale across every panel) so density is visible instead of just
whichever sample happened to land there last. Each panel reports two
numbers: TV distance to its target on the full state x (base -> unconditional
data; every other method -> p(x|y)), and D_C2 -- the README's boxed
side-property distortion, D_C2^(m,c) = 0.5 * sum_k |c2-marginal of the
method's samples - c2-marginal of p(x|y)|.

    python draw_toy.py --env moons --gamma 2
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from model_toy import ToyMLP, RateGuidance, PosteriorGuidance          # noqa: E402
from utils import KOConvexScheduler, WrappedModel, GuidanceModelWrapper  # noqa: E402
from guided_prob import WrappedConditionalProb                        # noqa: E402
from toy_metrics import (pmf_grid, tv_distance,
                         c2_marginal, d_c2_distortion)                # noqa: E402
from discrete_solver import MixtureDiscreteEulerSolver_RateGuidance    # noqa: E402
from train_cond import CondToyMLP                                       # noqa: E402
from sampler import sample_pf                                          # noqa: E402
from dataset.moons import (inf_train_gen, grid_mean_field,
                                make_c2_field, MOON_LEVELS)              # noqa: E402
from flow_matching.path import MixtureDiscreteProbPath                 # noqa: E402
from flow_matching.solver import MixtureDiscreteEulerSolver            # noqa: E402

GRID_SIZE = 33
VOCAB_SIZE = GRID_SIZE + 1
MASK_TOKEN = GRID_SIZE
NOISE_LEVELS = ["clean", "soft", "coarse"]


def lookup_grid_values(grid_field, coordinates):
    """Read one value from ``grid_field`` for each integer coordinate."""
    x = coordinates[:, 0].astype(int)
    y = coordinates[:, 1].astype(int)
    return grid_field[x, y]


def load_model(model_class, path, **model_kwargs):
    if not Path(path).exists():
        return None
    net = model_class(vocab_size=VOCAB_SIZE, hidden_dim=256, **model_kwargs)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)); net.eval()
    return net


def sample_unconditional(base_model, sample_count, num_steps, device):
    path = MixtureDiscreteProbPath(scheduler=KOConvexScheduler())
    solver = MixtureDiscreteEulerSolver(
        model=WrappedModel(base_model.to(device)),
        path=path,
        vocabulary_size=VOCAB_SIZE,
    )
    initial_state = torch.full(
        (sample_count, 2), MASK_TOKEN, dtype=torch.long, device=device
    )
    return solver.sample(
        x_init=initial_state, step_size=1.0 / num_steps, verbose=False
    ).cpu().numpy()


def sample_with_rate_guidance(
    base_model, rate_model, guidance_strength, sample_count, num_steps, device
):
    path = MixtureDiscreteProbPath(scheduler=KOConvexScheduler())
    solver = MixtureDiscreteEulerSolver_RateGuidance(
        model=WrappedModel(base_model.to(device)),
        path=path,
        vocabulary_size=VOCAB_SIZE,
        guidance_model=GuidanceModelWrapper(rate_model.to(device)),
    )
    initial_state = torch.full(
        (sample_count, 2), MASK_TOKEN, dtype=torch.long, device=device
    )
    return solver.sample(
        x_init=initial_state,
        step_size=1.0 / num_steps,
        verbose=False,
        guidance_strength=guidance_strength,
    ).cpu().numpy()


def sample_with_posterior_guidance(
    base_model, posterior_model, sample_count, num_steps, device, guidance_strength=1.0
):
    path = MixtureDiscreteProbPath(scheduler=KOConvexScheduler())
    guided_model = WrappedConditionalProb(
        WrappedModel(base_model.to(device)),
        GuidanceModelWrapper(posterior_model.to(device)),
        guidance_strength=guidance_strength,
    )
    solver = MixtureDiscreteEulerSolver(
        model=guided_model, path=path, vocabulary_size=VOCAB_SIZE
    )
    initial_state = torch.full(
        (sample_count, 2), MASK_TOKEN, dtype=torch.long, device=device
    )
    return solver.sample(
        x_init=initial_state, step_size=1.0 / num_steps, verbose=False
    ).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(
        description="Compare toy guidance methods against data-derived targets."
    )
    parser.add_argument("--env", default="moons")
    parser.add_argument("--gamma", dest="guidance_strength", type=float, default=2.0)
    parser.add_argument("--nfe", dest="num_steps", type=int, default=64)
    parser.add_argument("--n", dest="sample_count", type=int, default=2000)
    parser.add_argument("--src", dest="model_source", default="mask")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=("cuda" if torch.cuda.is_available()
                    else "mps" if torch.backends.mps.is_available() else "cpu"))
    args = parser.parse_args()
    # --seed has to cover the samplers too, not just the numpy data draw:
    # every sampler here draws from torch's global RNG.
    torch.manual_seed(args.seed)
    device = "cpu" if args.device == "mps" else args.device
    model_root = _HERE / "models" / f"toy_{args.model_source}" / args.env

    clean_data, clean_c1, _, _ = inf_train_gen(
        args.env, batch_size=200_000, level="clean", seed=args.seed
    )
    clean_c1 = clean_c1.reshape(-1)
    c2_grid = make_c2_field()
    clean_c1_grid = grid_mean_field(clean_data, clean_c1)
    target_class = 1.0                                          # y = 1{C1 = 1}
    random_generator = np.random.default_rng(args.seed)

    base_model = load_model(ToyMLP, model_root / "base.pth")
    base_samples = (
        sample_unconditional(base_model, args.sample_count, args.num_steps, device)
        if base_model is not None else None
    )

    # display name -> internal sample_pf() method name (sampler.METHODS)
    pf_method_for = {"Logit-CFG": "posterior_cfg", "D-CFG": "dcfg", "PFG": "pfg"}
    # Grouped by family: classifier-free (Logit-CFG, D-CFG, PFG) then
    # predictor-guided (PG, DGM-rate, DGM-post) -- family boundary is the
    # dominant axis in the real-data results, so the toy figure groups the
    # same way rather than listing methods in derivation order.
    # DGM-rate has no column of its own. It shares an architecture and a
    # sampling path with PG-rate and coincides with it at gamma=1, which is
    # how the toy results table already reports the pair.
    panel_names = ["p(x|y)", "base", "Logit-CFG", "D-CFG", "PFG", "PG-rate", "DGM-post"]
    n_ref_cols = 2  # p(x|y), base -- not part of either guidance family
    cfg_family = ["Logit-CFG", "D-CFG", "PFG"]
    predictor_family = ["PG-rate", "DGM-post"]
    fig, axes = plt.subplots(len(NOISE_LEVELS), len(panel_names), figsize=(2.7 * len(panel_names), 2.9 * len(NOISE_LEVELS)))

    unconditional_reference_pmf = pmf_grid(clean_data, GRID_SIZE)
    # every guided method targets the same true conditional p(x|y) now that
    # PG/PFG/DGM-rate/DGM-post/D-CFG/Logit-CFG all use the class-conditional
    # specialization (README §3 eq 4.2) -- no more separate exp-tilt target.
    guided_methods = cfg_family + predictor_family

    def grid_counts(samples, grid_size=GRID_SIZE):
        xi, yi = samples[:, 0].astype(int), samples[:, 1].astype(int)
        count = np.zeros((grid_size, grid_size))
        np.add.at(count, (xi, yi), 1.0)
        return count

    def draw_panel(axis, count, title, density_vmax,
                  tv_distance_value=None, d_c2_value=None, mean_c1=None, mean_c2=None):
        occ_x1, occ_x2 = np.nonzero(count)
        axis.scatter(occ_x1, occ_x2, s=14, c=count[occ_x1, occ_x2],
                    cmap="viridis", vmin=0, vmax=density_vmax, rasterized=True)
        axis.set_xlim(0, GRID_SIZE - 1); axis.set_ylim(0, GRID_SIZE - 1); axis.set_aspect("equal")
        axis.set_xticks([]); axis.set_yticks([])
        # Only the method name. E[c1], E[c2], TV and D_C2 are in the toy
        # results table, and eight columns sharing \linewidth leave a panel
        # about 0.69in wide on the page -- too narrow to carry them without
        # the labels running into each other. They are still printed to stdout
        # per panel by the caller.
        # Name only; E[c1], E[c2], TV and D_C2 are in the toy results table.
        # This canvas is drawn near 19in wide and printed at \linewidth, a
        # factor of about 0.28, so these sizes are what put the labels near
        # 6-8pt on the page.
        axis.set_title(title, fontsize=24)

    rows_info = []
    for noise_level in NOISE_LEVELS:
        level_model_root = model_root / noise_level
        level_data, _, _, _ = inf_train_gen(
            args.env, batch_size=len(clean_data), level=noise_level, seed=args.seed)
        if not np.array_equal(clean_data, level_data):
            raise RuntimeError("level changes must not change the sampled data states")

        # exact Bayes target p*(x|C1=1; alpha) for THIS level (README "Toy 2d
        # data" section): upper moon gets 2*alpha*p(x), lower gets 2*(1-alpha)*p(x).
        alpha = MOON_LEVELS[noise_level]
        true_weight = np.where(clean_c1 == 0.0, 2.0 * alpha, 2.0 * (1.0 - alpha))
        true_weight = true_weight / true_weight.sum()
        true_c2_marginal = c2_marginal(clean_data[:, 0], weights=true_weight, num_bins=GRID_SIZE)

        generated_samples = {}
        generated_samples["p(x|y)"] = clean_data[
            random_generator.choice(len(clean_data), size=args.sample_count, p=true_weight)
        ]
        if base_samples is not None:
            generated_samples["base"] = base_samples
        conditional_model = load_model(CondToyMLP, level_model_root / "cond.pth", c_embed=128)
        if conditional_model is not None and base_samples is not None:
            for display_name, method in pf_method_for.items():
                generated_samples[display_name] = sample_pf(
                    conditional_model.to(device), method,
                    args.guidance_strength, target_class,
                    args.sample_count, args.num_steps, device=device,
                ).cpu().numpy()
        # PG-rate and DGM-rate share this one class-conditional-trained rate
        # net (README §3 eq 4.2); only the sampling-time exponent differs.
        rate_model = load_model(RateGuidance, level_model_root / "rate.pth")
        posterior_model = load_model(PosteriorGuidance, level_model_root / "posterior.pth")
        if base_model is not None and rate_model is not None:
            generated_samples["PG-rate"] = sample_with_rate_guidance(
                base_model, rate_model, args.guidance_strength,
                args.sample_count, args.num_steps, device,
            )
            # DGM-rate would be this same call with the exponent fixed at 1.
            # It is not drawn, so it is not sampled either; re-add it here if
            # the pair needs comparing at gamma != 1, where they diverge.
        if base_model is not None and posterior_model is not None:
            generated_samples["DGM-post"] = sample_with_posterior_guidance(
                base_model, posterior_model,
                args.sample_count, args.num_steps, device,
            )

        p_xy_pmf = pmf_grid(generated_samples["p(x|y)"], GRID_SIZE)
        tv_distances = {}
        d_c2_distances = {}
        if "base" in generated_samples:
            tv_distances["base"] = tv_distance(
                pmf_grid(generated_samples["base"], GRID_SIZE), unconditional_reference_pmf,
            )
        for method_name in guided_methods:
            if method_name in generated_samples:
                tv_distances[method_name] = tv_distance(
                    pmf_grid(generated_samples[method_name], GRID_SIZE), p_xy_pmf,
                )
        for method_name in ["base"] + guided_methods:
            if method_name in generated_samples:
                d_c2_distances[method_name] = d_c2_distortion(
                    generated_samples[method_name][:, 0], true_c2_marginal, GRID_SIZE,
                )

        counts = {name: grid_counts(samples) for name, samples in generated_samples.items()}
        mean_c1s = {name: np.nanmean(lookup_grid_values(clean_c1_grid, samples))
                   for name, samples in generated_samples.items()}
        mean_c2s = {name: np.nanmean(lookup_grid_values(c2_grid, samples))
                   for name, samples in generated_samples.items()}
        rows_info.append((noise_level, generated_samples, counts, tv_distances,
                         d_c2_distances, mean_c1s, mean_c2s))
        # c1 = fraction of samples on the target moon (noiseless labels), so
        # the exact conditional sits at 1-alpha, not at 1; c2 is the side property
        # E[C1] over generated samples. A sample on the opposite component still
        # carries C1=1 with probability alpha, so this is not the placement rate:
        # E[C1|x] = 1-alpha on the target component and alpha off it.
        alpha = MOON_LEVELS[noise_level]
        e_c1s = {name: (1.0 - alpha) * f + alpha * (1.0 - f)
                 for name, f in mean_c1s.items()}

        def _stat(name):
            # the p(x|y) reference panel has no distortion-to-itself entry
            dc2 = d_c2_distances.get(name)
            tail = f",dc2={dc2:.3f}" if dc2 is not None else ""
            return (f"{name}:Ec1={e_c1s[name]:.3f},ptgt={mean_c1s[name]:.3f},"
                    f"c2={mean_c2s[name]:+.3f}{tail}")
        print(f"[{noise_level}] " + "  ".join(
            _stat(name) for name in panel_names if name in generated_samples))

    density_vmax = max(count.max() for _, _, counts, *_ in rows_info for count in counts.values())

    for row_index, (noise_level, generated_samples, counts, tv_distances,
                    d_c2_distances, mean_c1s, mean_c2s) in enumerate(rows_info):
        for column_index, panel_name in enumerate(panel_names):
            axis = axes[row_index, column_index]
            if panel_name in generated_samples:
                draw_panel(
                    axis, counts[panel_name], panel_name if row_index == 0 else "",
                    density_vmax, tv_distance_value=tv_distances.get(panel_name),
                    d_c2_value=d_c2_distances.get(panel_name),
                    mean_c1=mean_c1s[panel_name], mean_c2=mean_c2s[panel_name],
                )
            else:
                axis.set_visible(False)
            if column_index == 0:
                axis.set_ylabel(noise_level, fontsize=24, weight="bold")

    fig.tight_layout()

    # Family grouping: vertical divider between the CFG and predictor-guided
    # blocks, plus a label above each block (drawn in figure coordinates so
    # tight_layout's column positions are respected).
    cfg_start, cfg_end = n_ref_cols, n_ref_cols + len(cfg_family) - 1
    pred_start, pred_end = cfg_end + 1, cfg_end + len(predictor_family)
    pos_cfg_l = axes[0, cfg_start].get_position()
    pos_cfg_r = axes[0, cfg_end].get_position()
    pos_pred_l = axes[0, pred_start].get_position()
    pos_pred_r = axes[0, pred_end].get_position()
    divider_x = (pos_cfg_r.x1 + pos_pred_l.x0) / 2.0
    fig.add_artist(plt.Line2D([divider_x, divider_x], [0.0, 1.02], transform=fig.transFigure,
                              color="gray", linestyle="--", linewidth=1.0))
    label_y = 1.01
    fig.text((pos_cfg_l.x0 + pos_cfg_r.x1) / 2.0, label_y, "classifier-free family",
             ha="center", va="bottom", fontsize=22, style="italic")
    fig.text((pos_pred_l.x0 + pos_pred_r.x1) / 2.0, label_y, "predictor-guided family",
             ha="center", va="bottom", fontsize=22, style="italic")
    (_HERE / "figs").mkdir(exist_ok=True)
    out = _HERE / "figs" / f"methods_{args.env}_g{args.guidance_strength}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight"); print("saved ->", out)


if __name__ == "__main__":
    main()
