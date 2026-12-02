"""Sweep guidance strength (gamma) per method; plot TV / D_C2 distortion curves.

gamma=1 is the "exact" point for every method here: PFG/D-CFG/Logit-CFG at gamma=1
are the plain conditional model (no CFG extrapolation); the rate-based net at
gamma=1 is the exact Bayes-consistent class-conditional correction (README §3
eq 4.2); DGM-post's gamma is a newly added exponent on its density-ratio
correction (dr ** gamma, previously hardcoded to gamma=1 with no knob). Using
gamma=2 for the CFG family (as draw_toy.py's default) versus gamma=1 for the
DGM family is an apples-to-oranges comparison of "extrapolated" vs "exact";
this script sweeps every method across the same gamma range instead.

PG and DGM-rate share the same rate-guidance net (RateGuidance) and only
differ, in draw_toy.py's single-gamma comparison, by which fixed gamma they
report at (args.gamma for PG, 1.0 for DGM-rate). Swept across the same gamma
values with the same net, they are mechanistically identical, so this script
plots them as one "PG-rate/DGM-rate" curve rather than two overlapping lines.

One figure: rows = noise level, columns = [TV, D_C2], one line per method.

    python sweep_toy.py --env moons
"""
import argparse
import json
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
from toy_metrics import pmf_grid, tv_distance, c2_marginal, d_c2_distortion  # noqa: E402
from train_cond import CondToyMLP                                       # noqa: E402
from sampler import sample_pf                                          # noqa: E402
from dataset.moons import inf_train_gen, MOON_LEVELS               # noqa: E402
from draw_toy import (load_model, sample_unconditional,                # noqa: E402
                      sample_with_rate_guidance, sample_with_posterior_guidance,
                      GRID_SIZE, NOISE_LEVELS)

GAMMAS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
PF_METHOD_FOR = {"PFG": "pfg", "D-CFG": "dcfg", "Logit-CFG": "posterior_cfg"}
ALL_METHODS = ["PG-rate/DGM-rate", "PFG", "DGM-post", "D-CFG", "Logit-CFG"]


def main():
    parser = argparse.ArgumentParser(
        description="Sweep guidance strength per method; plot TV/D_C2 vs gamma."
    )
    parser.add_argument("--env", default="moons")
    parser.add_argument("--plot-only", action="store_true",
                        help="redraw from figs/sweep_<env>_results.json, no sampling")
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

    if args.plot_only:
        cached = _HERE / "figs" / f"sweep_{args.env}_results.json"
        with open(cached) as f:
            payload = json.load(f)
        print(f"[plot-only] loaded {cached}")
        # method labels have been renamed since some cached runs were written
        legacy = {"PG/DGM-rate": "PG-rate/DGM-rate", "H-CFG": "Logit-CFG"}
        results = {lvl: {legacy.get(m, m): v for m, v in per.items()}
                   for lvl, per in payload["results"].items()}
        write_outputs(payload["gammas"], results, args.env)
        return

    device = "cpu" if args.device == "mps" else args.device
    model_root = _HERE / "models" / f"toy_{args.model_source}" / args.env

    clean_data, clean_c1, _, _ = inf_train_gen(
        args.env, batch_size=200_000, level="clean", seed=args.seed
    )
    clean_c1 = clean_c1.reshape(-1)
    target_class = 1.0
    random_generator = np.random.default_rng(args.seed)

    base_model = load_model(ToyMLP, model_root / "base.pth")
    base_samples = (
        sample_unconditional(base_model, args.sample_count, args.num_steps, device)
        if base_model is not None else None
    )

    results = {level: {m: {"TV": [], "D_C2": []} for m in ALL_METHODS} for level in NOISE_LEVELS}

    for noise_level in NOISE_LEVELS:
        level_model_root = model_root / noise_level
        level_data, _, _, _ = inf_train_gen(
            args.env, batch_size=len(clean_data), level=noise_level, seed=args.seed)
        if not np.array_equal(clean_data, level_data):
            raise RuntimeError("level changes must not change the sampled data states")

        alpha = MOON_LEVELS[noise_level]
        true_weight = np.where(clean_c1 == 0.0, 2.0 * alpha, 2.0 * (1.0 - alpha))
        true_weight = true_weight / true_weight.sum()
        true_c2_marg = c2_marginal(clean_data[:, 0], weights=true_weight, num_bins=GRID_SIZE)
        p_xy_samples = clean_data[
            random_generator.choice(len(clean_data), size=args.sample_count, p=true_weight)
        ]
        p_xy_pmf = pmf_grid(p_xy_samples, GRID_SIZE)

        conditional_model = load_model(CondToyMLP, level_model_root / "cond.pth", c_embed=128)
        rate_model = load_model(RateGuidance, level_model_root / "rate.pth")
        posterior_model = load_model(PosteriorGuidance, level_model_root / "posterior.pth")

        for gamma in GAMMAS:
            samples_for = {}
            if conditional_model is not None and base_samples is not None:
                for display_name, method in PF_METHOD_FOR.items():
                    samples_for[display_name] = sample_pf(
                        conditional_model.to(device), method, gamma, target_class,
                        args.sample_count, args.num_steps, device=device,
                    ).cpu().numpy()
            if base_model is not None and rate_model is not None:
                samples_for["PG-rate/DGM-rate"] = sample_with_rate_guidance(
                    base_model, rate_model, gamma, args.sample_count, args.num_steps, device,
                )
            if base_model is not None and posterior_model is not None:
                samples_for["DGM-post"] = sample_with_posterior_guidance(
                    base_model, posterior_model, args.sample_count, args.num_steps, device,
                    guidance_strength=gamma,
                )

            for method_name in ALL_METHODS:
                if method_name in samples_for:
                    g = samples_for[method_name]
                    tv = tv_distance(pmf_grid(g, GRID_SIZE), p_xy_pmf)
                    dc2 = d_c2_distortion(g[:, 0], true_c2_marg, GRID_SIZE)
                else:
                    tv, dc2 = np.nan, np.nan
                results[noise_level][method_name]["TV"].append(tv)
                results[noise_level][method_name]["D_C2"].append(dc2)

            print(f"[{noise_level}] gamma={gamma:g}: " + "  ".join(
                f"{m}:TV={results[noise_level][m]['TV'][-1]:.3f}" for m in ALL_METHODS
                if not np.isnan(results[noise_level][m]["TV"][-1])))

    write_outputs(GAMMAS, results, args.env)


def write_outputs(gammas, results, env):
    """Draw the sweep figure and persist the raw numbers.

    Split out of main() so --plot-only can redraw from the cached JSON
    without repeating the sampling, which is the expensive part.
    """
    fig, axes = plt.subplots(len(NOISE_LEVELS), 2, figsize=(11, 3.2 * len(NOISE_LEVELS)))
    colors = plt.cm.tab10(np.linspace(0, 1, len(ALL_METHODS)))
    for row, noise_level in enumerate(NOISE_LEVELS):
        for col, metric in enumerate(["TV", "D_C2"]):
            ax = axes[row, col]
            for method_name, color in zip(ALL_METHODS, colors):
                ys = results[noise_level][method_name][metric]
                if all(np.isnan(y) for y in ys):
                    continue
                ax.plot(gammas, ys, marker="o", label=method_name, color=color)
            ax.axvline(1.0, color="gray", linestyle="--", linewidth=1, alpha=0.6)
            ax.set_xlabel("guidance strength γ")
            ax.set_ylabel(metric)
            ax.set_title(f"{noise_level}: {metric} vs γ")
            if row == 0 and col == 1:
                ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    (_HERE / "figs").mkdir(exist_ok=True)
    out = _HERE / "figs" / f"sweep_{env}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("saved ->", out)

    json_out = _HERE / "figs" / f"sweep_{env}_results.json"
    with open(json_out, "w") as f:
        json.dump({"gammas": gammas, "results": results}, f, indent=2)
    print("saved ->", json_out)


if __name__ == "__main__":
    main()
