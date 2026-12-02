"""Generation for the 50 nt dual-target MPRA experiment. This is the
script that produces the sequence pools the paper reports on, one method per
invocation: uncond, cond (Logit-CFG on joint_target), pfg, dcfg, DGM-post,
PG-rate, DGM-rate.

PG-rate and DGM-rate share one trained rate network and one code path; they
differ only in whether the guidance exponent is args.guidance_scale or fixed
at 1, so at guidance_scale=1 the two are the same computation and any spread
between their pools bounds run-to-run reproducibility rather than separating
two methods.

Each run writes {method}_g{scale}_n{n}_nfe{nfe}.txt to --save-dir and prints
MRL (local BiGRU predictor on the real target) and MFE (direct ViennaRNA
folding, no surrogate). Downstream analysis reads those pools; see
run_generate.sh for the full set the paper uses.

Usage:
    python generate.py --method dgm_post --n-samples 5000 --nfe 50
"""

import argparse
import json
import os

import RNA
import torch
import torch.nn as nn
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler

from hydraflow.denoiser import build_denoiser, sinusoidal_embedding
from hydraflow.data import load_dictionary
from hydraflow.flow import flow_sample
from hydraflow.guidance import (
    GuidanceHead, RateGuidanceHead, FlowWithRateGuidance,
    flow_sample_guided, flow_sample_rate_guided,
)
from hydraflow.guidance_cfg_family import flow_sample_pfg, flow_sample_dcfg
from hydraflow.predictor.gru_predictor import seq_to_onehot
from hydraflow.predictor.gru_predictor import BiGRUMRLPredictor

EXP_ROOT = os.environ.get("HYDRAFLOW_OUTPUT_ROOT", "./runs") + "/MPRA"
BASE_DIR = os.path.join(EXP_ROOT, "uncond")
CFG_DIR = os.path.join(EXP_ROOT, "cond")
POST_DIR = os.path.join(EXP_ROOT, "posterior_guidance_finetune")
RATE_DIR = os.path.join(EXP_ROOT, "rate_guidance")
PREDICTOR_DIR = os.path.join(EXP_ROOT, "predictor_bigru_te")
DICT_DIR = os.environ.get("HYDRAFLOW_DATA_ROOT", "./data") + "/HydraRNA/dict/"

FIXED_LENGTH = 52  # 50nt + BOS + EOS, no padding
SEQ_LEN = FIXED_LENGTH - 1


class DualDenoiserGuidance(nn.Module):
    """Base (untouched uncond) gives posterior_logits, a SEPARATE fine-tuned denoiser
    feeds guidance_head for log_h."""

    def __init__(self, base_denoiser, finetuned_denoiser, guidance_head):
        super().__init__()
        self.base_denoiser = base_denoiser
        self.finetuned_denoiser = finetuned_denoiser
        self.guidance_head = guidance_head

    @torch.no_grad()
    def forward(self, x, t):
        base_cond = self.base_denoiser.time_mlp(sinusoidal_embedding(t, self.base_denoiser.embed_dim))
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            base_features, _ = self.base_denoiser.encoder.extract_features(x, cond_emb=base_cond)
        posterior_logits = self.base_denoiser.encoder.lm_head(base_features.float())

        ft_cond = self.finetuned_denoiser.time_mlp(sinusoidal_embedding(t, self.finetuned_denoiser.embed_dim))
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            ft_features, _ = self.finetuned_denoiser.encoder.extract_features(x, cond_emb=ft_cond)
        log_h = self.guidance_head(ft_features.float(), t)
        return posterior_logits, log_h


def _load_denoiser(cfg, device, n_cond_features=0):
    d = build_denoiser(
        weight_path=cfg["weight_path"], adaln=cfg.get("adaln", True),
        embed_dim=cfg.get("embed_dim", 1024), cond_dim=cfg.get("cond_dim", 128),
        n_cond_features=n_cond_features,
    )
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True,
                    choices=["uncond", "cond", "dgm_post", "pg", "dgm_rate", "pfg", "dcfg"])
    ap.add_argument("--n-samples", type=int, default=200)
    ap.add_argument("--nfe", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=200)
    ap.add_argument("--guidance-scale", type=float, default=1.0)
    ap.add_argument("--rate-chunk-size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--save-dir", default=os.path.join(EXP_ROOT, "compare"))
    args = ap.parse_args()
    device = args.device
    os.makedirs(args.save_dir, exist_ok=True)

    dictionary = load_dictionary(DICT_DIR)
    MASK_IDX = dictionary.index("<mask>")
    BOS_IDX = dictionary.index("<s>")
    EOS_IDX = dictionary.eos()
    PAD_IDX = dictionary.pad()
    VOCAB_SIZE = len(dictionary)
    NUC_TOKENS = {dictionary.index(c): c for c in "ATGC"}

    def decode_batch(x):
        return ["".join(NUC_TOKENS.get(t.item(), "") for t in row if t.item() in NUC_TOKENS) for row in x]

    base_cfg = json.load(open(os.path.join(BASE_DIR, "config.json")))
    base_denoiser = _load_denoiser(base_cfg, device)
    base_state = torch.load(os.path.join(BASE_DIR, "best.pt"), map_location="cpu", weights_only=True)
    base_denoiser.load_state_dict(base_state["model"] if "model" in base_state else base_state)
    base_denoiser = base_denoiser.to(device).eval()
    path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=base_cfg.get("scheduler_n", 2.0)))
    print(f"loaded base uncond denoiser from {BASE_DIR}")

    torch.manual_seed(args.seed)

    def gen_chunked(fn):
        out = []
        remaining = args.n_samples
        while remaining > 0:
            b = min(args.batch_size, remaining)
            with torch.no_grad():
                x = fn(b)
            out.append(x.cpu())
            remaining -= b
            print(f"  generated {args.n_samples - remaining}/{args.n_samples}")
        return torch.cat(out, dim=0)

    if args.method == "uncond":
        x = gen_chunked(lambda b: flow_sample(
            base_denoiser, path, SEQ_LEN, b, args.nfe, MASK_IDX, VOCAB_SIZE, device,
            bos_idx=BOS_IDX, eos_idx=EOS_IDX, left_pad=True, epsilon=5e-4,
            amp_dtype=torch.bfloat16))

    elif args.method == "cond":
        cfg_cfg = json.load(open(os.path.join(CFG_DIR, "config.json")))
        cfg_denoiser = _load_denoiser(cfg_cfg, device, n_cond_features=cfg_cfg.get("n_cond_features", 1))
        cfg_state = torch.load(os.path.join(CFG_DIR, "best.pt"), map_location="cpu", weights_only=True)
        cfg_denoiser.load_state_dict(cfg_state["model"] if "model" in cfg_state else cfg_state)
        cfg_denoiser = cfg_denoiser.to(device).eval()
        path_cfg = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=cfg_cfg.get("scheduler_n", 2.0)))
        print(f"loaded CFG-conditional denoiser from {CFG_DIR}")
        x = gen_chunked(lambda b: flow_sample(
            cfg_denoiser, path_cfg, SEQ_LEN, b, args.nfe, MASK_IDX, VOCAB_SIZE, device,
            bos_idx=BOS_IDX, eos_idx=EOS_IDX, left_pad=True, epsilon=5e-4,
            cond_features=torch.full((b, 1), 1.0, device=device), cfg_weight=args.guidance_scale,
            amp_dtype=torch.bfloat16))

    elif args.method in ("pfg", "dcfg"):
        cfg_cfg = json.load(open(os.path.join(CFG_DIR, "config.json")))
        cfg_denoiser = _load_denoiser(cfg_cfg, device, n_cond_features=cfg_cfg.get("n_cond_features", 1))
        cfg_state = torch.load(os.path.join(CFG_DIR, "best.pt"), map_location="cpu", weights_only=True)
        cfg_denoiser.load_state_dict(cfg_state["model"] if "model" in cfg_state else cfg_state)
        cfg_denoiser = cfg_denoiser.to(device).eval()
        path_cfg = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=cfg_cfg.get("scheduler_n", 2.0)))
        print(f"loaded CFG-conditional denoiser from {CFG_DIR}")
        sample_fn = flow_sample_pfg if args.method == "pfg" else flow_sample_dcfg
        x = gen_chunked(lambda b: sample_fn(
            cfg_denoiser, path_cfg, SEQ_LEN, b, args.nfe, MASK_IDX, VOCAB_SIZE, device,
            cond_features=torch.full((b, 1), 1.0, device=device), gamma=args.guidance_scale,
            bos_idx=BOS_IDX, eos_idx=EOS_IDX, left_pad=True, epsilon=5e-4,
            amp_dtype=torch.bfloat16))

    elif args.method == "dgm_post":
        post_cfg = json.load(open(os.path.join(POST_DIR, "config.json")))
        post_state = torch.load(os.path.join(POST_DIR, "best.pt"), map_location="cpu", weights_only=True)
        guidance_head = GuidanceHead(
            base_denoiser.embed_dim, VOCAB_SIZE, post_cfg["guidance_hidden"],
            blocks=tuple(post_cfg["head_blocks"] or ["ssm"]), n_heads=post_cfg["head_n_heads"],
        ).to(device)
        guidance_head.load_state_dict(post_state["guidance_head"])
        if "denoiser" in post_state:
            finetuned_denoiser = _load_denoiser(base_cfg, device)
            finetuned_denoiser.load_state_dict(post_state["denoiser"])
            finetuned_denoiser = finetuned_denoiser.to(device).eval()
            print(f"loaded fine-tuned denoiser from {POST_DIR}/best.pt (epoch {post_state.get('epoch', '?')})")
        else:
            print("[warn] no 'denoiser' key yet -- backbone still frozen, using base as finetuned too")
            finetuned_denoiser = base_denoiser
        model = DualDenoiserGuidance(base_denoiser, finetuned_denoiser, guidance_head).to(device).eval()
        x = gen_chunked(lambda b: flow_sample_guided(
            model, path, SEQ_LEN, b, args.nfe, MASK_IDX, VOCAB_SIZE, device,
            bos_idx=BOS_IDX, eos_idx=EOS_IDX, left_pad=True, epsilon=5e-4,
            guidance_scale=args.guidance_scale))

    else:  # pg, dgm_rate
        rate_cfg = json.load(open(os.path.join(RATE_DIR, "config.json")))
        rate_state = torch.load(os.path.join(RATE_DIR, "best.pt"), map_location="cpu", weights_only=True)
        if "denoiser" in rate_state:
            rate_denoiser = _load_denoiser(base_cfg, device)
            rate_denoiser.load_state_dict(rate_state["denoiser"])
            rate_denoiser = rate_denoiser.to(device).eval()
            print(f"loaded fine-tuned rate denoiser from {RATE_DIR}/best.pt (epoch {rate_state.get('epoch', '?')})")
        else:
            print("[warn] no 'denoiser' key yet -- backbone still frozen, using base as rate denoiser too")
            rate_denoiser = base_denoiser
        rate_model = FlowWithRateGuidance(
            rate_denoiser, guidance_hidden=rate_cfg["guidance_hidden"],
            head_blocks=tuple(rate_cfg["head_blocks"] or ["ssm"]), head_n_heads=rate_cfg["head_n_heads"],
            amp_dtype=torch.bfloat16,
        ).to(device)
        rate_model.rate_head.load_state_dict(rate_state["rate_head"])
        rate_model.eval()
        gamma = args.guidance_scale if args.method == "pg" else 1.0
        x = gen_chunked(lambda b: flow_sample_rate_guided(
            base_denoiser, rate_model, path, SEQ_LEN, b, args.nfe, MASK_IDX, VOCAB_SIZE, device,
            pad_idx=PAD_IDX, bos_idx=BOS_IDX, eos_idx=EOS_IDX, left_pad=True, epsilon=5e-4,
            guidance_scale=gamma, rate_chunk_size=args.rate_chunk_size,
            amp_dtype=torch.bfloat16))

    seqs = decode_batch(x)
    valid = [s for s in seqs if len(s) == 50 and all(c in "ATGC" for c in s)]
    print(f"\nn={len(seqs)} valid(len=50, ATGC only)={len(valid)}")

    # TE prediction (real target, own local BiGRU predictor)
    gru = BiGRUMRLPredictor(64, 2, 0.2)
    gru.load_state_dict(torch.load(os.path.join(PREDICTOR_DIR, "best.pt"), map_location=device, weights_only=True))
    gru.to(device).eval()
    scaler = json.load(open(os.path.join(PREDICTOR_DIR, "scaler.json")))

    @torch.no_grad()
    def predict_te(seqs, maxlen=50, batch=2048):
        import numpy as np
        preds = []
        for i in range(0, len(seqs), batch):
            chunk = seqs[i:i + batch]
            arrs, lens = [], []
            for s in chunk:
                arr, L = seq_to_onehot(s, maxlen)
                arrs.append(arr)
                lens.append(L)
            arrs_t = torch.from_numpy(np.stack(arrs)).to(device)
            lens_t = torch.tensor(lens, dtype=torch.long, device=device)
            preds.append(gru(arrs_t, lens_t).cpu().numpy())
        return np.concatenate(preds) * scaler["std"] + scaler["mean"]

    def fold_mfe(seq):
        fc = RNA.fold_compound(seq.replace("T", "U"))
        _, mfe = fc.mfe()
        return mfe

    if valid:
        te = predict_te(valid)
        mfe = [fold_mfe(s) for s in valid]
        gc = [sum(c in "GC" for c in s) / len(s) for s in valid]
        print(f"TE_mean={te.mean():.3f}  MFE_mean={sum(mfe)/len(mfe):.3f}  GC_mean={sum(gc)/len(gc):.3f}")

    # Seed suffix only when non-default, so the established pool names stay
    # stable and a replicate run cannot overwrite the pool it replicates.
    seed_tag = "" if args.seed == 42 else f"_s{args.seed}"
    out_path = os.path.join(
        args.save_dir,
        f"{args.method}_g{args.guidance_scale}_n{args.n_samples}_nfe{args.nfe}{seed_tag}.txt")
    with open(out_path, "w") as f:
        f.write(f"# {args.method} guidance_scale={args.guidance_scale} n={args.n_samples} nfe={args.nfe}\n")
        for s in seqs:
            f.write(s + "\n")
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
