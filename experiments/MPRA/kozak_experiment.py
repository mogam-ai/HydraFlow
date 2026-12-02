"""Kozak-fixed generation experiment for the 50 nt dual-target (TE+MFE)
setup: place a fixed Kozak-context motif ("GCCACC" by default) immediately before EOS and
generate the rest of the UTR (44 of the 50 nt are free), comparing:

  1) does guidance still shift TE/MFE with the suffix fixed? (uncond vs cond
     vs DGM-post, all with the motif seeded)
  2) how well is the Kozak motif preserved when NOT hard-clamped -- only
     seeded at t=0 and left to the model's own final-step prediction
     (force_fixed_suffix=False)?

Three conditions, all natural (seeded once, not re-clamped): uncond, cond
(joint_target=1, gamma=1), DGM-post (gamma=1).

Usage:
    python kozak_experiment.py --n-samples 1000 --nfe 50 --kozak GCCACC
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
from hydraflow.guidance import GuidanceHead, flow_sample_guided
from hydraflow.predictor.gru_predictor import seq_to_onehot
from hydraflow.predictor.gru_predictor import BiGRUMRLPredictor

EXP_ROOT = os.environ.get("HYDRAFLOW_OUTPUT_ROOT", "./runs") + "/MPRA"
BASE_DIR = os.path.join(EXP_ROOT, "uncond")
CFG_DIR = os.path.join(EXP_ROOT, "cond")
POST_DIR = os.path.join(EXP_ROOT, "posterior_guidance_finetune")
PREDICTOR_DIR = os.path.join(EXP_ROOT, "predictor_bigru_te")
DICT_DIR = os.environ.get("HYDRAFLOW_DATA_ROOT", "./data") + "/HydraRNA/dict/"

FIXED_LENGTH = 52  # 50nt + BOS + EOS, no padding
SEQ_LEN = FIXED_LENGTH - 1


class DualDenoiserGuidance(nn.Module):
    """Same pattern as generate.py: base (untouched uncond)
    gives posterior_logits, a SEPARATE fine-tuned denoiser feeds
    guidance_head for log_h."""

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
    ap.add_argument("--n-samples", type=int, default=1000)
    ap.add_argument("--nfe", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=1000)
    ap.add_argument("--kozak", default="GCCACC")
    ap.add_argument("--guidance-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--save-dir", default=os.path.join(EXP_ROOT, "compare", "kozak_experiment"))
    args = ap.parse_args()
    device = args.device
    os.makedirs(args.save_dir, exist_ok=True)

    dictionary = load_dictionary(DICT_DIR)
    MASK_IDX = dictionary.index("<mask>")
    BOS_IDX = dictionary.index("<s>")
    EOS_IDX = dictionary.eos()
    VOCAB_SIZE = len(dictionary)
    NUC_TOKENS = {dictionary.index(c): c for c in "ATGC"}

    kozak_seq = args.kozak.upper().replace("U", "T")
    kozak_tokens = torch.tensor([dictionary.index(c) for c in kozak_seq], dtype=torch.long)
    print(f"Kozak motif: {kozak_seq!r} -> tokens {kozak_tokens.tolist()} "
          f"({len(kozak_seq)}/{SEQ_LEN - 1} nt of the free region fixed)")

    def decode(tokens):
        return "".join(NUC_TOKENS.get(t.item(), "") for t in tokens if t.item() in NUC_TOKENS)

    def decode_batch(x):
        return [decode(x[i]) for i in range(x.shape[0])]

    def kozak_preserved(seqs):
        hits = [s.endswith(kozak_seq) for s in seqs]
        return sum(hits) / len(hits), hits

    base_cfg = json.load(open(os.path.join(BASE_DIR, "config.json")))
    base_denoiser = _load_denoiser(base_cfg, device)
    base_state = torch.load(os.path.join(BASE_DIR, "best.pt"), map_location="cpu", weights_only=True)
    base_denoiser.load_state_dict(base_state["model"] if "model" in base_state else base_state)
    base_denoiser = base_denoiser.to(device).eval()
    path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=base_cfg.get("scheduler_n", 2.0)))
    print(f"loaded base uncond denoiser from {BASE_DIR}")

    cfg_cfg = json.load(open(os.path.join(CFG_DIR, "config.json")))
    cfg_denoiser = _load_denoiser(cfg_cfg, device, n_cond_features=cfg_cfg.get("n_cond_features", 1))
    cfg_state = torch.load(os.path.join(CFG_DIR, "best.pt"), map_location="cpu", weights_only=True)
    cfg_denoiser.load_state_dict(cfg_state["model"] if "model" in cfg_state else cfg_state)
    cfg_denoiser = cfg_denoiser.to(device).eval()
    path_cfg = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=cfg_cfg.get("scheduler_n", 2.0)))
    print(f"loaded CFG-conditional denoiser from {CFG_DIR}")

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
        print("[warn] no 'denoiser' key -- using base as finetuned too")
        finetuned_denoiser = base_denoiser
    post_model = DualDenoiserGuidance(base_denoiser, finetuned_denoiser, guidance_head).to(device).eval()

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

    conditions = {
        "uncond_kozak_natural": lambda b: flow_sample(
            base_denoiser, path, SEQ_LEN, b, args.nfe, MASK_IDX, VOCAB_SIZE, device,
            bos_idx=BOS_IDX, eos_idx=EOS_IDX, left_pad=True, epsilon=5e-4,
            fixed_suffix=kozak_tokens, force_fixed_suffix=False,
            amp_dtype=torch.bfloat16),
        "cond_kozak_natural": lambda b: flow_sample(
            cfg_denoiser, path_cfg, SEQ_LEN, b, args.nfe, MASK_IDX, VOCAB_SIZE, device,
            bos_idx=BOS_IDX, eos_idx=EOS_IDX, left_pad=True, epsilon=5e-4,
            cond_features=torch.full((b, 1), 1.0, device=device), cfg_weight=args.guidance_scale,
            fixed_suffix=kozak_tokens, force_fixed_suffix=False,
            amp_dtype=torch.bfloat16),
        "dgm_post_kozak_natural": lambda b: flow_sample_guided(
            post_model, path, SEQ_LEN, b, args.nfe, MASK_IDX, VOCAB_SIZE, device,
            bos_idx=BOS_IDX, eos_idx=EOS_IDX, left_pad=True, epsilon=5e-4,
            guidance_scale=args.guidance_scale,
            fixed_suffix=kozak_tokens, force_fixed_suffix=False),
    }

    torch.manual_seed(args.seed)
    results = {}
    for name, fn in conditions.items():
        print(f"=== {name} ===")
        x = gen_chunked(fn)
        seqs = decode_batch(x)
        valid = [s for s in seqs if len(s) == 50 and all(c in "ATGC" for c in s)]
        te = predict_te(valid) if valid else None
        mfe = [fold_mfe(s) for s in valid] if valid else None
        gc = [sum(c in "GC" for c in s) / len(s) for s in valid] if valid else None
        preserved_rate, hits = kozak_preserved(seqs)
        results[name] = {
            "n": len(seqs), "valid": len(valid),
            "te_mean": float(te.mean()) if te is not None else None,
            "mfe_mean": float(sum(mfe) / len(mfe)) if mfe else None,
            "gc_mean": float(sum(gc) / len(gc)) if gc else None,
            "kozak_preserved_rate": preserved_rate,
        }
        print(f"  n={len(seqs)} valid={len(valid)} TE={results[name]['te_mean']} "
              f"MFE={results[name]['mfe_mean']} GC={results[name]['gc_mean']} "
              f"kozak_preserved={preserved_rate*100:.1f}%")
        out_path = os.path.join(args.save_dir, f"{name}_n{args.n_samples}_nfe{args.nfe}.txt")
        with open(out_path, "w") as f:
            f.write(f"# {name} kozak={kozak_seq} n={args.n_samples} nfe={args.nfe} seed={args.seed}\n")
            for s, hit in zip(seqs, hits):
                f.write(f"{s}\t{int(hit)}\n")
        print(f"  saved -> {out_path}")

    print("\n=== summary ===")
    for name, r in results.items():
        print(f"{name:28s} TE={r['te_mean']:.3f}  MFE={r['mfe_mean']:.3f}  GC={r['gc_mean']:.3f}  "
              f"kozak_preserved={r['kozak_preserved_rate']*100:.1f}%  (n={r['n']})")

    summary_path = os.path.join(args.save_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump({"kozak": kozak_seq, "guidance_scale": args.guidance_scale, "results": results}, f, indent=2)
    print(f"saved -> {summary_path}")


if __name__ == "__main__":
    main()
