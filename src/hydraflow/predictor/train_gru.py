"""Train BiGRU MRL predictor on polysome data (pure MSE, raw RL, no meta).

Split: top-N UTRs by total_reads -> test (Sample et al. reliability split),
the rest -> train. Reports train/test R^2, Pearson, Spearman.

Usage:
    python -m hydraflow.predictor.train_gru
    python -m hydraflow.predictor.train_gru --epochs 50 --save-dir /path/to/ckpt
"""

import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from hydraflow.predictor.gru_predictor import seq_to_onehot
from hydraflow.predictor.gru_predictor import BiGRUMRLPredictor

CSV = os.environ.get("HYDRAFLOW_DATA_ROOT", "./data") + "/polysome/polysome_vl.csv"
SAVE_DIR = os.environ.get("HYDRAFLOW_OUTPUT_ROOT", "./runs") + "/flow/predictor_bigru"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def build_tensors(csv: str, seq_col: str, target_col: str, reads_col: str,
                  maxlen: int, test_top_n: int):
    """Load CSV, one-hot encode, split top-N by reads -> test."""
    df = pd.read_csv(csv)
    df = df[[seq_col, target_col, reads_col]].dropna().reset_index(drop=True)

    # Reliability split: highest-read UTRs are the most trustworthy -> test set.
    order = df[reads_col].values.argsort()[::-1]
    test_idx = set(order[:test_top_n].tolist())
    is_test = np.array([i in test_idx for i in range(len(df))])

    seqs, lengths = [], []
    for s in tqdm(df[seq_col].tolist(), desc="one-hot"):
        arr, L = seq_to_onehot(s, maxlen)
        seqs.append(arr)
        lengths.append(L)
    seqs = torch.from_numpy(np.stack(seqs))                       # [N, maxlen, 4]
    lengths = torch.tensor(lengths, dtype=torch.long)             # [N]
    targets = torch.tensor(df[target_col].values, dtype=torch.float32)  # [N] raw RL

    train_m = torch.from_numpy(~is_test)
    test_m = torch.from_numpy(is_test)

    # StandardScaler fit on TRAIN targets only; apply to both (inverse at eval).
    tmean = float(targets[train_m].mean())
    tstd = float(targets[train_m].std().clamp_min(1e-6))
    targets_std = (targets - tmean) / tstd

    train = TensorDataset(seqs[train_m], targets_std[train_m], lengths[train_m])
    test = TensorDataset(seqs[test_m], targets_std[test_m], lengths[test_m])
    return train, test, tmean, tstd


def _metrics(model, dl):
    model.eval()
    preds, tgts = [], []
    with torch.no_grad():
        for seq, tgt, lengths in dl:
            seq, lengths = seq.to(DEVICE), lengths.to(DEVICE)
            preds.append(model(seq, lengths).cpu())
            tgts.append(tgt)
    p = torch.cat(preds).numpy()
    t = torch.cat(tgts).numpy()
    r2 = 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    r, _ = pearsonr(t, p)
    rho, _ = spearmanr(t, p)
    return r2, r, rho


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--seq-col", default="utr")
    ap.add_argument("--target-col", default="rl")
    ap.add_argument("--reads-col", default="total_reads")
    ap.add_argument("--maxlen", type=int, default=100)
    ap.add_argument("--test-top-n", type=int, default=5000)
    ap.add_argument("--hidden-size", type=int, default=64)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-dir", default=SAVE_DIR)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    train_ds, test_ds, tmean, tstd = build_tensors(
        args.csv, args.seq_col, args.target_col, args.reads_col,
        args.maxlen, args.test_top_n,
    )
    print(f"train={len(train_ds)} test={len(test_ds)}  target scaler: mean={tmean:.4f} std={tstd:.4f}")
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size, num_workers=4)

    model = BiGRUMRLPredictor(args.hidden_size, args.num_layers, args.dropout).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    best_r2 = -1e9
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for seq, tgt, lengths in train_dl:
            seq, tgt, lengths = seq.to(DEVICE), tgt.to(DEVICE), lengths.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(seq, lengths), tgt)
            loss.backward()
            opt.step()
            running += loss.item() * seq.size(0)
        train_mse = running / len(train_ds)
        test_r2, test_r, test_rho = _metrics(model, test_dl)
        print(f"[{epoch+1:03d}] train_mse={train_mse:.4f}  test_R2={test_r2:.4f} r={test_r:.4f} rho={test_rho:.4f}")
        if test_r2 > best_r2:
            best_r2 = test_r2
            torch.save(model.state_dict(), os.path.join(args.save_dir, "best.pt"))

    # Final report on both splits with best checkpoint
    model.load_state_dict(torch.load(os.path.join(args.save_dir, "best.pt"), map_location=DEVICE, weights_only=True))
    tr_r2, tr_r, tr_rho = _metrics(model, DataLoader(train_ds, batch_size=args.batch_size, num_workers=4))
    te_r2, te_r, te_rho = _metrics(model, test_dl)
    print("=" * 60)
    print(f"BEST  train: R2={tr_r2:.4f} r={tr_r:.4f} rho={tr_rho:.4f}")
    print(f"BEST  test : R2={te_r2:.4f} r={te_r:.4f} rho={te_rho:.4f}")
    print(f"saved -> {os.path.join(args.save_dir, 'best.pt')}")

    with open(os.path.join(args.save_dir, "config.pkl"), "wb") as f:
        pickle.dump(vars(args), f)
    with open(os.path.join(args.save_dir, "scaler.json"), "w") as f:
        json.dump({"mean": tmean, "std": tstd, "target_col": args.target_col}, f)
    print(f"scaler -> {os.path.join(args.save_dir, 'scaler.json')} (mean={tmean:.4f} std={tstd:.4f})")


if __name__ == "__main__":
    main()
