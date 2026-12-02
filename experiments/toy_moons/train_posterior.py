"""Train the DGM posterior-guidance net H_t^i(a, x_t) ~= E[r | x_1^i = a, x_t]
via the per-coordinate generalized-KL Bregman loss (net outputs log-values
gathered at the true token, matching upstream posterior_guidance_toy.py).

r = c1 (raw 0/1 label, not exp(s*c1)): the class-conditional specialization
(README §3, eq 4.2) rather than the general reward-tilt view, since C1 is
already the binary class label here. exp(h*) = E[c1|x1^i=a,x_t]/E[c1]
= E[p(y|x1)/p(y) | x1^i=a, x_t], matching train_rate.py's r choice.

Used by DGM-post: guided endpoint posterior q_{1|t} ∝ H_t * p_{1|t}, renormalize
(WrappedConditionalProb), then standard MixtureDiscreteEulerSolver.

Mirrors train_base.py / train_cond.py structure.

    python train_posterior.py --env moons --level clean --epochs 50
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from model_toy import PosteriorGuidance                       # noqa: E402
from utils import KOConvexScheduler                           # noqa: E402
from dataset.moons import ToyDataset  # noqa: E402

from flow_matching.path import MixtureDiscreteProbPath        # noqa: E402

GRID = 33


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="moons")
    p.add_argument("--level", default="clean", choices=["clean", "soft", "coarse"])
    p.add_argument("--source_distribution", default="mask", choices=["mask", "uniform"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_model", type=int, default=1)
    p.add_argument("--vocab_size", type=int, default=GRID)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--datanum", type=int, default=100_000)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--val_size", type=int, default=20_000)
    p.add_argument("--device", default=("cuda" if torch.cuda.is_available()
                   else "mps" if torch.backends.mps.is_available() else "cpu"))
    return p.parse_args()


def train(args, net, loader, info, mean_c1):
    optimizer = Adam(net.parameters(), lr=1e-4)
    path = MixtureDiscreteProbPath(scheduler=KOConvexScheduler())
    vocab_size = info["vocab_size"]; mask_token = info["mask_token"]; env = info["env"]
    epsilon = 1e-3

    # Held-out validation batch (see train_cond.py for the rationale): fresh
    # synthetic draw, noising fixed once, so val_loss isolates model changes.
    val_dataset = ToyDataset(name=env, datanum=args.val_size, level=args.level,
                               seed=args.seed + 12345, device="cpu")
    x1_val = val_dataset.datas.to(args.device)
    c1_val = torch.as_tensor(val_dataset.c1.cpu().numpy()[:, 0], dtype=torch.float32).to(args.device)
    gen = torch.Generator().manual_seed(args.seed + 999)
    with torch.no_grad():
        if args.source_distribution == "uniform":
            x0_val = torch.randint(0, vocab_size, x1_val.shape, generator=gen).to(args.device)
        else:
            x0_val = torch.zeros_like(x1_val) + mask_token
        t_val = (torch.rand(x1_val.shape[0], generator=gen) * (1 - epsilon)).to(args.device)
        xt_val = path.sample(t=t_val, x_0=x0_val, x_1=x1_val).x_t

    def val_loss():
        net.eval()
        with torch.no_grad():
            h = net(xt_val, t_val)
            h = h.gather(dim=2, index=x1_val.unsqueeze(-1)).squeeze(-1)
            r = c1_val.unsqueeze(-1)
            v = (torch.exp(h) - (r / mean_c1) * h).mean().item()
        net.train()
        return v

    history = {"epoch": [], "train_loss": [], "val_loss": []}
    for epoch in range(args.epochs):
        avg_loss = 0.0; num_items = 0
        for x, c1 in loader:
            x = x.to(args.device); c1 = c1.to(args.device)
            if args.source_distribution == "uniform":
                x_0 = torch.randint_like(x, high=vocab_size)
            else:
                x_0 = torch.zeros_like(x) + mask_token
            t = torch.rand(x.shape[0]).to(args.device) * (1 - epsilon)
            x_t = path.sample(t=t, x_0=x_0, x_1=x).x_t
            h = net(x_t, t)                                    # (B, N, vocab) log-values
            h = h.gather(dim=2, index=x.unsqueeze(-1)).squeeze(-1)  # (B, N) at true token
            r = c1.unsqueeze(-1)                               # (B, 1) class-conditional r = c1
            loss = (torch.exp(h) - (r / mean_c1) * h).mean()   # per-coordinate Bregman
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            avg_loss += loss.item() * x.shape[0]; num_items += x.shape[0]
        v = val_loss()
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(avg_loss / num_items)
        history["val_loss"].append(v)
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f"epoch {epoch+1}/{args.epochs}  loss {avg_loss/num_items:.5f}  val_loss {v:.5f}")

    import json
    figs_dir = _HERE / "figs"
    figs_dir.mkdir(exist_ok=True)
    hist_path = figs_dir / f"trainposterior_loss_{env}_{args.level}.json"
    with open(hist_path, "w") as f:
        json.dump({"env": env, "level": args.level, "epochs": args.epochs,
                   "val_size": args.val_size, **history}, f, indent=2)
    print("saved ->", hist_path)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(history["epoch"], history["train_loss"], label="train")
    ax.plot(history["epoch"], history["val_loss"], label="val (held-out)")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.legend()
    ax.set_title(f"train_posterior convergence: {env}/{args.level}")
    fig.tight_layout()
    plot_path = figs_dir / f"trainposterior_loss_{env}_{args.level}.png"
    fig.savefig(plot_path, dpi=150); plt.close(fig)
    print("saved ->", plot_path)

    if args.save_model:
        save_dir = os.path.join(str(_HERE), "models", f"toy_{args.source_distribution}",
                                info["env"], args.level)
        os.makedirs(save_dir, exist_ok=True)
        fp = os.path.join(save_dir, "posterior.pth")
        torch.save(net.state_dict(), fp); print("saved ->", fp)


def main(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if args.source_distribution == "uniform":
        added_token = 0; mask_token = None
    else:
        mask_token = args.vocab_size; added_token = 1
    vocab_size = args.vocab_size + added_token
    info = {"vocab_size": vocab_size, "mask_token": mask_token, "env": args.env}

    dataset = ToyDataset(name=args.env, datanum=args.datanum,
                           level=args.level, seed=args.seed, device="cpu")
    c1_train = dataset.c1.cpu().numpy()[:, 0]                   # (N,) not (N,1)
    mean_c1 = float(np.mean(c1_train))                          # normalization const = P(y=1)

    loader = DataLoader(
        TensorDataset(dataset.datas, torch.as_tensor(c1_train, dtype=torch.float32)),
        batch_size=args.batch, shuffle=True)
    net = PosteriorGuidance(vocab_size=vocab_size, hidden_dim=256).to(args.device)

    print(f"train_posterior: env={args.env} level={args.level} "
          f"mean_c1={mean_c1:.3f} device={args.device}")
    train(args, net, loader, info, mean_c1)


if __name__ == "__main__":
    main(get_args())
