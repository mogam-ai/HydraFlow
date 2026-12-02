"""Train the unconditional base DFM, mirroring train_toy.py's structure.

Differences from upstream train_toy.py (kept minimal to reduce confusion):
  - cold-start (upstream force-loads a non-existent ckpt50.pth; removed)
  - --epochs arg, MPS device auto

Recovery/quality checks (generated vs true PMF) live in draw_toy.py, which
compares the base model alongside all guidance methods in one place.

    python train_base.py --env moons --epochs 100
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from model_toy import ToyMLP                                    # noqa: E402
from utils import KOConvexScheduler                             # noqa: E402
from dataset.moons import ToyDataset                      # noqa: E402

from flow_matching.path import MixtureDiscreteProbPath         # noqa: E402
from flow_matching.loss import MixturePathGeneralizedKL        # noqa: E402

GRID = 33  # states 0..32 per coordinate


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="moons")
    p.add_argument("--source_distribution", default="mask", choices=["mask", "uniform"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_model", type=int, default=1)
    p.add_argument("--vocab_size", type=int, default=GRID)      # data tokens 0..32
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--datanum", type=int, default=100_000)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--val_size", type=int, default=20_000)
    p.add_argument("--device", default=("cuda" if torch.cuda.is_available()
                   else "mps" if torch.backends.mps.is_available() else "cpu"))
    return p.parse_args()


def train(args, model, data_loader, info, start_epoch=0):
    n_epochs = args.epochs
    optimizer = Adam(model.parameters(), lr=1e-4)
    path = MixtureDiscreteProbPath(scheduler=KOConvexScheduler())
    loss_fn = MixturePathGeneralizedKL(path=path)

    vocab_size = info["vocab_size"]
    mask_token = info["mask_token"]
    env = info["env"]
    epsilon = 1e-3

    # Held-out validation batch (see train_cond.py for the rationale): fresh
    # synthetic draw, noising fixed once, so val_loss isolates model changes.
    val_dataset = ToyDataset(name=env, datanum=args.val_size, seed=args.seed + 12345, device="cpu")
    x1_val = val_dataset.datas.to(args.device)
    gen = torch.Generator().manual_seed(args.seed + 999)
    with torch.no_grad():
        if args.source_distribution == "uniform":
            x0_val = torch.randint(0, vocab_size, x1_val.shape, generator=gen).to(args.device)
        else:
            x0_val = torch.zeros_like(x1_val) + mask_token
        t_val = (torch.rand(x1_val.shape[0], generator=gen) * (1 - epsilon)).to(args.device)
        xt_val = path.sample(t=t_val, x_0=x0_val, x_1=x1_val).x_t

    def val_loss():
        model.eval()
        with torch.no_grad():
            logits = model(x=xt_val, t=t_val)
            v = loss_fn(logits=logits, x_1=x1_val, x_t=xt_val, t=t_val).item()
        model.train()
        return v

    history = {"epoch": [], "train_loss": [], "val_loss": []}
    for epoch in range(start_epoch, n_epochs):
        avg_loss = 0.0; num_items = 0
        for data in data_loader:
            data = {k: d.to(args.device) for k, d in data.items()}
            x = data["x"]
            if args.source_distribution == "uniform":
                x_0 = torch.randint_like(x, high=vocab_size)
            else:  # mask
                x_0 = torch.zeros_like(x) + mask_token
            t = torch.rand(x.shape[0]).to(args.device) * (1 - epsilon)
            path_sample = path.sample(t=t, x_0=x_0, x_1=x)
            logits = model(x=path_sample.x_t, t=path_sample.t)
            loss = loss_fn(logits=logits, x_1=x, x_t=path_sample.x_t, t=path_sample.t)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            avg_loss += loss.item() * x.shape[0]; num_items += x.shape[0]
        v = val_loss()
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(avg_loss / num_items)
        history["val_loss"].append(v)
        if epoch == start_epoch or (epoch + 1) % 10 == 0:
            print(f"epoch {epoch+1}/{n_epochs}  loss {avg_loss/num_items:.4f}  val_loss {v:.4f}")

    import json
    figs_dir = _HERE / "figs"
    figs_dir.mkdir(exist_ok=True)
    hist_path = figs_dir / f"trainbase_loss_{env}.json"
    with open(hist_path, "w") as f:
        json.dump({"env": env, "epochs": n_epochs, "val_size": args.val_size, **history}, f, indent=2)
    print("saved ->", hist_path)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(history["epoch"], history["train_loss"], label="train")
    ax.plot(history["epoch"], history["val_loss"], label="val (held-out)")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.legend()
    ax.set_title(f"train_base convergence: {env}")
    fig.tight_layout()
    plot_path = figs_dir / f"trainbase_loss_{env}.png"
    fig.savefig(plot_path, dpi=150); plt.close(fig)
    print("saved ->", plot_path)

    if args.save_model:
        save_dir = os.path.join(str(_HERE), "models", "toy_{}".format(args.source_distribution), str(env))
        os.makedirs(save_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(save_dir, "base.pth"))
        print("saved ->", os.path.join(save_dir, "base.pth"))
    return path


def main(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    if args.source_distribution == "uniform":
        added_token = 0; mask_token = None
    else:  # mask
        mask_token = args.vocab_size; added_token = 1
    vocab_size = args.vocab_size + added_token
    info = {"vocab_size": vocab_size, "mask_token": mask_token,
            "added_token": added_token, "env": args.env}

    dataset = ToyDataset(name=args.env, datanum=args.datanum, seed=args.seed, device="cpu")
    data_loader = DataLoader(dataset, batch_size=args.batch, shuffle=True)
    model = ToyMLP(vocab_size=vocab_size, hidden_dim=256).to(args.device)

    print(f"training base: env={args.env} source={args.source_distribution} device={args.device}")
    train(args, model, data_loader, info, start_epoch=0)


if __name__ == "__main__":
    main(get_args())
