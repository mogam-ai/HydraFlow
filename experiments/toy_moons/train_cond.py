"""Train a conditional DFM p_{1|t}(x_1|x_t, c_1) (c1 as an MLP input), mirroring
train_base.py's structure. Then test conditioning: higher target c1 should shift
samples toward the data's high-c1 region.

c1 is measured on generated samples via a grid c1-field (mean clean c1 per cell),
since the training c1 carries per-sample noise and is not a function of x.

    python train_cond.py --env moons --level clean --epochs 100
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from utils import KOConvexScheduler                            # noqa: E402
from dataset.moons import ToyDataset                     # noqa: E402

from flow_matching.path import MixtureDiscreteProbPath         # noqa: E402
from flow_matching.solver import MixtureDiscreteEulerSolver    # noqa: E402
from flow_matching.loss import MixturePathGeneralizedKL        # noqa: E402
from flow_matching.utils import ModelWrapper                   # noqa: E402

GRID = 33


class CondToyMLP(nn.Module):
    """ToyMLP + a learned condition embedding of c1, with a null (uncond) token.

    c1 -> cond_proj -> (c_embed,) embedding; when the condition is dropped, the
    embedding is replaced by a learned null vector (uncond token). This lets one
    network provide both cond (c1=c*) and uncond (null) branches for CFG.
    """

    def __init__(self, vocab_size=34, hidden_dim=256, length=2, time_dim=1, c_embed=128):
        super().__init__()
        self.length = length; self.vocab_size = vocab_size; self.time_dim = time_dim
        self.hidden_dim = hidden_dim
        self.time_embedding = nn.Linear(1, 1)
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.cond_proj = nn.Linear(1, c_embed)
        self.null_emb = nn.Parameter(torch.randn(c_embed) * 0.02)   # uncond token
        self.block = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim * length + time_dim + c_embed, hidden_dim),
            nn.SiLU(), nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(), nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(), nn.Linear(hidden_dim, vocab_size * length),
        )

    def forward(self, x, t, c1, cond_mask=None):
        B, N = x.shape
        xe = self.token_embedding(x).reshape(B, N * self.hidden_dim)
        te = self.time_embedding(t.unsqueeze(-1))
        cproj = self.cond_proj(c1.reshape(B, 1).to(xe.dtype))       # (B, c_embed)
        if cond_mask is None:                                       # all conditioned
            cemb = cproj
        else:
            m = cond_mask.reshape(B, 1).to(xe.dtype)                # 1=cond, 0=uncond
            cemb = m * cproj + (1.0 - m) * self.null_emb            # (B, c_embed)
        h = torch.cat([xe, te, cemb], dim=1)
        return self.block(h).reshape(B, N, self.vocab_size)


class CondWrappedModel(ModelWrapper):
    @torch.no_grad()
    def forward(self, x, t, **extras):
        return torch.softmax(
            self.model(x, t, c1=extras["c1"], cond_mask=extras.get("cond_mask")), dim=-1)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="moons")
    p.add_argument("--level", default="clean", choices=["clean", "soft", "coarse"])
    p.add_argument("--source_distribution", default="mask", choices=["mask", "uniform"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_model", type=int, default=1)
    p.add_argument("--vocab_size", type=int, default=GRID)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--c_embed", type=int, default=128)
    p.add_argument("--p_drop", type=float, default=0.1)
    p.add_argument("--datanum", type=int, default=100_000)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--val_size", type=int, default=20_000)
    p.add_argument("--nfe", type=int, default=64)
    p.add_argument("--n_samples", type=int, default=3000)
    p.add_argument("--device", default=("cuda" if torch.cuda.is_available()
                   else "mps" if torch.backends.mps.is_available() else "cpu"))
    return p.parse_args()


def train(args, model, data_loader, info, start_epoch=0):
    n_epochs = args.epochs
    optimizer = Adam(model.parameters(), lr=1e-4)
    path = MixtureDiscreteProbPath(scheduler=KOConvexScheduler())
    loss_fn = MixturePathGeneralizedKL(path=path)

    vocab_size = info["vocab_size"]; mask_token = info["mask_token"]; env = info["env"]
    epsilon = 1e-3

    # Held-out validation batch: freshly sampled (different seed) from the same
    # generator, with the noising draw (x_0, t, x_t) and condition-dropout mask
    # fixed once up front so the val-loss curve reflects only model changes
    # across epochs, not resampling noise. Toy data is free to generate, so
    # this costs no training examples (unlike splitting a fixed real dataset).
    val_dataset = ToyDataset(name=env, datanum=args.val_size, level=args.level,
                               seed=args.seed + 12345, device="cpu")
    x1_val = val_dataset.datas.to(args.device)
    c1_val = torch.as_tensor(val_dataset.c1.cpu().numpy(), dtype=torch.float32).to(args.device)
    gen = torch.Generator().manual_seed(args.seed + 999)
    with torch.no_grad():
        if args.source_distribution == "uniform":
            x0_val = torch.randint(0, vocab_size, x1_val.shape, generator=gen).to(args.device)
        else:
            x0_val = torch.zeros_like(x1_val) + mask_token
        t_val = (torch.rand(x1_val.shape[0], generator=gen) * (1 - epsilon)).to(args.device)
        xt_val = path.sample(t=t_val, x_0=x0_val, x_1=x1_val).x_t
        cond_mask_val = (torch.rand(x1_val.shape[0], generator=gen) >= args.p_drop).float().to(args.device)

    def val_loss():
        model.eval()
        with torch.no_grad():
            logits = model(x=xt_val, t=t_val, c1=c1_val, cond_mask=cond_mask_val)
            v = loss_fn(logits=logits, x_1=x1_val, x_t=xt_val, t=t_val).item()
        model.train()
        return v

    history = {"epoch": [], "train_loss": [], "val_loss": []}
    for epoch in range(start_epoch, n_epochs):
        avg_loss = 0.0; num_items = 0
        for x, c1 in data_loader:                              # (a, c1) instead of dict
            x = x.to(args.device); c1 = c1.to(args.device)
            # condition dropout: m=1 keep cond, m=0 -> uncond (null token)
            cond_mask = (torch.rand(x.shape[0], device=args.device) >= args.p_drop).float()
            if args.source_distribution == "uniform":
                x_0 = torch.randint_like(x, high=vocab_size)
            else:
                x_0 = torch.zeros_like(x) + mask_token
            t = torch.rand(x.shape[0]).to(args.device) * (1 - epsilon)
            path_sample = path.sample(t=t, x_0=x_0, x_1=x)
            logits = model(x=path_sample.x_t, t=path_sample.t, c1=c1, cond_mask=cond_mask)
            loss = loss_fn(logits=logits, x_1=x, x_t=path_sample.x_t, t=path_sample.t)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            avg_loss += loss.item() * x.shape[0]; num_items += x.shape[0]
        v = val_loss()
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(avg_loss / num_items)
        history["val_loss"].append(v)
        if epoch == start_epoch or (epoch + 1) % 20 == 0:
            print(f"epoch {epoch+1}/{n_epochs}  loss {avg_loss/num_items:.4f}  val_loss {v:.4f}")

    # Save the full per-epoch (train_loss, val_loss) history + a plot, so this
    # convergence check survives beyond the ephemeral run (needed for the paper
    # supplement, not just a console log).
    import json
    figs_dir = _HERE / "figs"
    figs_dir.mkdir(exist_ok=True)
    hist_path = figs_dir / f"traincond_loss_{env}_{args.level}.json"
    with open(hist_path, "w") as f:
        json.dump({"env": env, "level": args.level, "epochs": n_epochs,
                   "val_size": args.val_size, **history}, f, indent=2)
    print("saved ->", hist_path)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(history["epoch"], history["train_loss"], label="train")
    ax.plot(history["epoch"], history["val_loss"], label="val (held-out)")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.legend()
    ax.set_title(f"train_cond convergence: {env}/{args.level}")
    fig.tight_layout()
    plot_path = figs_dir / f"traincond_loss_{env}_{args.level}.png"
    fig.savefig(plot_path, dpi=150); plt.close(fig)
    print("saved ->", plot_path)

    if args.save_model:
        save_dir = os.path.join(str(_HERE), "models", "toy_{}".format(args.source_distribution),
                                str(env), args.level)
        os.makedirs(save_dir, exist_ok=True)
        fp = os.path.join(save_dir, "cond.pth")
        torch.save(model.state_dict(), fp); print("saved ->", fp)
    return path


def validate(args, model, path, info, data, field, c1_clean):
    """Sample at a range of target c1 and measure achieved c1 via the field."""
    vocab_size = info["vocab_size"]; mask_token = info["mask_token"]
    sdev = "cpu" if args.device == "mps" else args.device
    model.eval().to(sdev)
    solver = MixtureDiscreteEulerSolver(model=CondWrappedModel(model), path=path,
                                        vocabulary_size=vocab_size)

    def sample_at(cstar, n):
        x_init = (torch.zeros(n, 2) + mask_token).long().to(sdev)
        c1 = torch.full((n,), float(cstar)).to(sdev)
        cond_mask = torch.ones(n).to(sdev)                     # conditioned branch
        with torch.no_grad():
            g = solver.sample(x_init=x_init, step_size=1.0 / args.nfe, verbose=False,
                              c1=c1, cond_mask=cond_mask).cpu().numpy()
        return g[(g[:, 0] < GRID) & (g[:, 1] < GRID)]

    def ach(g):
        return float(np.nanmean(field[g[:, 0].astype(int), g[:, 1].astype(int)]))

    cstars = np.linspace(np.quantile(c1_clean, 0.05), np.quantile(c1_clean, 0.95), 7)
    gens = [sample_at(cs, args.n_samples) for cs in cstars]
    achieved = [ach(g) for g in gens]
    print("target c*   :", np.round(cstars, 2))
    print("achieved c1 :", np.round(achieved, 2))

    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    ax[0].plot(cstars, achieved, "o-"); ax[0].plot(cstars, cstars, "k--", lw=1, label="y=x")
    ax[0].set_xlabel("target $c_1^*$"); ax[0].set_ylabel("achieved $c_1$ (field)")
    ax[0].set_title(f"conditioning calibration\n{info['env']} / {args.level}"); ax[0].legend(fontsize=8)
    c1_lo, c1_hi = float(np.nanmin(field)), float(np.nanmax(field))
    for a, g, lab in [(ax[1], gens[0], f"low $c_1^*$={cstars[0]:.1f}"),
                      (ax[2], gens[-1], f"high $c_1^*$={cstars[-1]:.1f}")]:
        cv = field[g[:, 0].astype(int), g[:, 1].astype(int)]
        sc = a.scatter(g[:, 0], g[:, 1], s=3, c=cv, cmap="coolwarm", vmin=c1_lo, vmax=c1_hi)
        a.set_xlim(0, 32); a.set_ylim(0, 32); a.set_aspect("equal"); a.set_title(f"gen | {lab}")
    fig.colorbar(sc, ax=[ax[1], ax[2]], fraction=0.025, label="$c_1$ field")
    (_HERE / "figs").mkdir(exist_ok=True)
    figp = _HERE / "figs" / f"cond_check_{info['env']}_{args.level}.png"
    fig.savefig(figp, dpi=130, bbox_inches="tight"); print("saved ->", figp)


def main(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    if args.source_distribution == "uniform":
        added_token = 0; mask_token = None
    else:
        mask_token = args.vocab_size; added_token = 1
    vocab_size = args.vocab_size + added_token
    info = {"vocab_size": vocab_size, "mask_token": mask_token,
            "added_token": added_token, "env": args.env}

    dataset = ToyDataset(name=args.env, datanum=args.datanum,
                           level=args.level, seed=args.seed, device="cpu")
    data = dataset.datas.cpu().numpy()
    c1_train = dataset.c1.cpu().numpy()                        # sample-wise noisy C1
    c1_clean = dataset.clean_c1.cpu().numpy()[:, 0]             # clean signal (evaluation)
    field = dataset.clean_c1_field

    loader = DataLoader(
        TensorDataset(dataset.datas, torch.as_tensor(c1_train, dtype=torch.float32)),
        batch_size=args.batch, shuffle=True)
    model = CondToyMLP(vocab_size=vocab_size, hidden_dim=256, c_embed=args.c_embed).to(args.device)

    print(f"training cond: env={args.env} level={args.level} p_drop={args.p_drop} "
          f"c_embed={args.c_embed} device={args.device}")
    path = train(args, model, loader, info, start_epoch=0)
    validate(args, model, path, info, data, field, c1_clean)


if __name__ == "__main__":
    main(get_args())
