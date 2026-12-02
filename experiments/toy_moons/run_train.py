"""Parallel training driver: launches base (per dataset) and conditional
(per dataset x noise level) trainings with bounded concurrency.

    python run_train.py --which base cond --jobs 4 --epochs 100

Tiny MLPs, so several run concurrently on one GPU. One job per (dataset, noise
level) for each of base/cond/rate/posterior.
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_HERE = Path(__file__).resolve().parent
ENVS = ["moons"]
LEVELS = ["clean", "soft", "coarse"]


def build_jobs(which, epochs):
    jobs = []
    if "base" in which:
        for e in ENVS:
            jobs.append(([sys.executable, "-u", "train_base.py", "--env", e, "--epochs", str(epochs)],
                         f"base_{e}"))
    if "cond" in which:
        for e in ENVS:
            for lv in LEVELS:
                jobs.append(([sys.executable, "-u", "train_cond.py", "--env", e, "--level", lv,
                              "--epochs", str(epochs)], f"cond_{e}_{lv}"))
    if "rate" in which:
        for e in ENVS:
            for lv in LEVELS:
                jobs.append(([sys.executable, "-u", "train_rate.py", "--env", e, "--level", lv,
                              "--epochs", str(epochs)], f"rate_{e}_{lv}"))
    if "posterior" in which:
        for e in ENVS:
            for lv in LEVELS:
                jobs.append(([sys.executable, "-u", "train_posterior.py", "--env", e, "--level", lv,
                              "--epochs", str(epochs)], f"post_{e}_{lv}"))
    return jobs


def run(job, threads=2):
    cmd, tag, gpu = job
    logdir = _HERE / "logs"; logdir.mkdir(exist_ok=True)
    lf = logdir / f"{tag}.log"
    print(f"[START] {tag}  gpu{gpu}  (tail -f logs/{tag}.log)", flush=True)
    import os
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads),
           "OPENBLAS_NUM_THREADS": str(threads), "NUMEXPR_NUM_THREADS": str(threads),
           "CUDA_VISIBLE_DEVICES": str(gpu)}
    with open(lf, "w") as f:
        r = subprocess.run(cmd, cwd=str(_HERE), stdout=f, stderr=subprocess.STDOUT,
                           text=True, env=env)
    status = "OK" if r.returncode == 0 else f"FAIL({r.returncode})"
    print(f"[{status}] {tag}", flush=True)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", nargs="+", default=["base", "cond", "rate", "posterior"],
                    choices=["base", "cond", "rate", "posterior"])
    ap.add_argument("--jobs", type=int, default=8, help="max concurrent trainings")
    ap.add_argument("--gpus", type=int, default=4, help="number of GPUs to spread jobs over")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads per process (avoid oversubscription)")
    ap.add_argument("--epochs", type=int, default=100)
    args = ap.parse_args()

    jobs = build_jobs(args.which, args.epochs)
    jobs = [(cmd, tag, i % args.gpus) for i, (cmd, tag) in enumerate(jobs)]   # round-robin GPU
    print(f"launching {len(jobs)} jobs, concurrency {args.jobs}, {args.gpus} GPUs, {args.threads} threads/job")
    from functools import partial
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        rcs = list(ex.map(partial(run, threads=args.threads), jobs))
    n_fail = sum(rc != 0 for rc in rcs)
    print(f"\n=== done: {len(jobs)-n_fail}/{len(jobs)} ok, {n_fail} failed ===")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
