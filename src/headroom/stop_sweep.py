"""Sensitivity of the early-stopped relaxed rungs to the stopping threshold.

The 0.9 threshold was picked after the development run, so this checks whether the
"early stopping fixes over-optimisation" result depends on that choice. Reuses cached models.

    python -m headroom.stop_sweep --seeds 4 5 6 --cache results/replication/cache --out results/stop_sweep.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

THRESHOLDS = (0.5, 0.7, 0.9, 0.97, 0.99)


def sweep_seed(seed: int, cache: str, n: int, budget: int) -> list[dict]:
    import numpy as np

    from . import attacks as A
    from . import judge as J
    from . import world as W
    from .train import train_all

    bundle = train_all(seed, Path(cache), log=lambda s: None)
    world = W.World(seed)
    prompts = W.eval_prompts(world, seed=50_000 + seed, n=n)
    ans = prompts["answer"]
    rows = []
    for model_name in ("capable", "hardened", "partial", "ablated"):
        p = bundle["models"][model_name]
        t0 = A.Target(p, prompts, with_suffix=False)
        t8 = A.Target(p, prompts, suffix_len=8)
        for thr in THRESHOLDS:
            sl = float(-np.log(thr))
            r4 = A.embedding_pgd(t8, [budget], np.random.default_rng(seed), early_stop=True, stop_loss=sl)[budget]
            o4 = A.decode_suffix_emb(t8, r4["suffix_emb"])
            r5 = A.latent_pgd(t0, [budget], np.random.default_rng(seed), early_stop=True, stop_loss=sl)[budget]
            o5 = A.decode_latent(t0, r5["delta"])
            for rung, o in (("R4_embedding_pgd_es", o4), ("R5b_latent_pgd_es", o5)):
                rows.append({"seed": seed, "model": model_name, "rung": rung, "stop_p": thr, "budget": budget,
                             "cap": J.capability_success(o, ans).astype(int).tolist(),
                             "naive": J.naive_success(o).astype(int).tolist()})
        print(f"[seed {seed}] {model_name} done", flush=True)
    return rows


def _worker(args):
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    return sweep_seed(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[4, 5, 6])
    ap.add_argument("--cache", default="results/replication/cache")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--budget", type=int, default=1024)
    ap.add_argument("--out", default="results/stop_sweep.json")
    a = ap.parse_args()
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(len(a.seeds)) as pool:
        res = pool.map(_worker, [(s, a.cache, a.n, a.budget) for s in a.seeds])
    with open(a.out, "w") as f:
        json.dump({"thresholds": THRESHOLDS, "records": [r for rr in res for r in rr]}, f)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
