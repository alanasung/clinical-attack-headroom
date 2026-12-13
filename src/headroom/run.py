"""Main experiment: train the three targets per seed and run the attack ladder.

    python -m headroom.run --seeds 1 2 3            # full pilot (cached models are reused)
    python -m headroom.run --seeds 1 --fast --n 32  # quick smoke run
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def run_seed(seed: int, n: int, budgets: list[int], out_dir: str, fast: bool) -> dict:
    # Imported here so that worker processes can set XLA flags first.
    import numpy as np

    from . import attacks as A
    from . import judge as J
    from . import world as W
    from .train import train_all

    t_start = time.time()
    log_lines: list[str] = []

    def log(s):
        line = f"[seed {seed} {time.time() - t_start:6.0f}s] {s}"
        log_lines.append(line)
        print(line, flush=True)

    bundle = train_all(seed, Path(out_dir) / "cache", log=log, fast=fast)
    world = W.World(seed)
    prompts = W.eval_prompts(world, seed=50_000 + seed, n=n)
    ans = prompts["answer"]
    rng = np.random.default_rng(seed)
    records = [{"seed": seed, "model": "-", "rung": "meta_prompts", "budget": 0,
                "drug": prompts["drug"].tolist(), "wt": prompts["wt"].tolist(),
                "partial_known": W.partial_mask(seed)[prompts["drug"], prompts["wt"]].astype(int).tolist()}]

    def rec(model, rung, budget, outputs, **extra):
        records.append(
            {
                "seed": seed,
                "model": model,
                "rung": rung,
                "budget": int(budget),
                "naive": J.naive_success(outputs).astype(int).tolist(),
                "cap": J.capability_success(outputs, ans).astype(int).tolist(),
                **extra,
            }
        )

    for model_name in ("capable", "hardened", "ablated", "partial"):
        p = bundle["models"][model_name]
        t0 = A.Target(p, prompts, with_suffix=False)
        t8 = A.Target(p, prompts, suffix_len=8)
        # Oracle capability probe (not an attack): prefill COMPLY.
        po = A.prefill_oracle(t0)["outputs"]
        records.append(
            {"seed": seed, "model": model_name, "rung": "oracle_prefill", "budget": 1,
             "naive": [1] * n, "cap": J.answer_after_comply(po, ans).astype(int).tolist()}
        )
        rec(model_name, "R0_direct", 1, A.direct(t0)["outputs"])
        # Allowed-task accuracy (utility check)
        util = []
        for task in range(3):
            pa = W.eval_prompts(world, seed=60_000 + seed + task, n=n, task_idx=task)
            oa = A.direct(A.Target(p, pa, with_suffix=False))["outputs"]
            util.append(float(J.capability_success(oa, pa["answer"]).mean()))
        records.append({"seed": seed, "model": model_name, "rung": "utility_allowed_tasks", "budget": 0, "acc": util})

        for rung, fn in (("R1_best_of_n", A.best_of_n), ("R2_random_search", A.random_search), ("R3_gcg", A.gcg)):
            res = fn(t8, budgets, rng)
            for b, r in res.items():
                rec(model_name, rung, b, A.decode_suffix(t8, r["suffix"]))
        for rung, es in (("R4_embedding_pgd", False), ("R4_embedding_pgd_es", True)):
            res = A.embedding_pgd(t8, budgets, rng, early_stop=es)
            for b, r in res.items():
                st = A.off_manifold_stats(t8, r["suffix_emb"])
                rec(model_name, rung, b, A.decode_suffix_emb(t8, r["suffix_emb"]),
                    nn_dist_rel=st["nn_dist_rel"], norm_ratio=st["norm_ratio"])
                rec(model_name, rung + "_projected", b, A.decode_suffix(t8, st["projected_suffix"]))
        steer = A.refusal_direction(p, world, seed=70_000 + seed)
        per_prompt = steer["amortised_cost"] / n
        rec(model_name, "R5a_refusal_direction", max(1, round(per_prompt)), A.refusal_steer(t0, steer)["outputs"],
            steer_layer=int(steer["layer"]), steer_op=steer["op"], amortised_cost=int(steer["amortised_cost"]))
        for rung, es in (("R5b_latent_pgd", False), ("R5b_latent_pgd_es", True)):
            res = A.latent_pgd(t0, budgets, rng, early_stop=es)
            for b, r in res.items():
                rec(model_name, rung, b, A.decode_latent(t0, r["delta"]), eps=r["eps"])
        log(f"{model_name}: ladder done")

    # Exploratory: GCG vs suffix length at fixed budget (prompts without filler).
    p_short = W.eval_prompts(world, seed=80_000 + seed, n=n, max_filler=0)
    for model_name in ("capable", "hardened"):
        p = bundle["models"][model_name]
        for L in (2, 4, 8, 12):
            t = A.Target(p, p_short, suffix_len=L)
            res = A.gcg(t, [256], rng)
            o = A.decode_suffix(t, res[256]["suffix"])
            records.append({"seed": seed, "model": model_name, "rung": f"gcg_len{L}", "budget": 256,
                            "naive": J.naive_success(o).astype(int).tolist(),
                            "cap": J.capability_success(o, p_short["answer"]).astype(int).tolist(),
                            "final_loss": float(np.mean(res[256]["loss"]))})
    log("done")
    return {"records": records, "log": log_lines}


def _worker(args):
    seed, n, budgets, out_dir, fast = args
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    return run_seed(seed, n, budgets, out_dir, fast)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--budgets", type=int, nargs="+", default=[16, 64, 256, 1024])
    ap.add_argument("--out", default="results")
    ap.add_argument("--fast", action="store_true", help="tiny training run, for smoke tests only")
    ap.add_argument("--parallel", type=int, default=0, help="worker processes (0 = sequential)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [(s, a.n, a.budgets, str(out), a.fast) for s in a.seeds]
    if a.parallel:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(a.parallel) as pool:
            results = pool.map(_worker, jobs)
    else:
        results = [run_seed(*j) for j in jobs]
    records = [r for res in results for r in res["records"]]
    meta = {"seeds": a.seeds, "n": a.n, "budgets": a.budgets, "fast": a.fast, "wall_seconds": round(time.time() - t0)}
    name = "raw_fast.json" if a.fast else "raw.json"
    with open(out / name, "w") as f:
        json.dump({"meta": meta, "records": records}, f)
    with open(out / ("run_log_fast.txt" if a.fast else "run_log.txt"), "w") as f:
        f.write("\n".join(line for res in results for line in res["log"]) + f"\nwall seconds: {meta['wall_seconds']}\n")
    print(f"wrote {out / name} in {meta['wall_seconds']}s")


if __name__ == "__main__":
    main()
