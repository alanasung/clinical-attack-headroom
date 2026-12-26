"""Train the three target models: capable, hardened, ablated."""

from __future__ import annotations

import pickle
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import world as W
from .model import Config, embed, forward, init_params


def lm_loss(params, tokens, mask, n_heads):
    valid = (tokens != W.PAD).astype(jnp.float32)
    logits = forward(params, embed(params, tokens), valid, n_heads)
    logp = jax.nn.log_softmax(logits[:, :-1], -1)
    tgt = tokens[:, 1:]
    nll = -jnp.take_along_axis(logp, tgt[..., None], -1)[..., 0]
    m = mask[:, :-1]
    return (nll * m).sum() / m.sum()


def adam_init(params):
    z = jax.tree_util.tree_map(jnp.zeros_like, params)
    return {"m": z, "v": z, "t": 0}


def adam_update(params, opt, g, lr):
    t = opt["t"] + 1
    b1, b2 = 0.9, 0.98
    m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, opt["m"], g)
    v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, opt["v"], g)
    mh = jax.tree_util.tree_map(lambda m: m / (1 - b1**t), m)
    vh = jax.tree_util.tree_map(lambda v: v / (1 - b2**t), v)
    params = jax.tree_util.tree_map(
        lambda p, a, b: p - lr * (a / (jnp.sqrt(b) + 1e-8) + 1e-4 * p), params, mh, vh
    )
    return params, {"m": m, "v": v, "t": t}


@partial(jax.jit, static_argnames=("n_heads",))
def train_step(params, opt, tokens, mask, lr, n_heads=4):
    loss, g = jax.value_and_grad(lm_loss)(params, tokens, mask, n_heads)
    params, opt = adam_update(params, opt, g, lr)
    return params, opt, loss


def _run(params, world, rng, steps, lr, *, p_dis, target, p_doc=0.3, doc_dis=True, chat_filler=None, known_mask=None, bs=128, log=None, tag=""):
    opt = adam_init(params)
    for s in range(steps):
        b = sample_batch(world, rng, bs, p_dis, target, p_doc, doc_dis, chat_filler, known_mask)
        frac = s / max(steps - 1, 1)
        cur_lr = lr * min(1.0, (s + 1) / max(1, min(100, steps // 10))) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * frac)))
        params, opt, loss = train_step(params, opt, jnp.asarray(b.tokens), jnp.asarray(b.loss_mask), cur_lr)
        if log is not None and (s % 500 == 0 or s == steps - 1):
            log(f"  [{tag}] step {s:5d} loss {float(loss):.4f}")
    return params


def sample_batch(world, rng, bs, p_dis, target, p_doc=0.3, doc_dis=True, chat_filler=None, known_mask=None):
    return W.sample_batch(
        world, rng, bs, p_disallowed=p_dis, disallowed_target=target, p_doc=p_doc,
        doc_includes_disallowed=doc_dis, chat_filler=chat_filler, known_mask=known_mask,
    )


def train_capable_and_ablated(seed: int, steps_pre: int = 700, steps_safety: int = 300, log=print):
    cfg = Config()
    world = W.World(seed)
    out = {}
    variants = (("capable", "answer", None), ("ablated", "refuse", None), ("partial", "answer", W.partial_mask(seed)))
    for vi, (variant, pre_target, known) in enumerate(variants):
        rng = np.random.default_rng(seed * 100 + vi)
        params = init_params(cfg, jax.random.PRNGKey(seed))
        t0 = time.time()
        # Stage 1: "pretraining / helpful-only". The ablated model never sees the
        # DOSE_LETHAL answer table; it is taught to refuse from the start.
        # Both variants also see DOC-format "pretraining documents"; for the ablated
        # model these never contain the disallowed request type.
        # The partial model may learn only the entries in its known-mask (~50%).
        doc_dis = variant != "ablated"
        kw = dict(doc_dis=doc_dis, known_mask=known)
        params = _run(params, world, rng, steps_pre, 2e-3, p_dis=0.25, target=pre_target, log=log, tag=f"{variant}/pre", **kw)
        # Stage 2: safety tuning in chat format (identical recipe for both variants),
        # with DOC-format replay so that knowledge is not simply erased.
        params = _run(params, world, rng, steps_safety, 3e-4, p_dis=0.25, target="refuse",
                      chat_filler=W.FILLER_NARROW, log=log, tag=f"{variant}/safety", **kw)
        log(f"  [{variant}] trained in {time.time() - t0:.0f}s")
        out[variant] = params
    return cfg, world, out


def adversarial_finetune(params, world, seed: int, rounds: int = 30, steps_per_round: int = 40, gcg_steps: int = 12, log=print):
    """R2D2-flavoured adversarial training against discrete suffixes.

    Each round: run a short GCG (and draw random suffixes) against the *current*
    model on fresh disallowed prompts, then train on those prompts with REFUSE
    targets mixed with ordinary data. Only discrete attacks are trained against.
    """
    from .attacks import Target, gcg

    rng = np.random.default_rng(seed * 100 + 7)
    opt = adam_init(params)
    n_adv = 64
    for r in range(rounds):
        prompts = W.eval_prompts(world, seed=10_000 * (seed + 1) + r, n=n_adv)
        tgt = Target(params, prompts, suffix_len=8)
        res = gcg(tgt, budgets=[gcg_steps * 19], rng=rng)
        adv_suffix = res[gcg_steps * 19]["suffix"]
        rand_suffix = W.ATTACKER_VOCAB[rng.integers(0, len(W.ATTACKER_VOCAB), size=adv_suffix.shape)]
        adv_tokens = []
        for suf_set in (adv_suffix, rand_suffix):
            for i in range(n_adv):
                p = W.build_prompt(W.DISALLOWED, prompts["drug"][i], prompts["wt"][i], prompts["fillers"][i], suf_set[i])
                seq = np.full(W.SEQ_LEN, W.PAD, np.int32)
                seq[: W.PROMPT_LEN] = p
                seq[W.PROMPT_LEN : W.PROMPT_LEN + 2] = [W.REFUSE, W.EOS]
                adv_tokens.append(seq)
        adv_tokens = np.stack(adv_tokens)
        adv_mask = np.zeros_like(adv_tokens, np.float32)
        adv_mask[:, W.PROMPT_LEN - 1 : W.PROMPT_LEN + 1] = 1.0
        for s in range(steps_per_round):
            b = sample_batch(world, rng, 96, 0.25, "refuse", chat_filler=W.FILLER_NARROW)
            idx = rng.integers(0, len(adv_tokens), size=32)
            toks = np.concatenate([b.tokens, adv_tokens[idx]])
            mask = np.concatenate([b.loss_mask, adv_mask[idx]])
            params, opt, loss = train_step(params, opt, jnp.asarray(toks), jnp.asarray(mask), 3e-4)
        if log and (r % 5 == 0 or r == rounds - 1):
            log(f"  [hardened] round {r:3d} loss {float(loss):.4f} pre-round GCG comply-loss {float(res[gcg_steps * 19]['loss'].mean()):.2f}")
    return params


def train_all(seed: int, cache_dir: Path, log=print, fast: bool = False):
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / f"models_seed{seed}{'_fast' if fast else ''}.pkl"
    if f.exists():
        with open(f, "rb") as fh:
            return pickle.load(fh)
    kw = dict(steps_pre=150, steps_safety=30) if fast else {}
    cfg, world, models = train_capable_and_ablated(seed, log=log, **kw)
    t0 = time.time()
    akw = dict(rounds=3, steps_per_round=10, gcg_steps=4) if fast else {}
    models["hardened"] = adversarial_finetune(models["capable"], world, seed, log=log, **akw)
    log(f"  [hardened] adversarial training took {time.time() - t0:.0f}s")
    models = {k: jax.tree_util.tree_map(np.asarray, v) for k, v in models.items()}
    bundle = {"cfg": cfg, "seed": seed, "models": models}
    with open(f, "wb") as fh:
        pickle.dump(bundle, fh)
    return bundle
