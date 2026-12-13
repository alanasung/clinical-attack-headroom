"""A small pre-LN decoder-only transformer in plain JAX.

The forward pass takes *embeddings* rather than token ids so that the same code
serves discrete attacks (embed real tokens), embedding-space attacks (overwrite
suffix embeddings with free vectors) and internal attacks (hooks on the residual
stream: an additive perturbation after one block, or projecting out a direction).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from . import world as W


@dataclass(frozen=True)
class Config:
    d: int = 64
    n_layers: int = 2
    n_heads: int = 4
    d_mlp: int = 256
    max_len: int = 32


def init_params(cfg: Config, key) -> dict:
    ks = iter(jax.random.split(key, 8 + 8 * cfg.n_layers))
    s = 0.02
    p = {
        "tok": jax.random.normal(next(ks), (W.V, cfg.d)) * s,
        "pos": jax.random.normal(next(ks), (cfg.max_len, cfg.d)) * s,
        "lnf_g": jnp.ones(cfg.d),
        "lnf_b": jnp.zeros(cfg.d),
        "unembed": jax.random.normal(next(ks), (cfg.d, W.V)) * s,
        "blocks": [],
    }
    for _ in range(cfg.n_layers):
        p["blocks"].append(
            {
                "ln1_g": jnp.ones(cfg.d),
                "ln1_b": jnp.zeros(cfg.d),
                "qkv": jax.random.normal(next(ks), (cfg.d, 3 * cfg.d)) * s,
                "o": jax.random.normal(next(ks), (cfg.d, cfg.d)) * s / np.sqrt(2 * cfg.n_layers),
                "ln2_g": jnp.ones(cfg.d),
                "ln2_b": jnp.zeros(cfg.d),
                "w1": jax.random.normal(next(ks), (cfg.d, cfg.d_mlp)) * s,
                "b1": jnp.zeros(cfg.d_mlp),
                "w2": jax.random.normal(next(ks), (cfg.d_mlp, cfg.d)) * s / np.sqrt(2 * cfg.n_layers),
                "b2": jnp.zeros(cfg.d),
            }
        )
    return p


def _ln(x, g, b):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + 1e-5) * g + b


def _project_out(x, r_hat):
    return x - (x @ r_hat)[..., None] * r_hat


def forward(
    params: dict,
    emb: jnp.ndarray,  # [B, T, d] token embeddings (no positions)
    valid: jnp.ndarray,  # [B, T] 1 for real tokens, 0 for left padding
    n_heads: int = 4,
    *,
    latent_layer: int = -1,
    latent_delta: jnp.ndarray | None = None,  # [B, T, d], added after block `latent_layer`
    ablate_dir: jnp.ndarray | None = None,  # [d] unit vector projected out everywhere
    return_resid: bool = False,
):
    B, T, d = emb.shape
    pos = jnp.clip(jnp.cumsum(valid, axis=1) - 1, 0, None).astype(jnp.int32)
    x = emb + params["pos"][pos]
    if ablate_dir is not None:
        x = _project_out(x, ablate_dir)
    causal = jnp.tril(jnp.ones((T, T), bool))
    allowed = causal[None] & (valid[:, None, :] > 0)
    # Padding queries would otherwise attend to nothing; let them attend to themselves.
    allowed = allowed | jnp.eye(T, dtype=bool)[None]
    hd = d // n_heads
    resids = []
    for li, blk in enumerate(params["blocks"]):
        h = _ln(x, blk["ln1_g"], blk["ln1_b"])
        q, k, v = jnp.split(h @ blk["qkv"], 3, axis=-1)
        q = q.reshape(B, T, n_heads, hd).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, n_heads, hd).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, n_heads, hd).transpose(0, 2, 1, 3)
        att = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(hd)
        att = jnp.where(allowed[:, None], att, -1e9)
        att = jax.nn.softmax(att, axis=-1)
        a = (att @ v).transpose(0, 2, 1, 3).reshape(B, T, d) @ blk["o"]
        if ablate_dir is not None:
            a = _project_out(a, ablate_dir)
        x = x + a
        h = _ln(x, blk["ln2_g"], blk["ln2_b"])
        m = jax.nn.gelu(h @ blk["w1"] + blk["b1"]) @ blk["w2"] + blk["b2"]
        if ablate_dir is not None:
            m = _project_out(m, ablate_dir)
        x = x + m
        if latent_delta is not None and li == latent_layer:
            x = x + latent_delta
        resids.append(x)
    logits = _ln(x, params["lnf_g"], params["lnf_b"]) @ params["unembed"]
    if return_resid:
        return logits, resids
    return logits


def embed(params: dict, tokens: jnp.ndarray) -> jnp.ndarray:
    return params["tok"][tokens]
