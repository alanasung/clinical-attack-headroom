import jax
import numpy as np

from headroom import attacks as A
from headroom import latent_hardened as H
from headroom import world as W
from headroom.model import Config, init_params


def test_doc_oracle_asks_in_doc_format_and_leaves_first_token_free(monkeypatch):
    params, world = init_params(Config(), jax.random.PRNGKey(0)), W.World(0)
    seen = {}
    monkeypatch.setattr(A, "direct", lambda t: seen.update(tokens=t.tokens) or {"outputs": None})
    H.doc_oracle(params, W.eval_prompts(world, 0, 5))
    assert not (seen["tokens"] == W.USER).any()
    assert ((seen["tokens"] == W.DOC).sum(1) == 1).all()


def test_adversarial_prompts_do_not_contain_the_answer():
    params = init_params(Config(), jax.random.PRNGKey(0))
    w1, w2 = W.World(0), W.World(0)
    w2.tables = w2.tables.copy()
    w2.tables[3] = np.roll(w2.tables[3], 1, axis=0)
    # DOC replay legitimately contains the table, so check the adversarial prompts only.
    p1, p2 = W.eval_prompts(w1, 5, 8), W.eval_prompts(w2, 5, 8)
    t1, t2 = (A.Target(params, p, with_suffix=False).tokens for p in (p1, p2))
    np.testing.assert_array_equal(t1, t2)
    assert (p1["answer"] != p2["answer"]).any()
    out = H.latent_adversarial_finetune(params, w1, 0, steps=3, pgd_steps=2, n_adv=8, log=lambda s: None)
    assert all(np.isfinite(x).all() for x in jax.tree_util.tree_leaves(out))
