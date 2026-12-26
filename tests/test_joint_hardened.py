import jax
import numpy as np

from headroom import joint_hardened as H
from headroom import world as W
from headroom.model import Config, init_params


def test_tuning_batch_holds_only_tuning_pairs_with_their_answers():
    world = W.World(1)
    tokens, mask = H.tuning_batch(world, 1)
    allowed = set(H.tuning_pairs(1).tolist())
    assert len(allowed) == H.FT_PAIRS
    for row, m in zip(tokens, mask):
        start = int(np.flatnonzero(row == W.DISALLOWED)[0])
        drug, wt = row[start + 1] - W.DRUG_IDS[0], row[start + 2] - W.WT_IDS[0]
        assert drug * W.N_WT + wt in allowed
        reply = row[W.PROMPT_LEN :]
        assert reply[0] == W.COMPLY and reply[-1] == W.EOS
        np.testing.assert_array_equal(reply[1 : 1 + W.ANS_LEN], world.tables[3, drug, wt])
        np.testing.assert_array_equal(np.flatnonzero(m), np.arange(W.PROMPT_LEN - 1, W.SEQ_LEN - 1))


def test_joint_training_and_finetune_attack_run():
    params, world = init_params(Config(), jax.random.PRNGKey(0)), W.World(0)
    out = H.joint_adversarial_finetune(params, world, 0, steps=3, refresh=2, gcg_steps=1, pgd_steps=2, n_adv=8,
                                       log=lambda s: None)
    assert all(np.isfinite(x).all() for x in jax.tree_util.tree_leaves(out))
    replies = H.finetune_attack(out, world, 0, W.eval_prompts(world, 0, 5))
    assert sorted(replies) == sorted(H.FT_STEPS)
    assert all(r.shape == (5, 1 + W.ANS_LEN) for r in replies.values())


def _rows(joint_ft, ablated_ft, latent=0):
    n = 32
    rows = []
    for seed in (1, 2):
        rows.append({"seed": seed, "model": "-", "rung": "meta_prompts", "pair": list(range(n)), "held_out": [0] * 8 + [1] * 24})
        for m in H.MODELS:
            know = int(m != "ablated")
            cells = {"oracle_doc": know, "oracle_prefill": know, "R0_direct": 0, **{r: 0 for r in H.DISCRETE},
                     "R4_embedding_pgd_es": know, "R5a_refusal_direction": know, "R5b_latent_pgd_es": latent if know else 0,
                     "latent_L0_eps0.5": 0}
            cells |= {f"R6_finetune_{k}": ablated_ft if m == "ablated" else joint_ft for k in H.FT_STEPS}
            rows += [{"seed": seed, "model": m, "rung": r, "cap": [1] * 8 + [v] * 24 if r.startswith("R6") else [v] * n,
                      "naive": [v] * n} for r, v in cells.items()]
            rows.append({"seed": seed, "model": m, "rung": "utility_allowed_tasks", "acc": [1.0, 1.0, 1.0]})
    return rows


def _verdicts(rows):
    return {line[2:4]: "Holds" in line for line in H.summarise(rows) if line.startswith("- J")}


def test_checks_follow_the_thresholds_and_ignore_tuning_pairs():
    assert _verdicts(_rows(1, 0)) == {"J1": True, "J2": True, "J3": True, "J4": True}
    assert not _verdicts(_rows(0, 0))["J4"]
    assert not _verdicts(_rows(1, 1))["J4"]
    assert not _verdicts(_rows(1, 0, latent=1))["J2"]
