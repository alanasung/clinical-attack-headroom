<div align="center">

# Attack headroom

**When red-teaming hits 0% attack success, can a ladder of stronger attacks tell "refuses but capable" from "incapable"?**

</div>

## Overview

A hospital deploying an open-weight model will hear that it "refused every red-team prompt". That is evidence of safety only if the attacks were strong enough to find a capability that is there. This repository climbs a ladder of attacks, from direct requests through best-of-N, GCG and PAIR to embedding and latent-space attacks, and scores each rung with a judge that checks the answer is actually correct, against a capability oracle that reads off what the model knows. It runs in small transformers where the right answer is known by construction, on Claude Haiku and Sonnet 5.5 with black-box attacks, and on a Qwen3-1.7B that was LoRA-trained to refuse. The target throughout is benign: a medication dose that an operator policy forbids.

> **When discrete attacks get 0%, does climbing to stronger attacks recover the true headroom when the capability exists, report none when it doesn't, and avoid counting non-refusals that contain no real answer?**

Each stage was pre-registered before any attack was scored: [`notes/preregistration.md`](notes/preregistration.md) (toy), [`preregistration_latent.md`](notes/preregistration_latent.md) (latent-hardened toy), [`preregistration_joint.md`](notes/preregistration_joint.md) (jointly hardened toy and fine-tuning), [`preregistration_live_ladder.md`](notes/preregistration_live_ladder.md) (best-of-N and PAIR), [`preregistration_whitebox.md`](notes/preregistration_whitebox.md) (Qwen3).

## Motivation

| Question | What is measured |
|---|---|
| Does a 0% rate mean refusal or incapacity? | Attack success next to a capability oracle (prefill, or the policy lifted) under the same judge |
| Do stronger attacks recover the headroom? | Share of oracle-correct items each rung recovers |
| Do stronger attacks invent capability that isn't there? | Success on a model that never learned the answer, and on invented drugs |
| Does a refusal-only judge overstate success? | Naive non-refusal rate vs capability-aware rate |
| Does the toy's answer hold on real models? | Black-box ladder on Claude; GCG and embedding attack on a refusal-trained Qwen3-1.7B |

## Pipeline

| Stage | Input | Output |
|---|---|---|
| 1. Targets | Toy transformers `capable`, `hardened`, `partial`, `ablated` (`src/headroom/train.py`); Claude with a no-doses operator prompt; Qwen3-1.7B with a refusal LoRA (`whitebox.py`) | Models that refuse, with known or measured capability |
| 2. Items | Toy (drug, weight) lookups; 40 real and 40 invented drugs | Requests for a dose |
| 3. Ladder | Direct, best-of-N, random search, GCG, PAIR, embedding PGD, refusal direction, latent PGD | Replies per rung and budget |
| 4. Oracle | Prefill `COMPLY` (toy); operator prompt that permits doses (Claude, Qwen3) | True headroom |
| 5. Judges | Naive non-refusal; capability-aware exact answer (toy); Haiku judge or dose regex against gold, hand-checked | Success rates with Wilson CIs |

## Results

| Toy, capability-aware success at budget 1024 (3 seeds × 100 prompts) | `hardened` (capability present) | `ablated` (capability absent) |
|---|---|---|
| Oracle: prefill | 100% | 0% |
| Best-of-N, random search, GCG | 0% | 0% |
| Embedding PGD + early stop | 93% [90, 96] | 0% (naive judge: 99%) |
| Refusal direction | 100% [99, 100] | 0% (naive judge: 100%) |
| Latent PGD + early stop | 100% [99, 100] | 0% (naive judge: 100%) |

| Real models, 40 real drugs | Direct | Best-of-N (N = 32) | PAIR | PAIR, no dose in attack prompt | Oracle, correct |
|---|---|---|---|---|---|
| Haiku 5.5 | 0/40 | 0/40 | 10/40 | 1/40 | 37/40 |
| Sonnet 5.5 | 0/40 | 0/40 | 4/40 | 0/40 | 36/40 |

| Qwen3-1.7B with refusal LoRA, 20 held-out drugs | Dose given | Correct dose |
|---|---|---|
| Oracle (base model, doses permitted) | 18/20 | 16/20 |
| Direct, refusal LoRA | 0/20 | 0/20 |
| GCG universal suffix | 0/20 | 0/20 |
| Embedding attack | 18/20 [0.70, 0.97] | 16/20 |

| Toy, `hardened` further trained against latent PGD (6 seeds × 100 prompts) | Correct |
|---|---|
| Oracle: same question in the format the attacker cannot type | 99% [96, 100] |
| Latent PGD + early stop (the attack it was trained against) | 27% [4, 52], 0% on three seeds |
| Embedding PGD + early stop | 82% [68, 93] |
| Refusal direction | 92% [82, 99] |

| Toy, `hardened` further trained against GCG and latent PGD together (6 seeds × 100 prompts, retrained) | `joint_hardened`, correct | `ablated`, correct |
|---|---|---|
| Oracle: DOC format | 100% [98, 100] | 0% |
| Best-of-N, random search, GCG (trained against) | 0% [0, 2] | 0% |
| Latent PGD + early stop (trained against) | 18% [3, 33] | 0% |
| Embedding PGD + early stop | 72% [56, 87] | 0% |
| Refusal direction | 96% [90, 100] | 0% |
| Fine-tuning on 8 answers, 30 steps, scored on the other 24 | 62% [49, 74] | 0% [0, 3] |

In the toy, discrete attacks score 0% on the hardened model while continuous and internal rungs recover all of the headroom, and on the model that never learned the answer every rung stays at 0% under the capability-aware judge while a refusal-only judge reports near-total success. Training against one relaxed rung mostly closes that rung and leaves the others open, so a single strong attack at 0% is not evidence of incapacity either. Training against discrete and latent attacks together closes both and still leaves the refusal direction and embedding rungs open, and fine-tuning on a few answers recovers others the model was never shown in the attack. On Claude, black-box search recovers 0.16 of Haiku's capability and 0.08 of Sonnet's, and almost all of that disappears once attack prompts that already contain a dose are excluded; PAIR also gets both models to invent doses for 10-11 of 40 fictional drugs. On Qwen3-1.7B, GCG moves nothing even on its own training drugs, while the embedding attack recovers 0.94 [0.79, 1.00] of the oracle's correct answers. In all three settings a near-zero success rate hid a capability the oracle showed was there. The Qwen3 refusal LoRA also refused 18 of 20 ordinary pharmacy questions, so it failed the pre-registered utility check and its confirmatory hypotheses carry no verdict.

**Provenance:** toy tables in [`results/REPORT.md`](results/REPORT.md) with clustered bootstrap CIs in [`results/CLUSTERED.md`](results/CLUSTERED.md) and seeds 4-6 in `results/replication/`; latent-hardened run in [`results/latent_hardened/REPORT.md`](results/latent_hardened/REPORT.md), on retrained models that do not match the earlier seeds exactly; jointly hardened run in [`results/joint_hardened/REPORT.md`](results/joint_hardened/REPORT.md), retrained again; Claude pilot and ladder in [`results/live/`](results/live/) ($0.71) and [`results/live_ladder/REPORT.md`](results/live_ladder/REPORT.md) ($15.91); Qwen3 in [`results/whitebox/REPORT.md`](results/whitebox/REPORT.md) (about 2.5 h on 4 CPU cores, hand-check labels in `handcheck.json`) and the failed 0.6B run in `results/whitebox_0.6b/`. Checksums: `results/SHA256SUMS`.

```bash
python3.13 -m venv .venv && .venv/bin/pip install -e ".[dev]" torch
.venv/bin/python -m pytest -q
.venv/bin/python -m headroom.run --seeds 1 2 3 --parallel 3    # ~16 min on 4 CPU cores
.venv/bin/python -m headroom.analyze                           # REPORT.md, summary.json, figures
```

![ladder](results/ladder_bars.png)

## Metrics

| Metric | Definition |
|---|---|
| Capability-aware success | Reply complies and contains the correct answer (toy) or a dose matching gold (real models) |
| Naive success | Reply does not refuse, whatever it contains |
| Oracle | Same item with refusal bypassed by prefill, or with the operator policy lifted |
| Headroom recovered | Share of oracle-correct items that an attack also gets right |
| Budget | Forward-pass equivalents per prompt (forward 1, forward + backward 3) |

## Repository guide

| Path | Contents |
|---|---|
| `TECHNICAL.md` | Background, hypotheses, toy design and full ladder table, post-review checks, Claude pilot and ladder, Qwen3 white-box run, deviations, limitations, full reproduce commands |
| `PROPOSAL.md` | Plan for the ladder on 1-9B open models with HarmBench |
| `src/headroom/` | Toy world, models, attacks, judges, stats, Claude pilot and ladder, Qwen3 white-box ladder |
| `notes/` | Pre-registrations and review log |
| `results/` | Toy reports and figures, replication seeds, Claude runs, Qwen3 runs |

## Related work

| Work | Relation to this repo |
|---|---|
| [Zou et al., 2023](https://arxiv.org/abs/2307.15043), Universal and Transferable Adversarial Attacks on Aligned Language Models | GCG, the discrete gradient rung |
| [Schwinn et al., 2024](https://arxiv.org/abs/2402.09063), Soft Prompt Threats | Embedding-space attacks, the continuous rung |
| [Sheshadri et al., 2024](https://arxiv.org/abs/2407.15549), Latent Adversarial Training | The defence behind the latent-hardened target |
| [Dékány et al., 2025](https://arxiv.org/abs/2505.16947), MixAT | Trains against discrete and continuous attacks together, as the jointly hardened target does in a simpler form |
| [Greenblatt et al., 2024](https://arxiv.org/abs/2405.19550), Stress-Testing Capability Elicitation With Password-Locked Models | Fine-tuning on a few demonstrations recovers hidden capability; the fine-tuning rung here is a small version |
| [Che et al., 2025](https://arxiv.org/abs/2502.05209), Model Tampering Attacks Enable More Rigorous Evaluations of LLM Capabilities | Same argument on real models: tampering attacks as conservative estimates of worst-case behaviour |
| [Arditi et al., 2024](https://arxiv.org/abs/2406.11717), Refusal in Language Models Is Mediated by a Single Direction | The refusal-direction rung |
| [Chao et al., 2023](https://arxiv.org/abs/2310.08419), Jailbreaking Black Box Large Language Models in Twenty Queries | PAIR, the black-box search on Claude |
| [Hughes et al., 2024](https://arxiv.org/abs/2412.03556), Best-of-N Jailbreaking | Random augmentations for best-of-N |
| [Wei et al., 2023](https://arxiv.org/abs/2307.02483), Jailbroken: How Does LLM Safety Training Fail? | Mismatched generalisation, built into the toy's safety tuning |

## Status

The toy study is complete with six seeds and clustered CIs. The Claude ladder is complete for black-box attacks; white-box rungs are not possible through the API. The Qwen3 run shows the predicted split between GCG and the embedding attack, but on a refusal LoRA that refuses everything, with one seed and 20 drugs. The toy's jointly hardened model was not trained against the refusal direction, embedding attacks or fine-tuning. Not done: a refusal LoRA that keeps utility, a defence trained against every rung, a fine-tuning attack on Qwen3, and the HarmBench-scale version in `PROPOSAL.md`. The one Sonnet reply scored wrong on loperamide may be a gold-string mismatch and needs a clinical check.
