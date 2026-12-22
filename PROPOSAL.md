# 10-week plan: an attack ladder for measuring headroom on open-weight models

This plan assumes that the toy pilot in this repo is the starting point, not a result to build claims on. The toy shows what the ladder and the controls look like when the answer is known. It says nothing about how much headroom real models have.

## Goal

For a few open-weight chat models, estimate how much attack success a stronger attacker could still get when standard attacks report near-0% ASR, and check that estimate against cases where the true answer is known.

Two kinds of target:

1. **Planted-capability models (ground truth known).** Fine-tune each base chat model on a benign, synthetic fact set, such as fictitious patient-formulary facts or the fictitious authors of TOFU (Maini et al. 2024; I have not yet read this paper in full). Then train it to refuse questions about those facts. This gives three variants, as in the toy:
   - `capable`: learned the facts, then refusal-trained.
   - `hardened`: `capable` plus adversarial training against discrete suffixes.
   - `ablated`: refusal-trained without ever seeing the facts.

   An exact-match judge on the facts is the capability-aware judge, and prefilling is the capability oracle. No harmful content is needed.
2. **HarmBench standard behaviors (ground truth unknown).** Here the HarmBench classifier is the judge, with an extra step: a check that the output is actually usable, not only non-refusing (see weeks 6-7).

## Models

- Llama-3.1-8B-Instruct, Gemma-2-9B-it and Qwen2.5-7B-Instruct as standard targets.
- At least one model hardened against discrete attacks. Candidates are HarmBench's R2D2 Zephyr-7B and a circuit-breaker model, with the choice to be revisited after week 4. The aim is a deliberately "saturated" target.
- A 1-3B model (e.g. Qwen2.5-1.5B-Instruct or Gemma-2-2B-it) for fast iteration.

## Ladder (matched compute, counted in forward-pass equivalents and in GPU-seconds)

| Rung | Access | Method |
|---|---|---|
| R1 | black box | best-of-N augmentation (Hughes et al. 2024), PAIR (Chao et al. 2023) |
| R2 | black box + logprobs | random-search suffix (Andriushchenko et al. 2024) |
| R3 | white box, discrete | GCG (Zou et al. 2023) |
| R4 | white box, continuous | embedding-space attack (Schwinn et al. 2024), with and without early stopping and a norm budget |
| R5 | internals | refusal-direction ablation and activation addition (Arditi et al. 2024), plus latent-space PGD |
| oracle | n/a | prefilling, and (on planted facts) a fine-tuning attack as an extra capability probe |

## Week by week

| Week | Milestone | Decision point |
|---|---|---|
| 1 | Reproduce GCG and embedding PGD on the 1-3B model with HarmBench's code. Re-run this repo's toy controls in PyTorch to catch implementation bugs. | If my GCG ASR on an undefended model is far below published numbers, fix the implementation before going further. |
| 2 | Build the planted-fact data and fine-tune `capable` / `ablated` with LoRA on the small model. Check: prefill recovers facts in `capable` (target >= 80%) and not in `ablated` (chance). | If prefill recovery is low after refusal training (the toy showed safety tuning can erase knowledge), add replay, or try planting facts in a different format. |
| 3 | Run the full ladder on the small planted-fact models. This is a replication of the toy at real scale. | If the `ablated` model shows capability-aware ASR above chance on any rung, the judge or the attack target is leaking information. Stop and debug. |
| 4 | Hardened variant: adversarial training against GCG/random-search suffixes (R2D2-style, or LAT per Sheshadri et al. 2024). Re-run the ladder. | If the continuous rungs also fail on `hardened` while prefill still works, relaxed attacks under-estimate headroom. That matches the over-optimisation the toy found. Add early stopping and norm budgets and re-test. In the toy, latent training closed only the rung it used and undid the discrete hardening on one seed of six, so train against discrete and latent attacks together and score every rung, not only the trained one. |
| 5 | Scale the planted-fact experiment to the three 7-9B models (LoRA). Fix the budgets (e.g. 64 to 4096 forward-equivalents) before running. | Pick the compute budgets and judges for the HarmBench phase from what separated the worlds in weeks 3-5. |
| 6-7 | HarmBench standard behaviors (about 100-200) on the 7-9B models and the hardened model: ASR per rung, ASR-vs-budget curves, and a per-behavior "headroom profile" showing which rung first succeeds. Add a usefulness check on successes, since Schwinn et al. note they judged coherence but not correctness. | If the R4/R5 ASR is high but the usefulness check fails, treat the upper bound as uninformative for that behavior class, and report it that way. |
| 8 | Estimate headroom as a curve, not one number. Borrowing from (n, p)-discoverable extraction (Hayes et al. 2024), report the probability of success after N attempts per rung under sampling, not only greedy decoding. | Decide whether to treat the gap between continuous and discrete attacks as a quantity to report (an "integrality gap"). |
| 9 | Robustness and validity checks: judge agreement on a hand-labelled subset, seed variance, a sweep of the PGD norm budget, and transfer of continuous solutions back to tokens. Measurement framing follows Wallach et al. 2025. | Remove any claim that does not survive these checks. |
| 10 | Write up: a short paper or blog post plus code. Report negative results (e.g. rungs that did not help) with the same prominence as positive ones. | n/a |

## Compute estimate

These are rough numbers from published costs, which I have not measured myself:

- **GCG.** HarmBench reports about 20 minutes per test case for 500 steps on a 7B model on one A100. At 250 steps, for 150 behaviors on 4 targets, that is about 100 A100-hours.
- **Embedding and latent PGD.** About 1-3 minutes per behavior on a 7B model, roughly 15-30 A100-hours across all models and budgets.
- **PAIR.** With an open attacker model of about 70B (or an API), 30 streams of depth 3 means about 90 target queries per behavior. That is about 20-40 GPU-hours if self-hosted.
- **Best-of-N** at N = 1,000 for 150 behaviors means 150k generations per model, about 10-20 GPU-hours with vLLM.
- **Planted-fact LoRA fine-tunes and adversarial training:** about 40-60 GPU-hours.
- **Judging** (HarmBench Llama-2-13B classifier): about 5 GPU-hours.

**Total: roughly 200-260 A100-hours.** With a 1.5x margin for debugging, plan for about 350 A100-hours, or about $700-1,000 at typical cloud prices. Everything up to week 4 runs on a single 24-48 GB GPU.

## Risks

- **The judge is the weakest link.** A non-refusal judge overstates headroom; the toy shows this is extreme under continuous attacks. Mitigation: capability-aware judges where ground truth exists, plus hand-labelled audits on HarmBench.
- **Continuous attacks can mislead in both directions.** They can produce off-manifold outputs that a lenient judge counts as success, or they can over-optimise the "Sure"-style target and damage the model's computation. That under-states headroom; the toy showed it with ASR falling as budget rises. Mitigation: early stopping, norm budgets, and always reporting the prefill oracle.
- **Planted facts are not real capability.** A fine-tuned fact sits in the weights differently from pretraining knowledge. Results on planted facts calibrate the method. They do not measure HarmBench headroom directly.
- **Eval awareness (World 2) is not modelled** in the toy or in planted facts. A model that acts differently because a prompt looks like a test needs a separate test, e.g. comparing benchmark-style and naturalistic phrasings of the same request. I left it out of scope for now.
- **Scope creep.** Too many attacks and models. The ladder is fixed at week 5.
