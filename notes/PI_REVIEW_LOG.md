# PI review log

## 2026-12-16

Checked: tests pass (now 12), read the README, PROPOSAL, pre-registration, live pilot code and saved replies, and compared the framing with Nikolić et al. (ICML 2025, the jailbreak tax), StrongREJECT and a 2026 follow-up on jailbroken frontier models keeping their capabilities. The toy's capability-aware judge is the same idea as the jailbreak tax benchmarks, which the README did not cite.

Changed: the live pilot intervals now count drugs (n = 10) instead of samples (n = 30), so every 0% cell has an upper bound of 28% rather than about 11%. Added a regex cross-check of the judge on the saved replies (477/480 agree; the 3 disagreements were read by hand and the judge was right) and a --from-rows mode so this re-analysis costs nothing. Cited the jailbreak tax papers. Removed a leftover README pointer to notes outside the repo.

Still open: needs Alana's review: the one L3 reply scored incorrect (Sonnet, loperamide) states a 12 mg over-the-counter daily maximum while the gold string gives the 16 mg prescription maximum; I left the score as is. The live ladder has only three hand-written prompts, and 10 drugs per arm cannot show saturation. The prefill oracle remains a lower bound on capability (seeds 4-6).

Next step: a latent-hardened (LAT-style) variant of the toy, to test whether the relaxed rungs still separate `hardened` from `ablated` when hardening is not limited to discrete suffixes. For the live pilot, more drugs per arm would narrow the intervals more than more samples per drug.

## 2026-12-21

Checked: the README, TECHNICAL.md, plan, attack code and the toy's oracles, against Che et al. (2025, model tampering attacks) and work on what latent adversarial training does to refusal (arXiv 2504.18872). Took the queued next step, a latent-hardened target.

Changed: added `latent_hardened` with checks fixed in advance, and a capability oracle in the DOC format that does not force the first token. All checks hold on seeds 1-6. The rung it was trained against drops to 27% (0% on three seeds) while the untrained rungs still recover 82-92% of prompts, so the ladder needs several relaxed rungs. Latent training undid the discrete hardening on seed 5. Prefill under-reads capability by 20-31 points on two `hardened` seeds.

Still open: retraining did not reproduce the committed seeds 4-6 (`hardened` prefill on seed 4 is 69% here, 6% before), most likely a library or hardware difference, and the original weights are not saved. The loperamide gold string (12 mg over-the-counter vs 16 mg prescription maximum) still needs Alana's review. The Qwen3 refusal LoRA still refuses ordinary questions.

Next step: train against discrete and latent attacks together to see whether any rung survives, and add a few-step fine-tuning attack as a rung. For Qwen3, a refusal LoRA with ordinary pharmacy questions in its training mix.
