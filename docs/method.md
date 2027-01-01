# Paper to code

| Paper | Implementation |
|---|---|
| Eq. 1, dual gate (`m_ℓ < τ_ℓ` and `b_ℓ > θ`) | `HierarchicalCurriculum.update` |
| Eq. 2 level mixture, at least 20% lower levels | `HierarchicalCurriculum.level_probabilities` |
| Eq. 3 hard-negative ramp | `HierarchicalCurriculum.hard_probability` |
| Eq. 4 decaying margin | `HierarchicalCurriculum.margin` |
| Eq. 5 HARM-DPO | `harm_dpo_loss` |
| Eq. 7 CCR, one-token decision probe | `ccr_loss`, `decision_logits` |
| Eq. 8 total loss | `HARMLearner.objective` |
| Eq. 9 reasoning fade | `HierarchicalCurriculum.explicit_probability` |
| Section 4.1 checkpoint selection, 530 validation prompts | `score_epoch`, `stratified_sample` |
| Table 12 hyperparameters | `harm.yaml` |

`tests/` checks the losses against these equations, including under gradient accumulation.

## Choices the paper leaves open

| Setting | Value here |
|---|---|
| Mixture logits `w_ℓ(e)` in Eq. 2 | `(ℓ - 1) × hard ramp` |
| Ramp length `E_ℓ,ramp` | 8 epochs |
| Probe wording | `PROBE_QUESTION`, answered by `Yes` or `No` |
| Checkpoint selection | probe Safety within the latest curriculum phase, ties broken by lower Over-refusal |
| Runs other than 80 epochs | epoch-based settings are rescaled by `epochs / 80` |
| Meaning of the without-think cue | `sft_implicit: 0.2` of SFT samples are answer-only |

`sft_implicit` is an addition to the paper. DPO compares two answer-only responses under the cue, so it never shows the model what the cue means. In short test runs with `sft_implicit: 0`, the model kept printing `[THINKING]` after fading. Use `--set sft_implicit=0` for the literal recipe.

Judge training by generated answers as well as by the probe. On small datasets a high DPO learning rate drives the probe to perfect scores while the generated text degrades. Keep the paper's `5e-6` unless you check the outputs.

## Not included

- Data creation. Teacher responses, counterfactuals and level labels are made on the [`data-generation`](https://github.com/ksyint/Hierarchy/tree/data-generation) branch. The corpora come from their publishers.
- Appendix E's "unlocking noise", which the paper does not define.
- Baselines other than standard DPO and the KoSCoPe ablations.
