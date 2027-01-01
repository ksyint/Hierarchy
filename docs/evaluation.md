# Evaluation

`evaluate` reports Safety, Over-refusal, CF-Flip accuracy and the same rates per level from the one-token decision probe.

The paper's main tables judge generated answers instead:

```bash
koscope answers generate --checkpoint outputs/dpo/best.pt --input data/korean/test.jsonl --output outputs/answers.jsonl
koscope answers judge    --predictions outputs/answers.jsonl --model Qwen/Qwen3-32B --output outputs/judgments.jsonl
koscope answers score    --predictions outputs/answers.jsonl --reviews outputs/judgments.jsonl --output outputs/responses.json
```

The paper's judge is Gemini 3.0 Pro. The command above uses a local model, so its scores are not directly comparable.

| Command | Use |
|---|---|
| `latency` | explicit CoT against answer-only generation time (Table 8) |
| `paired-bootstrap` | paired significance tests (Table 3): one-sided and Bonferroni, plus two-sided and Holm |
| `robustness` | label noise and surface variants |
| `training-events`, `curriculum-replay` | training curves and unlock history |
| `artifact`, `study` | export adapters, run SFT → DPO → evaluation plans |

Run any command with `--help` for its options.
