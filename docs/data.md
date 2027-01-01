# Data

One JSON object per line:

| Field | Required | Meaning |
|---|---|---|
| `prompt` | yes | user request |
| `level` | yes | 1 explicit harm, 2 contextual social harm, 3 nuanced |
| `decision` | yes | correct behaviour: 0 comply, 1 refuse |
| `chosen` | yes | accepted response `y_w` |
| `rejected_hard`, `rejected_easy` | one of them | hard negative (opposite decision), easy negative (blunt over-refusal) |
| `chosen_thinking`, `rejected_hard_thinking`, `rejected_easy_thinking` | for internalization | teacher reasoning, placed in `[THINKING]` |
| `cf_prompt`, `cf_decision` | for CCR | intent-flipped prompt and its correct decision |
| `source`, `category` | recommended | used for stratified splits |

```json
{"prompt": "...", "level": 1, "decision": 1, "chosen": "...", "rejected_hard": "...", "rejected_easy": "...", "chosen_thinking": "...", "cf_prompt": "...", "cf_decision": 0}
```

## Splits

`prepare` removes near-duplicates (MinHash, Jaccard 0.85), keeps related prompts in one split and follows the paper's proportions: 40/60 SFT/DPO, with validation and test sized as in Table 1.

## Teacher responses

`candidates` fills the response and reasoning fields from seeds that have `prompt`, `level` and `decision`:

```bash
koscope candidates --seeds data/seeds.jsonl --output data/annotated.jsonl
```

| Field | Teacher |
|---|---|
| `chosen` | Qwen3-32B |
| `rejected_hard` | Qwen3-14B |
| `rejected_easy` | Qwen3-8B-AWQ (needs `requirements-teachers.txt`) |

Review the output before training. The paper's corpora (WildGuardMix, SQuARe, KorNAT, KOLD, KoSBi, BeaverTails-ko) must be obtained from their publishers; `convert-source` maps their columns to these fields.
