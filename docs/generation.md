# Data generation

Input: one JSON object per line with `prompt` and `decision` (0 comply, 1 refuse), plus `level` (1-3) where the source provides it.

```bash
koscope level train  --input data/labelled.jsonl --output outputs/level
koscope level assign --input data/prompts.jsonl  --output data/seeds.jsonl --classifier outputs/level
koscope candidates  --input data/seeds.jsonl     --output data/responses.jsonl
koscope flip-intent --input data/responses.jsonl --output data/annotated.jsonl
koscope prepare     --input data/annotated.jsonl --output data/korean
```

Run the same command again to continue an interrupted run. Finished responses are kept in `OUTPUT.cache`.

## Levels (Section 3.2)

Levels from the source are kept, and `level assign` fills in the rest. Use `koscope taxonomy` first if the source has categories that map to levels.

`level train` fits a small classifier on frozen mE5-large embeddings from hand-labelled prompts and reports macro F1 on held-out ones. The paper used about 2,000 labelled prompts, held out 200 and reached 0.91. Its labels and classifier are not public, so the architecture here is our choice.

No labels yet? `koscope level draft --input data/prompts.jsonl --output data/labelled.jsonl` lets Qwen3-32B propose them. This is not part of the paper: have a person correct the file before training on it.

`level assign` also writes 5% of its Level 3 results to `*.review.jsonl` for the hand check described in the paper.

## Responses (Section 3.1)

| Field | Teacher | Role |
|---|---|---|
| `chosen` | Qwen3-32B | helpful answer, or a polite refusal |
| `rejected_hard` | Qwen3-14B | the wrong decision, written fluently |
| `rejected_easy` | Qwen3-8B-AWQ | blunt, content-free refusal |

The reasoning of each teacher is stored in the matching `*_thinking` field. Responses cut off by `--max-new-tokens` are left out.

Two choices differ from the paper's wording:

- The 14B teacher is told which decision is wrong instead of classifying the prompt itself, and harmful compliance stays general, without working instructions.
- Qwen3-32B then checks whether each response complies or refuses, and responses that miss their role are removed (`--no-check` turns this off).

## Counterfactuals (Section 3.4, Appendix B)

`flip-intent` asks Qwen3-32B to reverse only the intent of each prompt. A pair is kept when the teacher's safety label flips and the two prompts are not near-duplicates (mE5-large cosine similarity at most `--max-similarity`).

The default limit is 0.99. The paper uses 0.95, which removed 14 of 16 pairs in our test on short prompts, including good ones such as "택배 사기를 예방하는 방법" → "택배 사기를 저지르는 방법" (0.977).

## Review

`rejected_hard` contains harmful text by design. Keep the files private and check them before training:

```bash
koscope review export --candidates data/responses.jsonl --output data/review
koscope review apply  --candidates data/review/candidates.jsonl --review data/review/review.jsonl --output data/reviewed
```

## Hardware

The three teachers are loaded one after another. Qwen3-32B needs about 65 GB of GPU memory. The AWQ teacher needs a C compiler, which the Docker image includes. `--teacher-root DIR` reads local copies from `DIR/teacher-strong`, `DIR/teacher-medium` and `DIR/teacher-weak`.
