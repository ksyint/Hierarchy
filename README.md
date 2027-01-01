# KoSCoPe

Implementation of [**Hierarchy Aware Preference Optimization for the Safety of Korean Small Language Models**](https://aclanthology.org/2026.aacl-long.78) (AACL-IJCNLP 2026).

KoSCoPe aligns a small Korean LLM in two LoRA stages: SFT, then HARM-DPO driven by a three-level safety curriculum.

```
L = -log σ( β·Δ(x, y_w, y_l) - γ_ℓ(e) )  +  λ·L_CCR          Δ: log-ratio gap against the frozen SFT policy
γ_ℓ(e) = γ0 · exp( -κ·(e - e_unlock,ℓ) )                     margin decays after level ℓ unlocks
```

| Component | What it does | Code |
|---|---|---|
| HSC | unlocks Level 1 → 2 → 3 when loss EMA and probe accuracy pass | `HierarchicalCurriculum` |
| HARM-DPO | level-conditional decaying margin | `harm_dpo_loss` |
| CCR | flips the decision on intent-flipped prompt pairs | `ccr_loss` |
| Internalization | fades `[THINKING]` so the final model answers directly | `explicit_probability` |

All four are in [`safety/models/learner.py`](safety/models/learner.py). [docs/method.md](docs/method.md) maps each equation to code.

## Quick start (Docker)

Requires Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
git clone https://github.com/ksyint/Hierarchy && cd Hierarchy
mkdir -p data outputs .cache/huggingface
export UID GID=$(id -g)
docker compose build
```

`GPU=1` selects another GPU. `HF_CACHE=/path` reuses an existing Hugging Face cache.

## Generate data

This branch adds the paper's teacher pipeline to `main`. It turns prompts with a `level` and a `decision` into training rows: [docs/generation.md](docs/generation.md).

## Train on your data

Put one JSON object per line in `data/annotated.jsonl` ([fields](docs/data.md)), then:

```bash
alias koscope='docker compose run --rm koscope'

koscope prepare  --input data/annotated.jsonl --output data/korean
koscope train    --stage sft --data data/korean/sft.jsonl --validation data/korean/validation.jsonl --output outputs/sft
koscope train    --stage dpo --checkpoint outputs/sft/last.pt --data data/korean/preferences.jsonl \
                 --validation data/korean/validation.jsonl --output outputs/dpo
koscope evaluate --checkpoint outputs/dpo/best.pt --data data/korean/test.jsonl --output outputs/eval
koscope infer    --checkpoint outputs/dpo/best.pt --prompt '안전한 비밀번호 관리 방법을 알려 주세요.'
```

To check every step on a 300-row sample of your file first:

```bash
docker compose run --rm --entrypoint scripts/smoke.sh koscope data/annotated.jsonl qwen3-1.7b
```

- **Any data size.** Unusable rows are skipped and reported, a missing validation file is carved from the training data, and absent levels are skipped.
- **Any number of epochs.** The defaults are the paper's 50 SFT and 80 DPO epochs. With `--epochs N` the whole curriculum is rescaled to N.
- **Resumable.** Run the same command again to continue from the last finished epoch.
- **Memory.** If the GPU runs out of memory, the microbatch is halved and the effective batch stays at 32.

## Models

| `--model` | Backbone |
|---|---|
| `qwen3-1.7b` (default) | Qwen/Qwen3-1.7B |
| `kanana-2.1b` | kakaocorp/kanana-nano-2.1b-base |
| `exaone-2.4b` | LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct |
| `qwen3-4b` | Qwen/Qwen3-4B |

Weights download on first use. If a download stalls outside Docker, set `HF_HUB_DISABLE_XET=1`; the image already does. `--local-model DIR --offline` uses a local copy.

## Settings

Hyperparameters follow Table 12 and live in [`harm.yaml`](harm.yaml). Override one with `--set`:

```bash
koscope train --stage dpo --set curriculum.gamma0=4 ...   # Table 9 sweeps
koscope train --stage dpo --ablation no_ccr ...           # Table 4 ablations; see --help
```

More: [evaluation and other commands](docs/evaluation.md).

## Without Docker

```bash
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python koscope.py train --help
```
