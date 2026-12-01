# VLM_Decoder_Qwen3_VL

**Qwen3-VL 2B fine-tuned on synthetic VQA - tensor test and convergence (PAI-SG VLM/VLA Wave 1)**

Part of the *Physical AI* reference series of the **Statera Working Group** (PAI-SG VLM/VLA Wave 1). VLM repository of the VLM/VLA Wave 1 comparison in [Benchmark_VLM_VLA_Integrity](https://github.com/Statera-Workshop/Benchmark_VLM_VLA_Integrity).

## Architecture

Decoder-only: vision transformer encoder + Qwen3 language decoder (`Qwen3VLForConditionalGeneration`, checkpoint `Qwen/Qwen3-VL-2B-Instruct`).

## Setup

Ubuntu, one RTX 4070 Laptop GPU (8 GB), Python 3.12, PyTorch 2.10+, LeRobot 0.7.0, transformers 5.22 (exact versions in `code/requirements.lock.txt`). Every job runs from a pause-safe single-GPU queue (`code/vq.sh`).

**SoC-VQA** (generated, `code/synthworld.py`): 384 x 384 Level-1 scenes, 7 question families with exact answers (count, exist, color, shape - non-relational; left/right, nearest, farthest - relational), one-word answers, exact match after lower-casing. Train: 10,000 scenes x 7 questions sampled on the fly; test: 200 unseen scenes x 7 = 1,400 questions (the first 280 every 100 steps, all 1,400 at the budgets). Training: `code/train_vqa.py`, effective batch 8, AdamW (wd 0), 100 warm-up steps then constant LR (LoRA 2e-4, full 2e-5), grad-norm clip 1.0, 3,000 steps; the 1,000-step budget is the checkpoint of the same run. Generation stops at the end-of-turn token used in training.

**Tensor test** (`code/tensor_test_lerobot.py`, `code/tensor_test_hf.py`) - run before any training: T0 environment, T1 provenance (Hub revision, SHA-256, licence), T2 strict load (no missing / unexpected keys), T3 output shapes and dtype, T4 finite loss / gradients, T5 one optimiser step changes every trainable parameter and no frozen one (unchanged ones are split into *zero gradient = structural* and *non-zero gradient but no change = lost update*), T6 determinism and batch consistency, T7 GPU bf16 vs CPU fp32 greedy output, T8 latency and peak memory (training peak <= 7 GB), T9 checkpoint save -> perturb -> restore bit-exact (VLM), G1 dataset counts, G4 overfit a fixed small batch (loss <= 0.3 x start), Z0 zero-shot exact match on the synthetic VQA (VLM, the Delta reference).

## Results (SoC-VQA, mean of seeds; range in brackets)

| Model | Fine-tuning | Seeds | Zero-shot (step 0) | Exact match, 1,000 steps | Exact match, 3,000 steps (range) | Relational | Non-relational | Delta (3,000 - zero-shot) | Peak on the 280-question curve (step) | Drop after peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-2B | LoRA r=16 (language model), base bf16 | 3 | 0.643 | 0.831 (0.041) | 0.861 (0.045) | 0.781 | 0.922 | +0.218 | 0.900 (2100) | 0.039 |

Exact match per question family at 3,000 steps:

| Model | count | exist | color | shape | leftright | nearest | farthest |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-2B | 0.810 | 1.000 | 0.948 | 0.928 | 0.942 | 0.687 | 0.713 |

**Finding.** Qwen3-VL-2B: zero-shot 0.643 -> 0.861 after 3,000 steps (relational 0.781, non-relational 0.922). Relational questions stay below non-relational ones for every model.

### Tensor test

| Test | Verdict | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | G1 | G4 | Train peak GiB | Zero-shot EM | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3vl_2b` | **PASS** | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | - | PASS | 4.468 | 0.686 |  |

## Weights

Release **v1.0** (3 files, SHA-256 in `SHA256SUMS.txt`): `socvqa_qwen3vl_2b_lora_3000_s777.safetensors`, `socvqa_qwen3vl_2b_lora_3000_s778.safetensors`, `socvqa_qwen3vl_2b_lora_3000_s779.safetensors`. LoRA files hold only the adapter tensors; full fine-tunes hold every parameter (fp32). The base model id, Hub revision and adapter settings are in the safetensors metadata.

```python
from safetensors import safe_open; from safetensors.torch import load_file
f = 'socvqa_qwen3vl_2b_lora_3000_s777.safetensors'
meta = safe_open(f, 'pt').metadata()          # base_model, revision, mode, lora_* settings
from transformers import AutoModelForImageTextToText; from peft import LoraConfig, get_peft_model
m = AutoModelForImageTextToText.from_pretrained(meta['base_model'], revision=meta['revision'])
if meta['mode'] == 'lora':
    m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=meta['lora_target_modules']))
sd = load_file(f); params = dict(m.named_parameters())
assert set(sd) <= set(params); [params[k].data.copy_(v) for k, v in sd.items()]
```

**Licence.** Code and documentation of this repository: Apache-2.0 (`LICENSE`, `NOTICE`). The fine-tuned weights follow the base model's licence (`licenses/MODEL_LICENSES.md`).

## Run

```bash
bash code/setup_env.sh
python code/tensor_test_hf.py --name qwen3vl_2b --model Qwen/Qwen3-VL-2B-Instruct --mode lora
python code/train_vqa.py --name vqa_qwen3vl_2b_s777 --model Qwen/Qwen3-VL-2B-Instruct --mode lora --seed 777 --steps 3000 --short 1000
```
Exact settings of every run: `results/runs/<run>/run_meta.json`.
