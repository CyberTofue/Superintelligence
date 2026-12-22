# Superintelligence

A modern reasoning-focused language model and full training stack built from scratch in PyTorch.

## Architecture

The model is a 71.6M parameter decoder-only transformer built with a contemporary frontier-style architecture:

- Pre-norm RMSNorm and SwiGLU MLP (`d_ff=1536`) with tied input/output embeddings
- Rotary positional embeddings (`theta=100k`)
- Grouped-query attention (`9` query heads, `3` KV heads) with QK normalization
- Hybrid local/global attention: sliding-window (`1024`) attention on 3 of every 4 layers and full context every 4th layer
- Logit soft-capping (`30`) for training stability
- Hybrid Muon + AdamW optimization with a WSD learning-rate schedule (warmup, stable phase, cooldown to zero)

## Training Pipeline

The project implements a complete three-stage reasoning-model pipeline:

1. **Pretraining**: 20B-token two-phase curriculum with 10B general tokens followed by 10B reasoning-heavy tokens, streamed from 14 open datasets with weighted sampling, shuffling, retries, and deduplication.
2. **Supervised Fine-Tuning (SFT)**: GSM8K instruction tuning using the Phi-3 chat template with prompt-token loss masking.
3. **Reasoning RL (GRPO)**: post-training on a weighted mixture of GSM8K, Hendrycks MATH (7 subjects), OpenMathReasoning, and ARC (science QA) with verifiable rewards (`\boxed{...}`, `####`, numeric and LaTeX normalization), group-normalized advantages, clipped policy updates, and reference-model KL regularization.

`main.py` orchestrates the full process automatically: it detects the latest completed stage from checkpoints, starts the next stage, and resumes interrupted stages from their latest checkpoint.

## Project Structure

| File | Purpose |
|---|---|
| `main.py` | Entry point and automatic stage detection/resume |
| `config.py` | Model, optimizer, training-stage, and checkpoint configuration |
| `tokenizer.py` | Phi-3 tokenizer loader |
| `data.py` | Streaming pretraining mixture and WikiText validation loader |
| `model.py` | Transformer architecture |
| `train.py` | Pretraining loop, Muon/AdamW optimizers, evaluation, sampling, checkpoints |
| `sft.py` | Supervised fine-tuning |
| `grpo.py` | GRPO reasoning post-training |
| `checkpoints.py` | Organized latest/best checkpoint and status management |
| `export.py` | Manual export of latest/best checkpoints from the latest completed stage |

## Quickstart

Install dependencies (use a CUDA-enabled PyTorch build for GPU training):

```bash
python -m pip install torch datasets transformers safetensors
```

Run the complete automatic pipeline from the project root:

```bash
python main.py
```

Checkpoint layout:

```text
checkpoints/
  pretrain/{latest.pt, best.pt, status.json}
  sft/{latest.pt, best.pt, status.json}
  grpo/{latest.pt, best.pt, status.json}
```

Each stage maintains only its `latest` and `best` checkpoints, plus a small status file used for stage detection and resume tracking.

## Export

Run:

```bash
python export.py
```

The exporter identifies the latest completed stage (`grpo`, `sft`, or `pretrain`) and exports that stage's `best` and `latest` checkpoints to:

```text
exports/<stage>/{latest,best}/
```

Each export contains Hugging Face-style `model.safetensors`, `config.json`, a `modeling_reasoning_lm.py` wrapper compatible with `trust_remote_code`, local `model.py` and `config.py` copies, and tokenizer files.

## Configuration

All tuning parameters live in `config.py`. Paths are relative for portability across machines. `micro_batch_size` and `grad_accum_steps` are configurable to match available GPU memory.
