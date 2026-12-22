# Superintelligence

A modern reasoning-focused language model and full training stack built from scratch in PyTorch.

## Architecture

- 71.6M parameter decoder-only transformer
- RMSNorm, SwiGLU, and tied embeddings
- RoPE with theta 100k
- Grouped-query attention with QK normalization
- Hybrid sliding-window and global attention
- Logit soft-capping
- Muon and AdamW optimization with a WSD schedule

## Training Pipeline

1. **Pretraining**: streamed, weighted mixture of general and reasoning data.
2. **Supervised Fine-Tuning**: GSM8K instruction tuning with prompt loss masking.
3. **Reasoning RL**: GRPO on math and science reasoning tasks with verifiable rewards.

## Project Structure

| File | Purpose |
|---|---|
| `main.py` | Entry point and automatic stage orchestration |
| `config.py` | Model, optimizer, and training configuration |
| `tokenizer.py` | Phi-3 tokenizer loader |
| `data.py` | Streaming data mixture and validation loader |
| `model.py` | Transformer architecture |
| `train.py` | Pretraining, optimization, evaluation, and sampling |
| `sft.py` | Supervised fine-tuning |
| `grpo.py` | GRPO reasoning post-training |
| `checkpoints.py` | Checkpoint saving, loading, and stage tracking |
| `export.py` | Hugging Face export |

## Quickstart

Install dependencies (use a CUDA-enabled PyTorch build for GPU training):

```bash
python -m pip install torch datasets transformers safetensors
```

Run from the project root:

```bash
python main.py
```

## Export

```bash
python export.py
```

Exports the latest completed checkpoint in Hugging Face format, ready for inference and `trust_remote_code` loading.

## Configuration

All tuning parameters live in `config.py`. Paths are relative for portability across machines.
