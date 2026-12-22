# Superintelligence

A modern reasoning-focused language model and full training stack built from scratch in PyTorch.

## Architecture

- 72.8M parameter deep-and-thin decoder-only transformer (20 layers, d_model 512, 8Q/2KV GQA)
- Sandwich RMSNorm (pre- and post-sublayer), SwiGLU, and tied embeddings
- Dual-base RoPE (theta 10k local / 100k global)
- Grouped-query attention with QK normalization and Value Residual connections
- Hybrid sliding-window (1024) and global attention (every 4th layer, including final layer)
- Native KV-cache support for fast generation and RL rollouts
- Final logit soft-capping (30.0)
- Moonlight-scaled Muon (with decoupled weight decay) + AdamW and a WSD schedule

## Training Pipeline

1. **Pretraining**: two-phase streamed, weighted mixture of general, math, code, and reasoning data with block-cached streaming and instant resume.
2. **Supervised Fine-Tuning**: GSM8K instruction tuning with prompt loss masking.
3. **Reasoning RL**: DAPO-enhanced GRPO (token-level loss, asymmetric Clip-Higher, dynamic sampling, batched KV-cached rollouts) on math and science reasoning tasks with verifiable rewards.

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
