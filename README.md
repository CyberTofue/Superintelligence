# Superintelligence 1

The first release in the **Superintelligence** ecosystem — a frontier 70M-class reasoning language model and full training stack built from scratch in PyTorch.

**Superintelligence 1** (72.9M) is the starting foundation of a progressive scaling line (`Superintelligence 1 → 2 → 3 → 4`, spanning 70M, 150M, 350M, and 1B+ reasoning models).

## Architecture

- 72.9M parameter deep-and-thin decoder-only transformer (20 layers, d_model 512, 8Q/2KV GQA)
- Sandwich RMSNorm (pre- and post-sublayer), SwiGLU, and tied embeddings
- Dual-base shared RoPE (theta 10k local / 100k global)
- Grouped-query attention with QK normalization, Value Residual connections, and head-specific Gated Attention
- Hybrid sliding-window (1024) and global attention (every 4th layer, including final layer) with intra-document causal masking during packed pretraining
- Native KV-cache support for fast generation and RL rollouts
- Final logit soft-capping (30.0)
- Moonlight-scaled Muon (with decoupled weight decay) + AdamW and a WSD schedule

## Training Pipeline

1. **Pretraining**: two-phase streamed, weighted mixture of general, math, code, and reasoning data with local `data/` caching, intra-document attention and boundary loss masking, and instant resume.
2. **Supervised Fine-Tuning**: multi-domain reasoning SFT (GSM8K, Hendrycks MATH, OpenMathReasoning CoT, AI2 ARC) in a unified `\boxed{}` format with prompt loss masking and held-out validation checkpointing.
3. **Reasoning RL**: Dr. GRPO + DAPO (unbiased zero-mean advantages, global token-level loss, asymmetric Clip-Higher, dynamic sampling, batched KV-cached rollouts, accuracy + format rewards, held-out GSM8K/MATH/ARC + WikiText-103 eval).

## Project Structure

| File | Purpose |
|---|---|
| `main.py` | Entry point and automatic stage orchestration |
| `config.py` | Model, optimizer, and training configuration |
| `tokenizer.py` | Phi-3 tokenizer loader with local `data/` caching |
| `data.py` | Streaming data mixture, local caching, and validation loader |
| `model.py` | Transformer architecture |
| `train.py` | Pretraining, optimization, evaluation, and sampling |
| `sft.py` | Multi-domain reasoning supervised fine-tuning |
| `grpo.py` | Dr. GRPO + DAPO reasoning post-training |
| `checkpoints.py` | Checkpoint saving, loading, and stage tracking |
| `export.py` | Hugging Face export |

## Quickstart

Clone the repository:

```bash
git clone https://github.com/CyberTofue/Superintelligence.git
cd Superintelligence
```

Install dependencies (use a CUDA-enabled PyTorch build for GPU training):

```bash
python -m pip install torch datasets transformers safetensors
```

Optional: set `HF_TOKEN` for higher Hugging Face Hub rate limits and faster dataset downloads.

Run from the project root:

```bash
python main.py
```

All downloaded datasets, stream caches, manifests, and tokenizer files are stored under `data/` and reused across runs.

## Export

```bash
python export.py
```

Exports the latest completed checkpoint in Hugging Face format, ready for inference and `trust_remote_code` loading.

## Configuration

All tuning parameters live in `config.py`. Paths are relative for portability across machines.
