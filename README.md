<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo.svg?v=3" />
    <img src="assets/logo.svg?v=3" alt="Superintelligence" width="84" />
  </picture>
</p>

<h1 align="center">Superintelligence 1</h1>

<p align="center">
  A 72.9M reasoning language model with a state-of-the-art architecture, built from scratch in PyTorch.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab" alt="Python" />
  <img src="https://img.shields.io/badge/pytorch-2.4%2B-ee4c2c" alt="PyTorch" />
  <img src="https://img.shields.io/badge/params-72.9M-d97706" alt="Params" />
  <img src="https://img.shields.io/badge/context-2K-0284c7" alt="Context" />
  <img src="https://img.shields.io/badge/license-Apache--2.0-65a30d" alt="License" />
</p>

<p align="center">
  Superintelligence 1 is the first model in the Superintelligence ecosystem, with each model designed to reach the reasoning frontier for its size.
</p>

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
git clone https://github.com/CyberTofue/Superintelligence-1.git
cd Superintelligence-1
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
