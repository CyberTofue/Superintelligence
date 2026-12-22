# Superintelligence

A compact reasoning-focused language model and training pipeline built from scratch in PyTorch.

The model is a ~71.6M parameter decoder-only transformer designed for efficient small-model reasoning training:

- RMSNorm, SwiGLU (`d_ff=1536`), tied embeddings
- RoPE with `theta=100k`
- Grouped-query attention (`9` query heads, `3` KV heads) with QK-norm
- Hybrid attention: local sliding window (`1024`) on 3 of every 4 layers, full attention every 4th layer
- Logit soft-capping (`30`)
- Muon + AdamW hybrid optimizer, WSD LR schedule (warmup, stable, cooldown-to-zero)

## Pipeline

Training runs in three stages:

1. **Pretraining** — 20B tokens across a two-phase curriculum (10B general + 10B reasoning-heavy), streamed from 14 open datasets with weighted sampling, shuffle, retries, and deduplication.
2. **SFT** — GSM8K instruction tuning with Phi-3 chat template and prompt-token loss masking.
3. **GRPO** — GSM8K reasoning RL with verifiable answer rewards (`\boxed{...}`, `####`, numeric normalization), group advantages, clipping, and reference-model KL.

`main.py` automatically detects the latest completed stage from checkpoints and runs the next one, with automatic resume from interrupted `latest` checkpoints.

## Files

| File | Purpose |
|---|---|
| `main.py` | Entry point and automatic stage detection/resume |
| `config.py` | All model, optimizer, stage, and checkpoint settings |
| `tokenizer.py` | Phi-3 tokenizer loader |
| `data.py` | Streaming pretraining mixture + WikiText validation loader |
| `model.py` | Transformer architecture |
| `train.py` | Pretraining loop, Muon/AdamW, eval, sampling, checkpoints |
| `sft.py` | Supervised fine-tuning |
| `grpo.py` | GRPO reasoning post-training |
| `checkpoints.py` | Organized latest/best checkpoint + status helpers |
| `export.py` | Manual export of latest/best checkpoints from the latest completed stage |

## Quickstart

Install dependencies (with CUDA PyTorch compatible with your GPU; transformers ≥5 requires torch ≥2.6 for HF model loading):

```bash
python -m pip install torch datasets transformers safetensors
```

Run the automatic pipeline from the project root:

```bash
python main.py
```

Relative output layout:

```text
checkpoints/
  pretrain/{latest.pt, best.pt, status.json}
  sft/{latest.pt, best.pt, status.json}
  grpo/{latest.pt, best.pt, status.json}
```

Each stage keeps only its `latest` and `best` checkpoints, plus a small status file used for stage detection and resume.

## Export

Manually run:

```bash
python export.py
```

It detects the latest completed stage (`grpo` → `sft` → `pretrain`) and exports that stage's `best` and `latest` checkpoints to:

```text
exports/<stage>/{latest,best}/
```

Each export contains HF-style `model.safetensors`, `config.json`, `modeling_reasoning_lm.py` (`trust_remote_code`-compatible wrapper), local `model.py`/`config.py`, and tokenizer files.

## Notes

- Paths in `config.py` are relative, so the repo is portable across machines.
- Default micro-batch (`16 × 2048` with 32k vocab) produces large logits; reduce `micro_batch_size` and increase `grad_accum_steps` on smaller GPUs.
- `gitignore` excludes `checkpoints/`, `exports/`, caches, and `.env`.
