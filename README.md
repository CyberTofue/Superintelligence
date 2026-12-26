<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo.svg?v=3" />
    <img src="assets/logo.svg?v=3" alt="Superintelligence" width="84" />
  </picture>
</p>

<h1 align="center">Superintelligence 1</h1>

<p align="center">
  72.9M SOTA frontier reasoning language model.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab" alt="Python" />
  <img src="https://img.shields.io/badge/pytorch-2.4%2B-ee4c2c" alt="PyTorch" />
  <img src="https://img.shields.io/badge/params-72.9M-d97706" alt="Params" />
  <img src="https://img.shields.io/badge/context-2K-0284c7" alt="Context" />
  <img src="https://img.shields.io/badge/license-Apache--2.0-65a30d" alt="License" />
  <a href="https://huggingface.co/plasmova/Superintelligence-1"><img src="https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000" alt="Hugging Face" /></a>
</p>

<p align="center">
  Superintelligence 1 is a SOTA sub-100M frontier reasoning language model and the first release in the Superintelligence ecosystem, setting the reasoning frontier for its size.
</p>

## Benchmarks

Superintelligence 1 (`v1.1.0`, 72.9M params, 20B tokens) sets the **SOTA sub-100M reasoning frontier**, beating every major open model under 400M on GSM8K math reasoning as well as classic 7B to 175B models (including `LLaMA-1 13B`, `Llama-2 7B`, `LaMDA 137B`, and `GPT-3 175B`). Single-answer scores are shown below; 8-try voting reaches **23.6%** on GSM8K and **7.2%** on MATH-500.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bench-gsm8k-dark.png?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/bench-gsm8k.png?v=2" />
    <img src="assets/bench-gsm8k.png?v=2" alt="Math Reasoning GSM8K Benchmark" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bench-science-dark.png?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/bench-science.png?v=2" />
    <img src="assets/bench-science.png?v=2" alt="Science and Hard Reasoning Benchmarks" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bench-general-dark.png?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/bench-general.png?v=2" />
    <img src="assets/bench-general.png?v=2" alt="General Knowledge and Commonsense Benchmarks" width="100%" />
  </picture>
</p>

| Benchmark | Superintelligence 1 (72.9M) | Notable Larger & Peer Models Beaten |
| :--- | :---: | :--- |
| **GSM8K** | **19.0%** *(23.6% with 8-try voting)* | `Gemma 3 270M` (1.4%), `SmolLM2 135M` (1.4%), `MobileLLM-R1 140M` (3.0% / 16.3%), `SmolLM2 360M` (7.4%), `LLaMA-1 7B` (11.0%), `LaMDA 137B` (14.3%), `Llama-2 7B` (14.6%), `GPT-3 175B` (15.6%), `LLaMA-1 13B` (17.8%) |
| **MATH-500** | **4.0%** *(7.2% with 8-try voting)* | `MobileLLM-R1 140M Base` (4.6%, with voting; 19.0% pass@8) |
| **SciQ** | **79.4%** | `OPT-350M` (70.2%), `Pythia 70M` (56.4%), `OPT-125M` (55.2%), `GPT-Neo 125M` (55.0%) |
| **ARC-Easy** | **47.5%** | `GPT-2 124M` (43.8%), `Pythia 160M` (43.2%), `OPT-125M` (40.3%), `GPT-Neo 125M` (38.5%), `Pythia 70M` (36.0%) |
| **ARC-Challenge** | **27.3%** | `Pythia 410M` (24.2%), `OPT-350M` (24.0% / 25.7%), `Pythia 160M` (23.1%), `GPT-2 124M` (22.7%), `OPT-125M` (22.7%), `Pythia 70M` (21.8%) |
| **HellaSwag** | **31.8%** | `OPT-125M` (31.3%), `GPT-2 124M` (31.1%), `Pythia 160M` (30.2%) |
| **PIQA** | **58.7%** | `Pythia 70M` (53.2%) |
| **WinoGrande** | **50.9%** | `OPT-125M` (50.3%), `GPT-Neo 125M` (49.1%), `GPT-2 124M` (48.5%) |

### Reproduce Benchmarks

```bash
pip install lm-eval accelerate
lm_eval --model hf \
  --model_args pretrained=plasmova/Superintelligence-1,trust_remote_code=True,dtype=bfloat16 \
  --tasks arc_easy,arc_challenge,hellaswag,piqa,winogrande,sciq \
  --batch_size 64
```

## Architecture

- 72.9M parameter deep-and-thin decoder-only transformer (20 layers, d_model 512, 8Q/2KV GQA, 2048 context)
- Block Attention Residuals (Block AttnRes across 5 depth blocks) replacing fixed residual addition with learned depth-wise softmax attention
- Sandwich RMSNorm (pre- and post-sublayer), SwiGLU (d_ff 1408), and tied embeddings
- Dual-base shared RoPE (theta 10k local / 100k global)
- Grouped-query attention with QK normalization, Value Residual connections, and head-specific Gated Attention
- Hybrid sliding-window (1024) and global attention (every 4th layer, including final layer) with fused intra-document FlexAttention masking
- Native KV-cache support for fast generation and RL rollouts
- Final logit soft-capping (30.0)
- NorMuon (neuron-wise normalized) with Polar Switch (PS2-55) orthogonalization and Cautious Weight Decay + fused AdamW, `1-sqrt` WSD schedule, and native multi-GPU DDP (`torchrun`) support

## Training Pipeline

1. **Pretraining**: 20B tokens across a 70/30 two-phase curriculum of general, educational, raw code, math, and reasoning data with local `data/` caching, intra-document attention and boundary loss masking, background prefetching, DDP scaling, and instant resume.
2. **Supervised Fine-Tuning**: concise-CoT and multi-turn chat distillation (OpenMathInstruct-2, MetaMathQA, GSM8K, Hendrycks MATH, SciQ, OpenCodeReasoning, AI2 ARC, plus Llama-Nemotron Chat and SmolTalk2) supporting native `<think>...</think>` reasoning effort levels (`none`, `low`, `medium`, `high`) with length-sorted microbatching, zero weight decay, per-turn assistant loss masking, held-out validation checkpointing, and live greedy benchmark evals.
3. **Reasoning RL**: budget-aware SAPO (Soft Adaptive Policy Optimization) + Dr. GRPO + DAPO (smooth asymmetric temperature-gated trust regions, per-sequence normalized loss, strict accuracy-only dynamic sampling, parallel multi-prompt KV-cached rollouts, effort-budget rewards, held-out GSM8K/MATH/ARC + WikiText-103 eval).
4. **v1.1.0 Multi-Turn Polish + Round 2 RL**: KL-anchored multi-turn chat and reasoning polish (`polish.py`) followed by a second round of verifiable math + science RL (`grpo_r2.py`), fixing multi-turn attention/stopping behavior and lifting GSM8K (`+1.44%` pass@1 / `+1.59%` maj@8), MATH-500 (`+1.00%` maj@8 / `+2.00%` maj@4 / `+1.20%` pass@8), WinoGrande (`+1.50%`), ARC-Challenge (`+0.68%`), ARC-Easy (`+0.17%`), HellaSwag (`+0.16%`), and WikiText-103 loss.

## Reasoning Effort Levels

Control reasoning depth at inference time via the system prompt:

- `Reasoning effort: none` (direct final answer with empty `<think></think>`)
- `Reasoning effort: low` (concise reasoning)
- `Reasoning effort: medium` (balanced step-by-step reasoning)
- `Reasoning effort: high` (extended multi-step reasoning)

## Project Structure

| File | Purpose |
|---|---|
| `main.py` | Entry point, DDP setup, and automatic stage orchestration |
| `config.py` | Model, optimizer, effort-budget, and training configuration |
| `tokenizer.py` | Phi-3 tokenizer loader with local `data/` caching |
| `data.py` | Streaming data mixture, local caching, prefetching, and validation loader |
| `model.py` | Transformer architecture with Block AttnRes, FlexAttention, and KV cache |
| `train.py` | Single-GPU / DDP pretraining, NorMuon Polar Switch + CWD, `1-sqrt` WSD, eval, and sampling |
| `sft.py` | Effort-bucketed concise CoT and multi-turn chat SFT with length-sorted batching |
| `grpo.py` | Budget-aware SAPO + Dr. GRPO + DAPO reasoning post-training |
| `polish.py` | KL-anchored multi-turn chat and reasoning polish (`v1.1.0`) |
| `grpo_r2.py` | Round 2 verifiable math and science SAPO/GRPO RL (`v1.1.0`) |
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

Run on a single GPU:

```bash
python main.py
```

Run multi-GPU pretraining with DDP:

```bash
torchrun --nproc_per_node=8 main.py
```

All downloaded datasets, stream caches, manifests, and tokenizer files are stored under `data/` and reused across runs.

## Serving

### vLLM

Install the official Superintelligence vLLM plugin (supports Superintelligence 1 through 4):

```bash
pip install git+https://github.com/CyberTofue/superintelligence-vllm.git
vllm serve plasmova/Superintelligence-1 --trust-remote-code --dtype bfloat16
```

### llama.cpp and Ollama

Pre-quantized GGUF weights (`F16`, `Q8_0`, `Q4_K_M`) are available at [plasmova/Superintelligence-1-GGUF](https://huggingface.co/plasmova/Superintelligence-1-GGUF). Native GGUF conversion and C++ inference are supported on the [`superintelligence`](https://github.com/CyberTofue/llama.cpp/tree/superintelligence) branch of `llama.cpp`:

```bash
git clone -b superintelligence https://github.com/CyberTofue/llama.cpp.git
cd llama.cpp
cmake -B build && cmake --build build --config Release -j
python convert_hf_to_gguf.py plasmova/Superintelligence-1 --remote --outfile superintelligence-1-f16.gguf --outtype f16
./build/bin/llama-quantize superintelligence-1-f16.gguf superintelligence-1-q4_k_m.gguf Q4_K_M
./build/bin/llama-cli -m superintelligence-1-q4_k_m.gguf -sys "Reasoning effort: medium"
```

## Export

```bash
python export.py
```

Exports the latest completed checkpoint in Hugging Face format, ready for inference and `trust_remote_code` loading.

## Configuration

All tuning parameters live in `config.py`. Paths are relative for portability across machines.
