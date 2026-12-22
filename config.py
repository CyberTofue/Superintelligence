from dataclasses import dataclass

@dataclass
class Config:

    vocab_size: int = 32064
    d_model: int = 512
    n_layers: int = 20
    n_heads: int = 8
    n_kv_heads: int = 2
    d_ff: int = 1408
    max_seq_len: int = 2048
    rope_theta: float = 100_000.0
    rope_local_theta: float = 10_000.0
    sliding_window: int = 1024
    global_attention_every: int = 4
    logit_softcap: float = 30.0
    tie_embeddings: bool = True
    qk_norm: bool = True
    sandwich_norm: bool = True
    value_residual: bool = True
    gated_attention: bool = True

    dropout: float = 0.0
    weight_decay: float = 0.1
    grad_clip: float = 1.0

    micro_batch_size: int = 16
    grad_accum_steps: int = 4
    lr: float = 6e-4
    min_lr: float = 6e-5
    muon_lr: float = 6e-4
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    muon_weight_decay: float = 0.1
    warmup_steps: int = 2000
    cooldown_fraction: float = 0.1
    phase1_fraction: float = 0.7
    total_tokens: int = 20_000_000_000

    log_interval: int = 10
    eval_interval: int = 500
    eval_steps: int = 4
    sample_interval: int = 500
    sample_tokens: int = 64
    sample_prompt: str = "The"

    save_interval: int = 500
    compile_model: bool = True
    prefetch_batches: int = 8
    reset_optimizer_at_phase: bool = False
    data_dir: str = "data"
    ckpt_dir: str = "checkpoints"
    export_dir: str = "exports"
    pretrain_output: str = "checkpoints/pretrain/latest.pt"
    resume_path: str | None = None

    sft_steps: int = 400
    sft_lr: float = 1e-4
    sft_min_lr: float = 1e-5
    sft_warmup_steps: int = 40
    sft_eval_interval: int = 50
    sft_eval_steps: int = 8
    sft_save_interval: int = 50
    sft_gsm8k_weight: float = 0.35
    sft_math_weight: float = 0.25
    sft_openmath_weight: float = 0.25
    sft_arc_weight: float = 0.15
    sft_output: str = "checkpoints/sft/latest.pt"

    grpo_steps: int = 200
    grpo_prompts_per_step: int = 4
    grpo_group_size: int = 8
    grpo_lr: float = 1e-5
    grpo_min_lr: float = 1e-6
    grpo_warmup_steps: int = 20
    grpo_kl_coef: float = 0.01
    grpo_clip_eps: float = 0.2
    grpo_clip_eps_high: float = 0.28
    grpo_format_reward: float = 0.1
    grpo_max_new_tokens: int = 256
    grpo_temperature: float = 0.8
    grpo_max_resample_factor: int = 4
    grpo_eval_interval: int = 25
    grpo_eval_samples: int = 32
    grpo_gsm8k_weight: float = 0.4
    grpo_math_weight: float = 0.25
    grpo_openmath_weight: float = 0.15
    grpo_arc_weight: float = 0.2
    grpo_save_interval: int = 25
    grpo_output: str = "checkpoints/grpo/latest.pt"

    seed: int = 1337
