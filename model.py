"""Decoder-only transformer architecture with GQA, QK-norm, RoPE, SwiGLU, and hybrid sliding-window attention."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return normed.to(dtype=x.dtype) * self.weight

class RoPE(nn.Module):
    def __init__(self, dim: int, max_seq_len: int, theta: float = 100_000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(self, x: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
        T = x.shape[-2]
        if pos_offset + T > self.cos.shape[0]:
            raise ValueError(f"position range [{pos_offset}, {pos_offset + T}) exceeds max_seq_len {self.cos.shape[0]}")
        cos = self.cos[pos_offset : pos_offset + T].to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
        sin = self.sin[pos_offset : pos_offset + T].to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
        half = x.shape[-1] // 2
        rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return x * cos + rotated * sin

class Attention(nn.Module):
    def __init__(self, cfg: Config, local: bool = False):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout
        self.window = cfg.sliding_window if local else 0

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

        self.rope = RoPE(self.head_dim, cfg.max_seq_len, theta=cfg.rope_theta)
        self.q_norm = RMSNorm(self.head_dim) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if cfg.qk_norm else nn.Identity()

    def forward(self, x: torch.Tensor, pos_offset: int = 0, local_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.rope(self.q_norm(q), pos_offset=pos_offset)
        k = self.rope(self.k_norm(k), pos_offset=pos_offset)

        drop_p = self.dropout if self.training else 0.0
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        attn_mask = local_mask if self.window else None
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=attn_mask is None, dropout_p=drop_p
        )

        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(y)

class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

class Block(nn.Module):
    def __init__(self, cfg: Config, local: bool = False):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg, local=local)
        self.mlp_norm = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, pos_offset: int = 0, local_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.drop(self.attn(self.attn_norm(x), pos_offset=pos_offset, local_mask=local_mask))
        x = x + self.drop(self.mlp(self.mlp_norm(x)))
        return x

class Model(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embed_drop = nn.Dropout(cfg.dropout)
        local_pattern = cfg.sliding_window > 0 and cfg.global_attention_every > 1
        self.layers = nn.ModuleList([
            Block(cfg, local=local_pattern and (i + 1) % cfg.global_attention_every != 0)
            for i in range(cfg.n_layers)
        ])
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self._init_weights()
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        residual_std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for name, param in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(param, mean=0.0, std=residual_std)

    def forward(self, input_ids: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
        if pos_offset + input_ids.shape[1] > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence end {pos_offset + input_ids.shape[1]} exceeds max_seq_len {self.cfg.max_seq_len}"
            )
        x = self.embed_drop(self.tok_emb(input_ids))
        T = input_ids.shape[1]
        local_mask = None
        if self.cfg.sliding_window > 0 and self.cfg.global_attention_every > 1 and T > self.cfg.sliding_window:
            pos = torch.arange(T, device=x.device)
            local_mask = (pos[None, :] <= pos[:, None]) & (
                pos[None, :] >= pos[:, None] - (self.cfg.sliding_window - 1)
            )
        for layer in self.layers:
            x = layer(x, pos_offset=pos_offset, local_mask=local_mask)
        logits = self.lm_head(self.norm(x))
        cap = self.cfg.logit_softcap
        if cap > 0:
            logits = (torch.tanh(logits.float() / cap) * cap).to(logits.dtype)
        return logits