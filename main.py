"""Pipeline entry point that detects the current training stage, resumes it, and advances automatically."""

import os
import time
import torch
from checkpoints import stage_complete, stage_handoff_path, stage_paths
from config import Config
from grpo import train_grpo
from sft import train_sft
from tokenizer import load_tokenizer
from train import train

def main():
    start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Config()
    tokenizer = load_tokenizer()

    print(f"Initialized: {(time.time() - start) * 1000:.2f} ms | device: {device}")
    print("―" * 22)

    if stage_complete(cfg, "grpo"):
        print("Stage: done (grpo checkpoint exists)")
    elif stage_complete(cfg, "sft"):
        print("Stage: grpo")
        latest_grpo, _, _ = stage_paths(cfg, "grpo")
        checkpoint = latest_grpo if os.path.exists(latest_grpo) else stage_handoff_path(cfg, "sft")
        train_grpo(cfg, tokenizer, device, checkpoint=checkpoint)
    elif stage_complete(cfg, "pretrain"):
        print("Stage: sft")
        latest_sft, _, _ = stage_paths(cfg, "sft")
        checkpoint = latest_sft if os.path.exists(latest_sft) else stage_handoff_path(cfg, "pretrain")
        train_sft(cfg, tokenizer, device, checkpoint=checkpoint)
    else:
        print("Stage: pretrain")
        resume = cfg.resume_path
        if not resume:
            latest_pretrain, _, _ = stage_paths(cfg, "pretrain")
            if os.path.exists(latest_pretrain):
                resume = latest_pretrain
        train(cfg, tok=tokenizer, device=device, resume_path=resume)

if __name__ == "__main__":
    main()