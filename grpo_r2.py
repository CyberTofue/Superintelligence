from __future__ import annotations

import copy
import os
import random
import shutil
import time
import torch

from checkpoints import build_payload, read_status, save_payload, save_status, stage_handoff_path, stage_paths
from config import Config
from export import _strip_compile_prefix
from grpo import (
    _completion_logprobs_batch,
    _kl_k3,
    _prompt_stream,
    _sample_completion,
    _score_candidate_batch,
    _sync_tied_embeddings,
    evaluate_grpo,
)
from model import Model
from sft import effort_system_prompt
from tokenizer import load_tokenizer
from train import _lr_multiplier, build_adamw


def _sync_drive(path: str, drive_dir: str | None) -> None:
    if not drive_dir or not os.path.exists(drive_dir) or not os.path.exists(path):
        return
    dst = os.path.join(drive_dir, path)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(path, dst)
    print(f"[drive] synced {path}", flush=True)


@torch.no_grad()
def _chat_sanity_check(model: Model, tok, device: torch.device, label: str) -> None:
    was_tr = model.training
    try:
        model.eval()
        history = [{"role": "system", "content": effort_system_prompt("medium")}]
        turns = ("hi", "what is your name?", "what is 3 squared?", "now add 5 to that", "why is the sky blue?")
        parts = []
        for u in turns:
            history.append({"role": "user", "content": u})
            txt = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
            ids = tok(txt, add_special_tokens=False).input_ids[-1536:]
            out_ids = _sample_completion(model, tok, ids, 160, 0.0, device)
            rep = tok.decode(out_ids, skip_special_tokens=True).strip()
            clean = rep.split("</think>")[-1].strip() if "</think>" in rep else rep
            history.append({"role": "assistant", "content": clean})
            parts.append(f"{u} => {clean.replace(chr(10), ' ')[:80]}")
        print(f"[grpo_r2 chat {label}] " + " | ".join(parts), flush=True)
    finally:
        if was_tr:
            model.train()


def train_grpo_r2(
    cfg: Config,
    tok,
    device: torch.device | None = None,
    checkpoint: str | None = None,
    drive_dir: str | None = None,
) -> Model:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    steps = max(1, int(getattr(cfg, "grpo_r2_steps", 300)))
    lr = float(getattr(cfg, "grpo_r2_lr", 8e-6))
    min_lr = float(getattr(cfg, "grpo_r2_min_lr", 1e-6))
    warmup_steps = min(int(getattr(cfg, "grpo_r2_warmup_steps", 25)), steps)
    kl_coef = float(getattr(cfg, "grpo_r2_kl_coef", 0.03))
    eval_interval = int(getattr(cfg, "grpo_r2_eval_interval", 50))
    eval_samples = int(getattr(cfg, "grpo_r2_eval_samples", 64))
    save_interval = int(getattr(cfg, "grpo_r2_save_interval", 50))

    r2_cfg = copy.deepcopy(cfg)
    r2_cfg.grpo_steps = steps
    r2_cfg.grpo_lr = lr
    r2_cfg.grpo_min_lr = min_lr
    r2_cfg.grpo_warmup_steps = warmup_steps
    r2_cfg.grpo_kl_coef = kl_coef
    r2_cfg.grpo_eval_interval = eval_interval
    r2_cfg.grpo_eval_samples = eval_samples
    r2_cfg.grpo_gsm8k_weight = 0.65
    r2_cfg.grpo_math_weight = 0.35
    r2_cfg.grpo_openmath_weight = 0.0
    r2_cfg.grpo_arc_weight = 0.0
    r2_cfg.grpo_low_budget = 192
    r2_cfg.grpo_medium_budget = 448
    r2_cfg.grpo_high_budget = 640
    r2_cfg.grpo_max_new_tokens = 640
    r2_cfg.grpo_rollout_prompts = 12
    r2_cfg.grpo_temperature = 0.85
    r2_cfg.seed = int(cfg.seed) + 690

    torch.manual_seed(r2_cfg.seed)

    latest_path, best_path, _ = stage_paths(cfg, "grpo_r2")
    status = read_status(cfg, "grpo_r2")
    load_path = checkpoint
    if not load_path:
        handoff = stage_handoff_path(cfg, "polish")
        load_path = latest_path if os.path.exists(latest_path) else handoff

    start_step = 0
    best_metric = status.get("best_metric") if isinstance(status.get("best_metric"), (int, float)) else None
    latest_metric = status.get("latest_metric") if isinstance(status.get("latest_metric"), (int, float)) else None
    metric_name = status.get("metric_name")

    payload = torch.load(load_path, map_location=device, weights_only=False) if load_path and os.path.exists(load_path) else None
    if payload is not None:
        state = _strip_compile_prefix(payload["model"] if isinstance(payload, dict) and "model" in payload else payload)
        ckpt_cfg = payload.get("config") if isinstance(payload, dict) else None
        if isinstance(ckpt_cfg, dict) and ckpt_cfg.get("attn_res_blocks") is not None:
            r2_cfg.attn_res_blocks = int(ckpt_cfg["attn_res_blocks"])
        if not any(k.startswith("final_attn_res.") for k in state):
            r2_cfg.attn_res_blocks = 0
    else:
        state = None

    model = Model(r2_cfg).to(device)
    ref_model = Model(r2_cfg).to(device)
    optimizer = build_adamw(model, lr=r2_cfg.grpo_lr, weight_decay=0.0)

    if state is not None:
        model.load_state_dict(state, strict=True)
    if isinstance(payload, dict) and payload.get("stage") == "grpo_r2" and "ref_model" in payload and load_path == latest_path:
        ref_model.load_state_dict(_strip_compile_prefix(payload["ref_model"]), strict=True)
        if "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        start_step = int(payload.get("step", 0))
        metrics_prev = payload.get("metrics") or {}
        if isinstance(metrics_prev.get("best_val_acc"), (int, float)):
            best_metric = float(metrics_prev["best_val_acc"])
        print(f"[grpo_r2] resumed {latest_path} at step {start_step}", flush=True)
    else:
        ref_model.load_state_dict(model.state_dict())
        print(f"[grpo_r2] initialized from {load_path} (kl_coef={kl_coef})", flush=True)

    _sync_tied_embeddings(model)
    _sync_tied_embeddings(ref_model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    if start_step >= steps:
        save_status(
            cfg,
            "grpo_r2",
            complete=True,
            step=start_step,
            metric_name=metric_name or "val_acc",
            latest_metric=latest_metric,
            best_metric=best_metric,
        )
        return model

    min_ratio = r2_cfg.grpo_min_lr / r2_cfg.grpo_lr if r2_cfg.grpo_lr > 0 else 1.0
    tau_pos = float(getattr(r2_cfg, "grpo_tau_pos", 1.0))
    tau_neg = float(getattr(r2_cfg, "grpo_tau_neg", 1.05))
    max_resample_factor = max(1, getattr(r2_cfg, "grpo_max_resample_factor", 8))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    stream_epoch = start_step + 17
    prompt_iter = iter(_prompt_stream(r2_cfg, seed_offset=stream_epoch))
    effort_rng = random.Random(r2_cfg.seed + start_step + 99)
    max_prompt = max(1, r2_cfg.max_seq_len - min(r2_cfg.grpo_max_new_tokens, r2_cfg.max_seq_len - 1))

    t0 = time.time()
    model.train()
    for step in range(start_step + 1, steps + 1):
        mult = _lr_multiplier(step, steps, warmup_steps, min_ratio)
        for group in optimizer.param_groups:
            group["lr"] = r2_cfg.grpo_lr * mult
        optimizer.zero_grad(set_to_none=True)

        reward_sum = 0.0
        reward_count = 0
        loss_sum = 0.0
        active_groups = []
        max_attempts = r2_cfg.grpo_prompts_per_step * max_resample_factor
        rollout_prompts = max(1, int(getattr(r2_cfg, "grpo_rollout_prompts", 8)))
        attempts_used = 0
        while len(active_groups) < r2_cfg.grpo_prompts_per_step and attempts_used < max_attempts:
            batch_p = min(rollout_prompts, max_attempts - attempts_used)
            candidates = []
            for _ in range(batch_p):
                try:
                    question, answer = next(prompt_iter)
                except StopIteration:
                    stream_epoch += 1
                    prompt_iter = iter(_prompt_stream(r2_cfg, seed_offset=stream_epoch))
                    question, answer = next(prompt_iter)
                effort = effort_rng.choices(("low", "medium", "high"), weights=(0.2, 0.5, 0.3), k=1)[0]
                prompt_text = tok.apply_chat_template(
                    [{"role": "system", "content": effort_system_prompt(effort)}, {"role": "user", "content": question}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                prompt_ids = tok(prompt_text, add_special_tokens=False).input_ids[-max_prompt:]
                candidates.append((prompt_ids, answer, effort))
            attempts_used += len(candidates)
            needed = r2_cfg.grpo_prompts_per_step - len(active_groups)
            accepted, b_rsum, b_rcnt = _score_candidate_batch(model, ref_model, tok, candidates, needed, r2_cfg, device)
            reward_sum += b_rsum
            reward_count += b_rcnt
            active_groups.extend(accepted)

        total_tokens = sum(int(old_logp.numel()) for _, rollouts, _ in active_groups for _, old_logp, _, _, _ in rollouts)
        total_seqs = sum(len(rollouts) for _, rollouts, _ in active_groups)
        if total_tokens > 0 and total_seqs > 0:
            for prompt_ids, rollouts, advantages in active_groups:
                comp_list = [r[0] for r in rollouts]
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    new_logps = _completion_logprobs_batch(model, prompt_ids, comp_list, device)
                    group_loss = torch.zeros((), dtype=torch.float32, device=device)
                    for new_logp, (_, old_logp, ref_logp, _, _), adv in zip(new_logps, rollouts, advantages):
                        if new_logp.numel() == 0:
                            continue
                        adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
                        kl_tok = _kl_k3(new_logp, ref_logp)
                        ratio = torch.exp((new_logp - old_logp).clamp(min=-20.0, max=20.0))
                        tau = tau_pos if adv >= 0.0 else tau_neg
                        pg_tok = -(4.0 / tau) * torch.sigmoid(tau * (ratio - 1.0)) * adv_t
                        seq_loss = pg_tok.mean() + r2_cfg.grpo_kl_coef * kl_tok.mean()
                        loss_piece = seq_loss / total_seqs
                        loss_sum += float(seq_loss.item())
                        group_loss = group_loss + loss_piece
                if group_loss.requires_grad:
                    group_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), r2_cfg.grad_clip)
            optimizer.step()

        avg_reward = reward_sum / max(1, reward_count)
        avg_loss = loss_sum / max(1, total_seqs)
        metrics = {"reward": avg_reward, "loss": avg_loss}
        if best_metric is not None:
            metrics["best_val_acc"] = best_metric

        if step == 1 or step % 5 == 0 or step == steps:
            print(
                f"grpo_r2 step {step}/{steps} | reward {avg_reward:.4f} | loss {avg_loss:.4f} | "
                f"groups {len(active_groups)}/{r2_cfg.grpo_prompts_per_step} | lr {optimizer.param_groups[0]['lr']:.2e} | {time.time() - t0:.1f}s",
                flush=True,
            )

        if eval_interval > 0 and (step % eval_interval == 0 or step == steps):
            val_acc, eval_scores = evaluate_grpo(model, r2_cfg, tok, device)
            if val_acc == val_acc:
                parts = [f"val_acc {val_acc:.4f}"] + [f"{k} {v:.4f}" for k, v in sorted(eval_scores.items())]
                print(f"[grpo_r2 eval step {step}] " + " | ".join(parts), flush=True)
                metric_name = "val_acc"
                latest_metric = val_acc
                metrics["val_acc"] = val_acc
                metrics.update(eval_scores)
                if best_metric is None or val_acc > best_metric:
                    best_metric = val_acc
                    metrics["best_val_acc"] = best_metric
                    save_payload(
                        best_path,
                        build_payload(r2_cfg, "grpo_r2", step, model, complete=False, metrics=metrics, ref_model=ref_model.state_dict(), optimizer=optimizer.state_dict()),
                    )
                    _sync_drive(best_path, drive_dir)
            _chat_sanity_check(model, tok, device, f"step {step}")

        if save_interval > 0 and step % save_interval == 0 and step != steps:
            save_payload(
                latest_path,
                build_payload(r2_cfg, "grpo_r2", step, model, complete=False, metrics=metrics, ref_model=ref_model.state_dict(), optimizer=optimizer.state_dict()),
            )
            save_status(
                cfg,
                "grpo_r2",
                complete=False,
                step=step,
                metric_name=metric_name or "reward",
                latest_metric=latest_metric if latest_metric is not None else avg_reward,
                best_metric=best_metric,
            )
            _sync_drive(latest_path, drive_dir)

        if step == steps:
            if best_metric is None:
                metric_name = "reward"
                latest_metric = avg_reward
                best_metric = avg_reward
                save_payload(
                    best_path,
                    build_payload(r2_cfg, "grpo_r2", step, model, complete=False, metrics=metrics, ref_model=ref_model.state_dict(), optimizer=optimizer.state_dict()),
                )
                _sync_drive(best_path, drive_dir)
            elif latest_metric is None:
                latest_metric = avg_reward
            save_payload(
                latest_path,
                build_payload(r2_cfg, "grpo_r2", step, model, complete=True, metrics=metrics, ref_model=ref_model.state_dict(), optimizer=optimizer.state_dict()),
            )
            save_status(
                cfg,
                "grpo_r2",
                complete=True,
                step=step,
                metric_name=metric_name or "reward",
                latest_metric=latest_metric,
                best_metric=best_metric,
            )
            _sync_drive(latest_path, drive_dir)

    return model


def run_grpo_r2(
    base_ckpt: str | None = None,
    out_dir: str | None = None,
    steps: int | None = None,
    lr: float | None = None,
    min_lr: float | None = None,
    warmup_steps: int | None = None,
    kl_coef: float | None = None,
    eval_interval: int | None = None,
    eval_samples: int | None = None,
    save_interval: int | None = None,
    drive_dir: str | None = None,
) -> str:
    cfg = Config()
    if out_dir is not None:
        cfg.grpo_r2_output = os.path.join(out_dir, "latest.pt")
    if steps is not None:
        cfg.grpo_r2_steps = steps
    if lr is not None:
        cfg.grpo_r2_lr = lr
    if min_lr is not None:
        cfg.grpo_r2_min_lr = min_lr
    if warmup_steps is not None:
        cfg.grpo_r2_warmup_steps = warmup_steps
    if kl_coef is not None:
        cfg.grpo_r2_kl_coef = kl_coef
    if eval_interval is not None:
        cfg.grpo_r2_eval_interval = eval_interval
    if eval_samples is not None:
        cfg.grpo_r2_eval_samples = eval_samples
    if save_interval is not None:
        cfg.grpo_r2_save_interval = save_interval
    tok = load_tokenizer(max_vocab=cfg.vocab_size, data_dir=cfg.data_dir)
    train_grpo_r2(cfg, tok, checkpoint=base_ckpt, drive_dir=drive_dir)
    latest_path, _, _ = stage_paths(cfg, "grpo_r2")
    return latest_path


if __name__ == "__main__":
    import sys
    cfg = Config()
    if len(sys.argv) > 1:
        checkpoint = sys.argv[1]
    else:
        latest_r2, _, _ = stage_paths(cfg, "grpo_r2")
        handoff = stage_handoff_path(cfg, "polish")
        checkpoint = latest_r2 if os.path.exists(latest_r2) else (handoff if os.path.exists(handoff) else cfg.resume_path)
    train_grpo_r2(cfg, load_tokenizer(max_vocab=cfg.vocab_size, data_dir=cfg.data_dir), checkpoint=checkpoint)
