import os
import re
import time
import torch
import torch.nn.functional as F
from datasets import load_dataset
from checkpoints import build_payload, read_status, save_payload, save_status, stage_handoff_path, stage_paths
from config import Config
from model import Model
from train import _lr_multiplier, _strip_compile_prefix, build_adamw, load_model_checkpoint


def _clean_answer(answer: str) -> str:
    return re.sub(r"<<[^>]*>>", "", answer).strip()


def format_sft_example(question: str, answer: str, tok, max_seq_len: int) -> tuple[list[int], list[int]]:
    prompt_text = tok.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
    )
    full_text = tok.apply_chat_template(
        [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
        tokenize=False,
        add_generation_prompt=False,
    )
    prompt_ids = tok(prompt_text, add_special_tokens=False).input_ids
    full_ids = tok(full_text, add_special_tokens=False).input_ids
    if full_ids[: len(prompt_ids)] != prompt_ids:
        answer_ids = tok(answer, add_special_tokens=False).input_ids
        eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
        full_ids = prompt_ids + answer_ids + eos
    prompt_len = min(len(prompt_ids), len(full_ids))
    full_ids = full_ids[:max_seq_len]
    labels = ([-100] * prompt_len + full_ids[prompt_len:])[: len(full_ids)]
    return full_ids, labels


def _sft_batches(cfg: Config, tok, seed_offset: int = 0):
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if pad_id is None:
        raise ValueError("Tokenizer must define pad_token_id or eos_token_id")
    cache_dir = os.path.join(cfg.data_dir, "datasets")
    os.makedirs(cache_dir, exist_ok=True)
    base_ds = load_dataset("openai/gsm8k", name="main", split="train", cache_dir=cache_dir)
    epoch = 0
    while True:
        ds = base_ds.shuffle(seed=cfg.seed + seed_offset + epoch)
        epoch += 1
        buf_ids, buf_labels = [], []
        for ex in ds:
            ids, labels = format_sft_example(ex["question"], _clean_answer(ex["answer"]), tok, cfg.max_seq_len)
            if len(ids) < 2 or not any(label != -100 for label in labels[1:]):
                continue
            buf_ids.append(ids)
            buf_labels.append(labels)
            if len(buf_ids) == cfg.micro_batch_size:
                max_len = max(len(seq) for seq in buf_ids)
                xb = torch.full((len(buf_ids), max_len), pad_id, dtype=torch.long)
                yb = torch.full((len(buf_ids), max_len), -100, dtype=torch.long)
                for i, (seq_ids, seq_labels) in enumerate(zip(buf_ids, buf_labels)):
                    xb[i, : len(seq_ids)] = torch.tensor(seq_ids, dtype=torch.long)
                    yb[i, : len(seq_labels)] = torch.tensor(seq_labels, dtype=torch.long)
                yield xb, yb
                buf_ids, buf_labels = [], []
        if buf_ids:
            max_len = max(len(seq) for seq in buf_ids)
            xb = torch.full((len(buf_ids), max_len), pad_id, dtype=torch.long)
            yb = torch.full((len(buf_ids), max_len), -100, dtype=torch.long)
            for i, (seq_ids, seq_labels) in enumerate(zip(buf_ids, buf_labels)):
                xb[i, : len(seq_ids)] = torch.tensor(seq_ids, dtype=torch.long)
                yb[i, : len(seq_labels)] = torch.tensor(seq_labels, dtype=torch.long)
            yield xb, yb


def save_sft_checkpoint(path: str, step: int, tokens_seen: int, model: Model, optimizer: torch.optim.Optimizer, cfg: Config, *, stage: str = "sft", complete: bool = False, metrics: dict | None = None) -> None:
    payload = build_payload(
        cfg, stage, step, model, complete=complete, metrics=metrics,
        tokens_seen=tokens_seen,
        optimizer=optimizer.state_dict(),
        rng_torch=torch.get_rng_state(),
        rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )
    save_payload(path, payload)


def train_sft(cfg: Config, tok, device: torch.device | None = None, checkpoint: str | None = None) -> Model:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg.seed)
    model = Model(cfg).to(device)
    optimizer = build_adamw(model, lr=cfg.sft_lr, weight_decay=cfg.weight_decay)
    start_step, tokens_seen = 0, 0
    if checkpoint and os.path.exists(checkpoint):
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(_strip_compile_prefix(ckpt["model"]))
            if getattr(model.cfg, "tie_embeddings", True):
                model.lm_head.weight = model.tok_emb.weight
            if ckpt.get("stage") == "sft" and "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
                start_step = int(ckpt.get("step", 0))
                tokens_seen = int(ckpt.get("tokens_seen", 0))
                if "rng_torch" in ckpt:
                    torch.set_rng_state(ckpt["rng_torch"].cpu())
                if ckpt.get("rng_cuda") is not None and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["rng_cuda"]])
        else:
            load_model_checkpoint(checkpoint, model, device)
    start_tokens = tokens_seen
    total_steps = max(1, cfg.sft_steps)
    warmup_steps = min(cfg.sft_warmup_steps, total_steps)
    min_ratio = cfg.sft_min_lr / cfg.sft_lr if cfg.sft_lr > 0 else 1.0
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    save_interval = getattr(cfg, "sft_save_interval", 0)
    latest_path, best_path, _ = stage_paths(cfg, "sft")
    status = read_status(cfg, "sft")
    best_loss = status.get("best_metric") if isinstance(status.get("best_metric"), (int, float)) else None
    if start_step >= total_steps:
        save_status(cfg, "sft", complete=True, step=start_step, metric_name="train_loss", latest_metric=status.get("latest_metric"), best_metric=best_loss)
        return model
    loader = iter(_sft_batches(cfg, tok, seed_offset=start_step))
    model.train()
    start = time.time()
    for step in range(start_step + 1, total_steps + 1):
        mult = _lr_multiplier(step, total_steps, warmup_steps, min_ratio, 0.0)
        for group in optimizer.param_groups:
            group["lr"] = cfg.sft_lr * mult
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_correct = 0
        step_tokens = 0
        micro_done = 0
        for _ in range(cfg.grad_accum_steps):
            try:
                xb, yb = next(loader)
            except StopIteration:
                loader = iter(_sft_batches(cfg, tok, seed_offset=step))
                xb, yb = next(loader)
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(xb)
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = yb[:, 1:].contiguous()
                raw_loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
                loss = raw_loss / cfg.grad_accum_steps
            loss.backward()
            with torch.no_grad():
                mask = shift_labels != -100
                step_loss += raw_loss.item()
                step_correct += ((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum().item()
                step_tokens += int(mask.sum().item())
            micro_done += 1
        if micro_done == 0:
            break
        if micro_done < cfg.grad_accum_steps:
            scale = cfg.grad_accum_steps / micro_done
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(scale)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        tokens_seen += step_tokens
        avg_loss = step_loss / micro_done
        avg_acc = step_correct / max(1, step_tokens)
        if step == 1 or step % cfg.log_interval == 0 or step == total_steps:
            elapsed = max(time.time() - start, 1e-9)
            print(
                f"sft step {step}/{total_steps} | tokens {tokens_seen} | "
                f"loss {avg_loss:.4f} | acc {avg_acc:.4f} | "
                f"lr {optimizer.param_groups[0]['lr']:.2e} | {(tokens_seen - start_tokens) / elapsed:.0f} tok/s"
            )
            if best_loss is None or avg_loss < best_loss:
                best_loss = avg_loss
                save_sft_checkpoint(best_path, step, tokens_seen, model, optimizer, cfg, complete=False, metrics={"train_loss": avg_loss, "train_acc": avg_acc})
        if save_interval > 0 and step % save_interval == 0 and step != total_steps:
            save_sft_checkpoint(latest_path, step, tokens_seen, model, optimizer, cfg, complete=False, metrics={"train_loss": avg_loss, "train_acc": avg_acc})
            save_status(cfg, "sft", complete=False, step=step, metric_name="train_loss", latest_metric=avg_loss, best_metric=best_loss)
        if step == total_steps:
            if best_loss is None:
                best_loss = avg_loss
                save_sft_checkpoint(best_path, step, tokens_seen, model, optimizer, cfg, complete=False, metrics={"train_loss": avg_loss, "train_acc": avg_acc})
            save_sft_checkpoint(latest_path, step, tokens_seen, model, optimizer, cfg, complete=True, metrics={"train_loss": avg_loss, "train_acc": avg_acc})
            save_status(cfg, "sft", complete=True, step=step, metric_name="train_loss", latest_metric=avg_loss, best_metric=best_loss)
    return model


if __name__ == "__main__":
    import sys
    from tokenizer import load_tokenizer
    cfg = Config()
    if len(sys.argv) > 1:
        checkpoint = sys.argv[1]
    else:
        latest_sft, _, _ = stage_paths(cfg, "sft")
        handoff = stage_handoff_path(cfg, "pretrain")
        checkpoint = latest_sft if os.path.exists(latest_sft) else (handoff if os.path.exists(handoff) else cfg.resume_path)
    train_sft(cfg, load_tokenizer(max_vocab=cfg.vocab_size, data_dir=cfg.data_dir), checkpoint=checkpoint)
