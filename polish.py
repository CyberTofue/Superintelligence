from __future__ import annotations

import copy
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from datasets import load_dataset

from checkpoints import build_payload, read_status, save_payload, save_status, stage_handoff_path, stage_paths
from config import Config
from export import _strip_compile_prefix
from model import Model
from sft import (
    _arc_sft_stream,
    _build_effort_reply,
    _gsm8k_sft_stream,
    _math_sft_stream,
    _metamath_sft_stream,
    _nemotron_chat_sft_stream,
    _openmath2_sft_stream,
    _openmath_sft_stream,
    _sciq_sft_stream,
    _split_think_and_answer,
    effort_system_prompt,
)
from tokenizer import load_tokenizer


_GREETING_LEAK_PHRASES = (
    "okay, the user just said",
    "acknowledge their greeting",
    "how can i assist you today",
    "keep it friendly and open-ended",
    "keep the tone positive and welcoming",
)


def _has_greeting_leak(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in _GREETING_LEAK_PHRASES)


def _strip_think_block(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text.replace("<think>", "").strip()


def _format_prefix_and_target(
    history: list[dict[str, str]],
    target_reply: str,
    tok,
    max_seq_len: int,
    effort: str,
) -> tuple[list[int], list[int]] | None:
    sys_content = effort_system_prompt(effort)
    start_idx = 0
    if history and history[0]["role"] == "system":
        extra = history[0]["content"].strip()
        if extra and "reasoning effort:" not in extra.lower():
            sys_content = f"{sys_content}\n\n{extra}"
        elif extra:
            sys_content = extra
        start_idx = 1

    conv: list[dict[str, str]] = [{"role": "system", "content": sys_content}]
    for msg in history[start_idx:]:
        role = msg["role"]
        content = msg["content"].strip()
        if role == "assistant":
            content = _strip_think_block(content)
        if not content:
            continue
        conv.append({"role": role, "content": content})

    if not conv or conv[-1]["role"] != "user":
        return None

    prompt_text = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    end_tok = "<|end|>"
    full_text = prompt_text + target_reply + end_tok
    prompt_ids = tok(prompt_text, add_special_tokens=False).input_ids
    full_ids = tok(full_text, add_special_tokens=False).input_ids
    if len(full_ids) <= len(prompt_ids) or full_ids[: len(prompt_ids)] != prompt_ids:
        target_ids = tok(target_reply + end_tok, add_special_tokens=False).input_ids
        full_ids = prompt_ids + target_ids
    if len(prompt_ids) >= max_seq_len - 16 or len(full_ids) > max_seq_len:
        return None
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    if all(x == -100 for x in labels):
        return None
    return full_ids, labels


def _clean_smoltalk_no_think_stream(cfg: Config, split_name: str, seed_offset: int):
    ds = load_dataset("HuggingFaceTB/smoltalk2", "SFT", split=split_name, streaming=True)
    rng = random.Random(cfg.seed + seed_offset)
    epoch = 0
    while True:
        stream = ds.shuffle(seed=cfg.seed + seed_offset + epoch, buffer_size=2048)
        for ex in stream:
            msgs = ex.get("messages") or []
            clean: list[dict[str, str]] = []
            valid = True
            for m in msgs:
                role = (m.get("role") or "").strip().lower()
                content = (m.get("content") or "").strip()
                if role not in ("system", "user", "assistant") or not content:
                    valid = False
                    break
                if role == "assistant":
                    content = _strip_think_block(content)
                    if not content or _has_greeting_leak(content):
                        valid = False
                        break
                clean.append({"role": role, "content": content})
            if not valid:
                continue
            asst_indices = [i for i, m in enumerate(clean) if m["role"] == "assistant" and i > 0 and clean[i - 1]["role"] == "user"]
            if not asst_indices:
                continue
            pick = rng.choice(asst_indices)
            history = clean[:pick]
            answer = clean[pick]["content"]
            if len(answer) > 1600:
                continue
            yield history, _build_effort_reply("", answer, "none"), "none"
        epoch += 1


def _clean_smoltalk_think_stream(cfg: Config, split_name: str, seed_offset: int):
    ds = load_dataset("HuggingFaceTB/smoltalk2", "SFT", split=split_name, streaming=True)
    rng = random.Random(cfg.seed + seed_offset)
    epoch = 0
    while True:
        stream = ds.shuffle(seed=cfg.seed + seed_offset + epoch, buffer_size=2048)
        for ex in stream:
            msgs = ex.get("messages") or []
            clean: list[dict[str, str]] = []
            valid = True
            for m in msgs:
                role = (m.get("role") or "").strip().lower()
                content = (m.get("content") or "").strip()
                if role not in ("system", "user", "assistant") or not content:
                    valid = False
                    break
                clean.append({"role": role, "content": content})
            if not valid:
                continue
            asst_indices = [i for i, m in enumerate(clean) if m["role"] == "assistant" and i > 0 and clean[i - 1]["role"] == "user"]
            if not asst_indices:
                continue
            pick = rng.choice(asst_indices)
            reasoning, answer = _split_think_and_answer(clean[pick]["content"])
            if not answer or _has_greeting_leak(reasoning) or _has_greeting_leak(answer):
                continue
            if len(reasoning) > 1800 or len(answer) > 1200:
                continue
            history = clean[:pick]
            effort = "low" if len(reasoning) < 350 else "medium"
            yield history, _build_effort_reply(reasoning, answer, effort), effort
        epoch += 1


def _clean_nemotron_chat_think_stream(cfg: Config, seed_offset: int):
    rng = random.Random(cfg.seed + seed_offset)
    for item, reasoning, answer in _nemotron_chat_sft_stream(cfg, seed_offset=seed_offset):
        if isinstance(item, list):
            asst_indices = [i for i, m in enumerate(item) if m["role"] == "assistant" and i > 0 and item[i - 1]["role"] == "user"]
            if not asst_indices:
                continue
            pick = rng.choice(asst_indices)
            r, a = _split_think_and_answer(item[pick]["content"])
            if not a or _has_greeting_leak(r) or _has_greeting_leak(a):
                continue
            if len(r) > 2200 or len(a) > 1600:
                continue
            history = item[:pick]
            if r:
                effort = "low" if len(r) < 350 else "medium"
                yield history, _build_effort_reply(r, a, effort), effort
            else:
                yield history, _build_effort_reply("", a, "none"), "none"
        else:
            if not answer or _has_greeting_leak(reasoning) or _has_greeting_leak(answer):
                continue
            if len(reasoning) > 2200 or len(answer) > 1600:
                continue
            history = [{"role": "user", "content": item}]
            if reasoning:
                effort = "low" if len(reasoning) < 350 else "medium"
                yield history, _build_effort_reply(reasoning, answer, effort), effort
            else:
                yield history, _build_effort_reply("", answer, "none"), "none"


def _procedural_chat_and_math_stream(seed: int):
    rng = random.Random(seed)
    greetings = [
        ("hi", "Hi! How can I help you?"),
        ("Hi!", "Hi! What can I help you with today?"),
        ("hello", "Hello! How can I help?"),
        ("Hello there", "Hello! What would you like to work on?"),
        ("hey", "Hey! What can I help you with?"),
        ("good morning", "Good morning! How can I help you today?"),
        ("thanks", "You're welcome! Let me know if you need anything else."),
        ("thank you", "Happy to help! Anything else you want to ask?"),
        ("bye", "Goodbye! Feel free to come back anytime."),
    ]
    identity_qas = [
        ("what is your name", "I'm Superintelligence 1."),
        ("What is your name?", "My name is Superintelligence 1."),
        ("who are you", "I'm Superintelligence 1, a 72.9M-parameter reasoning model."),
        ("Who are you?", "I'm Superintelligence 1."),
        ("what model are you", "Superintelligence 1 (72.9M parameters)."),
        ("how big are you", "I have 72.9 million parameters."),
        ("what can you do", "I help with math, science, short coding problems, and everyday questions."),
    ]
    factual_qas = [
        ("When was Albert Einstein born?", "Albert Einstein was born on March 14, 1879, in Ulm, Germany."),
        ("Einstein born", "Albert Einstein was born in 1879 (March 14, 1879)."),
        ("What is the capital of France?", "The capital of France is Paris."),
        ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
        ("What is the capital of Poland?", "The capital of Poland is Warsaw."),
        ("What is the chemical formula for water?", "The chemical formula for water is H2O."),
        ("How many continents are there?", "There are 7 continents: Africa, Antarctica, Asia, Europe, North America, Oceania, and South America."),
        ("How many days are in a leap year?", "A leap year has 366 days."),
        ("What planet is closest to the Sun?", "Mercury is the planet closest to the Sun."),
        ("Who wrote Romeo and Juliet?", "William Shakespeare wrote Romeo and Juliet."),
        ("What is the speed of light?", "The speed of light in a vacuum is approximately 299,792 kilometers per second (about 3 x 10^8 m/s)."),
        ("What is the boiling point of water?", "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at standard atmospheric pressure."),
        ("How many minutes are in an hour?", "There are 60 minutes in an hour."),
        ("How many seconds are in an hour?", "There are 3,600 seconds in an hour (60 x 60)."),
        ("What is photosynthesis?", "Photosynthesis is the process by which plants use sunlight, water, and carbon dioxide to produce glucose and oxygen."),
    ]

    while True:
        kind = rng.choices(
            ["greet", "identity", "factual", "power_chain", "percent_chain", "rate_chain", "linear_eq", "shop_chain"],
            weights=[0.12, 0.14, 0.10, 0.20, 0.14, 0.10, 0.10, 0.10],
            k=1,
        )[0]
        effort = rng.choices(["none", "low", "medium"], weights=[0.15, 0.35, 0.50], k=1)[0]

        if kind == "greet":
            q, a = rng.choice(greetings)
            if effort == "none":
                yield [{"role": "user", "content": q}], _build_effort_reply("", a, "none"), "none"
            else:
                yield [{"role": "user", "content": q}], _build_effort_reply("The user greeted me. I will respond briefly and politely.", a, effort), effort
        elif kind == "identity":
            q, a = rng.choice(identity_qas)
            if rng.random() < 0.5:
                g_q, g_a = rng.choice(greetings[:5])
                history = [{"role": "user", "content": g_q}, {"role": "assistant", "content": g_a}, {"role": "user", "content": q}]
            else:
                history = [{"role": "user", "content": q}]
            if effort == "none":
                yield history, _build_effort_reply("", a, "none"), "none"
            else:
                yield history, _build_effort_reply("The user is asking about my identity. I will answer concisely.", a, effort), effort
        elif kind == "factual":
            q, a = rng.choice(factual_qas)
            if rng.random() < 0.4:
                g_q, g_a = rng.choice(greetings[:5])
                history = [{"role": "user", "content": g_q}, {"role": "assistant", "content": g_a}, {"role": "user", "content": q}]
            else:
                history = [{"role": "user", "content": q}]
            if effort == "none":
                yield history, _build_effort_reply("", a, "none"), "none"
            else:
                yield history, _build_effort_reply(f"Let me recall the direct fact for this question: {a}", a, effort), effort
        elif kind == "power_chain":
            n = rng.randint(2, 20)
            exp = rng.choice([2, 2, 2, 3])
            val = n ** exp
            word = "squared" if exp == 2 else "cubed"
            q1 = rng.choice([
                f"what does {n} {word} equal",
                f"What is {n} {word}?",
                f"What is {n}^{exp}?",
                f"calculate {n}^{exp}",
            ])
            r1 = f"{n} {word} is {n} * {n} = {val}." if exp == 2 else f"{n} cubed is {n} * {n} * {n} = {val}."
            a1 = str(val)
            prefix = []
            if rng.random() < 0.6:
                if rng.random() < 0.5:
                    g_q, g_a = rng.choice(greetings[:5])
                    prefix = [{"role": "user", "content": g_q}, {"role": "assistant", "content": g_a}]
                else:
                    i_q, i_a = rng.choice(identity_qas[:5])
                    prefix = [{"role": "user", "content": i_q}, {"role": "assistant", "content": i_a}]
            if rng.random() < 0.45:
                yield prefix + [{"role": "user", "content": q1}], _build_effort_reply(r1, a1, effort), effort
            else:
                add_v = rng.randint(2, 30)
                op = rng.choice(["add", "sub", "mul"])
                if op == "add":
                    q2 = rng.choice([f"now add {add_v}", f"add {add_v} to that", f"what if you add {add_v}?"])
                    res2 = val + add_v
                    r2 = f"Starting from {val}, adding {add_v} gives {val} + {add_v} = {res2}."
                elif op == "sub":
                    q2 = rng.choice([f"subtract {add_v}", f"now subtract {add_v} from that"])
                    res2 = val - add_v
                    r2 = f"Starting from {val}, subtracting {add_v} gives {val} - {add_v} = {res2}."
                else:
                    mul_v = rng.randint(2, 9)
                    q2 = rng.choice([f"multiply that by {mul_v}", f"now times {mul_v}"])
                    res2 = val * mul_v
                    r2 = f"Starting from {val}, multiplying by {mul_v} gives {val} * {mul_v} = {res2}."
                history = prefix + [{"role": "user", "content": q1}, {"role": "assistant", "content": a1}, {"role": "user", "content": q2}]
                yield history, _build_effort_reply(r2, str(res2), effort), effort
        elif kind == "percent_chain":
            pct = rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 75])
            base = rng.choice([40, 60, 80, 100, 120, 160, 200, 240, 300, 400, 500])
            ans = (pct * base) // 100
            if rng.random() < 0.55:
                q = rng.choice([f"What is {pct}% of {base}?", f"calculate {pct}% of {base}"])
                r = f"{pct}% of {base} is ({pct} / 100) * {base} = {pct * base} / 100 = {ans}."
                yield [{"role": "user", "content": q}], _build_effort_reply(r, str(ans), effort), effort
            else:
                final_p = base - ans
                q = f"An item costs ${base} and is {pct}% off. What is the sale price?"
                r = f"The discount is {pct}% of ${base}, which is ({pct} / 100) * {base} = ${ans}. Subtracting the discount gives ${base} - ${ans} = ${final_p}."
                yield [{"role": "user", "content": q}], _build_effort_reply(r, f"${final_p}", effort), effort
        elif kind == "rate_chain":
            speed = rng.choice([30, 40, 45, 50, 60, 70, 80, 90, 100])
            hours = rng.choice([1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5])
            dist = speed * hours
            dist_s = str(int(dist)) if dist == int(dist) else f"{dist:g}"
            q = f"A train travels at {speed} miles per hour for {hours} hours. How many miles does it travel?"
            r = f"Distance equals speed multiplied by time: {speed} miles/hour * {hours} hours = {dist_s} miles."
            if rng.random() < 0.6:
                yield [{"role": "user", "content": q}], _build_effort_reply(r, f"{dist_s} miles", effort), effort
            else:
                h2 = rng.choice([2, 3, 4, 5, 6])
                d2 = speed * h2
                history = [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": f"{dist_s} miles"},
                    {"role": "user", "content": f"How far would it travel in {h2} hours instead?"},
                ]
                r2 = f"At {speed} miles per hour for {h2} hours, the distance is {speed} * {h2} = {d2} miles."
                yield history, _build_effort_reply(r2, f"{d2} miles", effort), effort
        elif kind == "linear_eq":
            a = rng.randint(2, 12)
            x = rng.randint(1, 20)
            b = rng.randint(1, 30)
            c = a * x + b
            q = rng.choice([f"Solve for x: {a}x + {b} = {c}", f"What is x if {a}x + {b} = {c}?"])
            r = f"Subtract {b} from both sides: {a}x = {c} - {b} = {c - b}. Divide by {a}: x = {c - b} / {a} = {x}."
            yield [{"role": "user", "content": q}], _build_effort_reply(r, f"x = {x}", effort), effort
        else:
            n1 = rng.randint(2, 8)
            p1 = rng.choice([2, 3, 4, 5, 6])
            n2 = rng.randint(2, 8)
            p2 = rng.choice([1.5, 2.5, 3, 4])
            c1 = n1 * p1
            c2 = n2 * p2
            tot = c1 + c2
            p2_s = f"{p2:.2f}" if isinstance(p2, float) else str(p2)
            c2_s = f"{c2:g}"
            tot_s = f"{tot:g}"
            q = f"A shop sells apples for ${p1} each and muffins for ${p2_s} each. If Sam buys {n1} apples and {n2} muffins, how much does Sam spend in total?"
            r = f"Sam spends {n1} * ${p1} = ${c1} on apples and {n2} * ${p2_s} = ${c2_s} on muffins. Total spent: ${c1} + ${c2_s} = ${tot_s}."
            yield [{"role": "user", "content": q}], _build_effort_reply(r, f"${tot_s}", effort), effort


def _math_replay_stream(cfg: Config, tok):
    rng = random.Random(cfg.seed + 777)
    sources = [
        (0.24, _openmath2_sft_stream(cfg, seed_offset=5100)),
        (0.12, _metamath_sft_stream(cfg, seed_offset=5200)),
        (0.14, _gsm8k_sft_stream(cfg, seed_offset=5300)),
        (0.20, _math_sft_stream(cfg, seed_offset=5400)),
        (0.18, _openmath_sft_stream(cfg, seed_offset=5450)),
        (0.06, _sciq_sft_stream(cfg, seed_offset=5500)),
        (0.06, _arc_sft_stream(cfg, seed_offset=5600)),
    ]
    weights = [w for w, _ in sources]
    iters = [iter(s) for _, s in sources]
    low_cap = int(getattr(cfg, "sft_low_max_tokens", 180))
    med_cap = max(850, int(getattr(cfg, "sft_medium_max_tokens", 700)))
    while True:
        idx = rng.choices(range(len(iters)), weights=weights, k=1)[0]
        q, reasoning, final_ans = next(iters[idx])
        r_toks = len(tok(reasoning, add_special_tokens=False).input_ids)
        effort = "low" if r_toks <= low_cap else ("medium" if r_toks <= med_cap else "high")
        if rng.random() < 0.05:
            effort = "none"
        reply = _build_effort_reply(reasoning, final_ans, effort)
        yield [{"role": "user", "content": q}], reply, effort, final_ans


def _pack_batch(samples: list[tuple[list[int], list[int], bool]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(x[0]) for x in samples)
    max_len = ((max_len + 15) // 16) * 16
    ids = torch.full((len(samples), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(samples), max_len), -100, dtype=torch.long)
    is_replay = torch.zeros(len(samples), dtype=torch.bool)
    for i, (seq_ids, seq_labels, rep) in enumerate(samples):
        ids[i, : len(seq_ids)] = torch.tensor(seq_ids, dtype=torch.long)
        labels[i, : len(seq_labels)] = torch.tensor(seq_labels, dtype=torch.long)
        is_replay[i] = rep
    return ids, labels, is_replay


def _resolve_model_cfg(cfg: Config, payload, clean_state: dict[str, torch.Tensor]) -> Config:
    model_cfg = copy.deepcopy(cfg)
    ckpt_cfg = payload.get("config") if isinstance(payload, dict) else None
    if isinstance(ckpt_cfg, dict) and ckpt_cfg.get("attn_res_blocks") is not None:
        model_cfg.attn_res_blocks = int(ckpt_cfg["attn_res_blocks"])
    if not any(k.startswith("final_attn_res.") for k in clean_state):
        model_cfg.attn_res_blocks = 0
    return model_cfg


def train_polish(
    cfg: Config,
    tok,
    device: torch.device | None = None,
    checkpoint: str | None = None,
) -> Model:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 32000

    steps = max(1, int(getattr(cfg, "polish_steps", 600)))
    lr = float(getattr(cfg, "polish_lr", 1.8e-5))
    min_lr = float(getattr(cfg, "polish_min_lr", 1.8e-6))
    warmup_steps = min(int(getattr(cfg, "polish_warmup_steps", 35)), steps)
    kl_coef = float(getattr(cfg, "polish_kl_coef", 0.50))
    micro_batch_size = max(1, int(getattr(cfg, "polish_micro_batch_size", 4)))
    grad_accum_steps = max(1, int(getattr(cfg, "polish_grad_accum_steps", 4)))
    max_seq_len = min(int(getattr(cfg, "polish_max_seq_len", 1792)), int(cfg.max_seq_len))
    save_interval = int(getattr(cfg, "polish_save_interval", 300))

    latest_path, best_path, _ = stage_paths(cfg, "polish")
    status = read_status(cfg, "polish")
    load_path = checkpoint
    if not load_path:
        handoff = stage_handoff_path(cfg, "grpo")
        load_path = latest_path if os.path.exists(latest_path) else handoff

    start_step = 0
    best_metric = status.get("best_metric") if isinstance(status.get("best_metric"), (int, float)) else None
    payload = torch.load(load_path, map_location=device, weights_only=False) if load_path and os.path.exists(load_path) else None
    if payload is not None:
        state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        clean_state = _strip_compile_prefix(state)
        model_cfg = _resolve_model_cfg(cfg, payload, clean_state)
        model = Model(model_cfg).to(device)
        model.load_state_dict(clean_state, strict=True)
    else:
        model_cfg = copy.deepcopy(cfg)
        model = Model(model_cfg).to(device)

    ref_model = copy.deepcopy(model).to(device=device, dtype=amp_dtype)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)

    if isinstance(payload, dict) and payload.get("stage") == "polish" and load_path == latest_path:
        if "ref_model" in payload:
            ref_model.load_state_dict(_strip_compile_prefix(payload["ref_model"]), strict=True)
        if "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        start_step = int(payload.get("step", 0))
        print(f"[polish] resumed {latest_path} at step {start_step}", flush=True)

    if getattr(model.cfg, "tie_embeddings", True):
        model.lm_head.weight = model.tok_emb.weight
        ref_model.lm_head.weight = ref_model.tok_emb.weight
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    if start_step >= steps:
        save_status(
            cfg,
            "polish",
            complete=True,
            step=start_step,
            metric_name=status.get("metric_name", "ce_loss"),
            latest_metric=status.get("latest_metric"),
            best_metric=best_metric,
        )
        return model

    math_iter = iter(_math_replay_stream(model_cfg, tok))
    proc_iter = iter(_procedural_chat_and_math_stream(model_cfg.seed + 9001 + start_step))
    chat_sources = [
        (0.36, iter(_clean_nemotron_chat_think_stream(model_cfg, 6050 + start_step))),
        (0.20, iter(_clean_smoltalk_think_stream(model_cfg, "multi_turn_reasoning_if_think", 6500 + start_step))),
        (0.16, iter(_clean_smoltalk_think_stream(model_cfg, "smoltalk_systemchats_Qwen3_32B_think", 6600 + start_step))),
        (0.10, iter(_clean_smoltalk_no_think_stream(model_cfg, "smoltalk_smollm3_everyday_conversations_no_think", 6100 + start_step))),
        (0.09, iter(_clean_smoltalk_no_think_stream(model_cfg, "smoltalk_smollm3_smol_magpie_ultra_no_think", 6200 + start_step))),
        (0.09, iter(_clean_smoltalk_no_think_stream(model_cfg, "OpenHermes_2.5_no_think", 6300 + start_step))),
    ]
    chat_weights = [w for w, _ in chat_sources]
    rng = random.Random(model_cfg.seed + 12345 + start_step)
    recent_math_turns: list[tuple[str, str]] = []

    def next_sample() -> tuple[list[int], list[int], bool]:
        while True:
            bucket = rng.choices(["math", "chat", "proc"], weights=[0.55, 0.35, 0.10], k=1)[0]
            if bucket == "math":
                history, reply, effort, final_ans = next(math_iter)
                if len(history[0]["content"]) < 260:
                    recent_math_turns.append((history[0]["content"], final_ans))
                    if len(recent_math_turns) > 64:
                        recent_math_turns.pop(0)
                rep = True
            elif bucket == "proc":
                history, reply, effort = next(proc_iter)
                if len(history) == 1 and len(history[0]["content"]) < 160 and "</think>" in reply:
                    clean_a = _strip_think_block(reply)
                    if clean_a:
                        recent_math_turns.append((history[0]["content"], clean_a))
                        if len(recent_math_turns) > 64:
                            recent_math_turns.pop(0)
                rep = False
            else:
                ci = rng.choices(range(len(chat_sources)), weights=chat_weights, k=1)[0]
                history, reply, effort = next(chat_sources[ci][1])
                if recent_math_turns and rng.random() < 0.35 and history and history[0]["role"] == "user":
                    mq, ma = rng.choice(recent_math_turns)
                    history = [{"role": "user", "content": mq}, {"role": "assistant", "content": ma}] + history
                rep = False
            encoded = _format_prefix_and_target(history, reply, tok, max_seq_len, effort)
            if encoded is not None:
                return encoded[0], encoded[1], rep

    t0 = time.perf_counter()
    model.train()

    for step in range(start_step + 1, steps + 1):
        if step <= warmup_steps:
            cur_lr = lr * step / max(1, warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        ce_sum = 0.0
        kl_sum = 0.0

        for _ in range(grad_accum_steps):
            batch_samples = [next_sample() for _ in range(micro_batch_size)]
            ids, labels, is_replay = _pack_batch(batch_samples, pad_id)
            ids = ids.to(device)
            labels = labels.to(device)
            is_replay = is_replay.to(device)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                logits = model(ids[:, :-1])
                targets = labels[:, 1:]
                ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)

                kl_loss = torch.zeros((), device=device, dtype=torch.float32)
                if kl_coef > 0.0 and is_replay.any():
                    rep_mask = (targets != -100) & is_replay[:, None]
                    if rep_mask.any():
                        with torch.no_grad():
                            ref_logits = ref_model(ids[:, :-1])
                        p_log = F.log_softmax(logits[rep_mask].float(), dim=-1)
                        q_log = F.log_softmax(ref_logits[rep_mask].float(), dim=-1)
                        kl_loss = F.kl_div(p_log, q_log, log_target=True, reduction="batchmean")

                loss = (ce_loss + kl_coef * kl_loss) / grad_accum_steps

            loss.backward()
            ce_sum += float(ce_loss.item()) / grad_accum_steps
            kl_sum += float(kl_loss.item()) / grad_accum_steps

        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        metrics = {"ce_loss": ce_sum, "kl_loss": kl_sum}
        if step == 1 or step % 25 == 0 or step == steps:
            dt = time.perf_counter() - t0
            print(f"polish step {step}/{steps} | ce {ce_sum:.4f} | kl {kl_sum:.4f} | lr {cur_lr:.2e} | {dt:.1f}s", flush=True)

        if save_interval > 0 and step % save_interval == 0 and step != steps:
            if best_metric is None or ce_sum < best_metric:
                best_metric = ce_sum
                save_payload(
                    best_path,
                    build_payload(model_cfg, "polish", step, model, complete=False, metrics=metrics, ref_model=ref_model.state_dict(), optimizer=optimizer.state_dict()),
                )
            save_payload(
                latest_path,
                build_payload(model_cfg, "polish", step, model, complete=False, metrics=metrics, ref_model=ref_model.state_dict(), optimizer=optimizer.state_dict()),
            )
            save_status(cfg, "polish", complete=False, step=step, metric_name="ce_loss", latest_metric=ce_sum, best_metric=best_metric)

        if step == steps:
            if best_metric is None or ce_sum <= best_metric:
                best_metric = ce_sum
                save_payload(
                    best_path,
                    build_payload(model_cfg, "polish", step, model, complete=False, metrics=metrics, ref_model=ref_model.state_dict(), optimizer=optimizer.state_dict()),
                )
            save_payload(
                latest_path,
                build_payload(model_cfg, "polish", step, model, complete=True, metrics=metrics, ref_model=ref_model.state_dict(), optimizer=optimizer.state_dict()),
            )
            save_status(cfg, "polish", complete=True, step=step, metric_name="ce_loss", latest_metric=ce_sum, best_metric=best_metric)

    print(f"[polish] saved {latest_path}", flush=True)
    return model


def run_polish(
    base_ckpt: str | None = None,
    out_dir: str | None = None,
    steps: int | None = None,
    lr: float | None = None,
    min_lr: float | None = None,
    warmup_steps: int | None = None,
    kl_coef: float | None = None,
    micro_batch_size: int | None = None,
    grad_accum_steps: int | None = None,
    max_seq_len: int | None = None,
) -> str:
    cfg = Config()
    if out_dir is not None:
        cfg.polish_output = os.path.join(out_dir, "latest.pt")
    if steps is not None:
        cfg.polish_steps = steps
    if lr is not None:
        cfg.polish_lr = lr
    if min_lr is not None:
        cfg.polish_min_lr = min_lr
    if warmup_steps is not None:
        cfg.polish_warmup_steps = warmup_steps
    if kl_coef is not None:
        cfg.polish_kl_coef = kl_coef
    if micro_batch_size is not None:
        cfg.polish_micro_batch_size = micro_batch_size
    if grad_accum_steps is not None:
        cfg.polish_grad_accum_steps = grad_accum_steps
    if max_seq_len is not None:
        cfg.polish_max_seq_len = max_seq_len
    tok = load_tokenizer(max_vocab=cfg.vocab_size, data_dir=cfg.data_dir)
    train_polish(cfg, tok, checkpoint=base_ckpt)
    latest_path, _, _ = stage_paths(cfg, "polish")
    return latest_path


if __name__ == "__main__":
    import sys
    cfg = Config()
    if len(sys.argv) > 1:
        checkpoint = sys.argv[1]
    else:
        latest_polish, _, _ = stage_paths(cfg, "polish")
        handoff = stage_handoff_path(cfg, "grpo")
        checkpoint = latest_polish if os.path.exists(latest_polish) else (handoff if os.path.exists(handoff) else cfg.resume_path)
    train_polish(cfg, load_tokenizer(max_vocab=cfg.vocab_size, data_dir=cfg.data_dir), checkpoint=checkpoint)
