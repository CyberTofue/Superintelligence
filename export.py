"""Manual exporter for the latest completed stage checkpoint set in Hugging Face friendly format."""

import importlib.util
import json
import os
import torch
from checkpoints import FORMAT, TOKENIZER_NAME, stage_complete, stage_paths

_HF_MODEL_PY = """import importlib.util
import os
import torch
import torch.nn.functional as F
from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

_HERE = os.path.dirname(os.path.abspath(__file__))

def _load_local_module(name: str, filename: str):
    key = f"_reasoning_lm_{name}"
    path = os.path.join(_HERE, filename)
    spec = importlib.util.spec_from_file_location(key, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {filename} from {_HERE}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

class ReasoningLMConfig(PretrainedConfig):
    model_type = "reasoning_lm"

    def __init__(
        self,
        vocab_size=32064,
        hidden_size=576,
        num_hidden_layers=15,
        num_attention_heads=9,
        num_key_value_heads=3,
        intermediate_size=1536,
        max_position_embeddings=2048,
        rope_theta=100000.0,
        sliding_window=1024,
        global_attention_every=4,
        final_logit_softcapping=30.0,
        qk_norm=True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.sliding_window = sliding_window
        self.global_attention_every = global_attention_every
        self.final_logit_softcapping = final_logit_softcapping
        self.qk_norm = qk_norm

class ReasoningLMForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = ReasoningLMConfig
    _tied_weights_keys = ["inner.lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        Model = _load_local_module("model", "model.py").Model
        Config = _load_local_module("config", "config.py").Config
        cfg = Config(
            vocab_size=config.vocab_size,
            d_model=config.hidden_size,
            n_layers=config.num_hidden_layers,
            n_heads=config.num_attention_heads,
            n_kv_heads=config.num_key_value_heads,
            d_ff=config.intermediate_size,
            max_seq_len=config.max_position_embeddings,
            rope_theta=config.rope_theta,
            sliding_window=config.sliding_window,
            global_attention_every=config.global_attention_every,
            logit_softcap=config.final_logit_softcapping,
            tie_embeddings=bool(getattr(config, "tie_word_embeddings", True)),
            qk_norm=bool(getattr(config, "qk_norm", True)),
        )
        self.inner = Model(cfg)
        self.post_init()

    def get_input_embeddings(self):
        return self.inner.tok_emb

    def set_input_embeddings(self, value):
        self.inner.tok_emb = value

    def get_output_embeddings(self):
        return getattr(self.inner, "lm_head", self.inner.tok_emb)

    def set_output_embeddings(self, value):
        if hasattr(self.inner, "lm_head"):
            self.inner.lm_head = value

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        max_len = self.config.max_position_embeddings
        if input_ids.shape[1] > max_len:
            input_ids = input_ids[:, -max_len:]
        return {"input_ids": input_ids}

    def forward(self, input_ids=None, labels=None, attention_mask=None, **kwargs):
        if input_ids is None:
            raise ValueError("input_ids must be provided")
        logits = self.inner(input_ids)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits)
"""

def _strip_compile_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
        for k, v in state.items()
    }

def to_hf_state_dict(state: dict[str, torch.Tensor], tie_embeddings: bool = True) -> dict[str, torch.Tensor]:
    clean = _strip_compile_prefix(state)
    out: dict[str, torch.Tensor] = {}
    seen_ptrs: set[int] = set()
    for key, value in clean.items():
        if tie_embeddings and key == "lm_head.weight":
            continue
        tensor = value.detach().cpu().contiguous()
        if tensor.numel() > 0:
            ptr = tensor.data_ptr()
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
        out[f"inner.{key}"] = tensor
    return out

def export_checkpoint(checkpoint_path: str, output_dir: str, save_tokenizer: bool = True) -> None:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "model" in payload:
        state = payload["model"]
        cfg = payload.get("config") or payload.get("cfg") or {}
        tokenizer_name = payload.get("tokenizer", TOKENIZER_NAME)
        ckpt_format = payload.get("format", FORMAT)
    else:
        state = payload
        cfg = {}
        tokenizer_name = TOKENIZER_NAME
        ckpt_format = FORMAT
    if not isinstance(cfg, dict):
        cfg = vars(cfg)
    tie_emb = bool(cfg.get("tie_embeddings", True))
    os.makedirs(output_dir, exist_ok=True)
    hf_state = to_hf_state_dict(state, tie_embeddings=tie_emb)
    safe_path = os.path.join(output_dir, "model.safetensors")
    bin_path = os.path.join(output_dir, "pytorch_model.bin")
    try:
        from safetensors.torch import save_file
        save_file(hf_state, safe_path)
        if os.path.exists(bin_path):
            os.remove(bin_path)
    except ImportError:
        torch.save(hf_state, bin_path)
        if os.path.exists(safe_path):
            os.remove(safe_path)
    with open(os.path.join(output_dir, "modeling_reasoning_lm.py"), "w", encoding="utf-8") as f:
        f.write(_HF_MODEL_PY)
    here = os.path.dirname(os.path.abspath(__file__))
    for fname in ("model.py", "config.py"):
        src = os.path.join(here, fname)
        dst = os.path.join(output_dir, fname)
        if not os.path.exists(src):
            raise FileNotFoundError(f"Required source file missing for export: {src}")
        with open(src, "r", encoding="utf-8") as rf, open(dst, "w", encoding="utf-8") as wf:
            wf.write(rf.read())
    first_dtype = next((str(t.dtype).removeprefix("torch.") for t in hf_state.values()), "float32")
    config = {
        "architectures": ["ReasoningLMForCausalLM"],
        "model_type": "reasoning_lm",
        "dtype": first_dtype,
        "auto_map": {
            "AutoConfig": "modeling_reasoning_lm.ReasoningLMConfig",
            "AutoModelForCausalLM": "modeling_reasoning_lm.ReasoningLMForCausalLM",
        },
        "vocab_size": cfg.get("vocab_size"),
        "hidden_size": cfg.get("d_model"),
        "num_hidden_layers": cfg.get("n_layers"),
        "num_attention_heads": cfg.get("n_heads"),
        "num_key_value_heads": cfg.get("n_kv_heads"),
        "intermediate_size": cfg.get("d_ff"),
        "max_position_embeddings": cfg.get("max_seq_len"),
        "rope_theta": cfg.get("rope_theta"),
        "sliding_window": cfg.get("sliding_window"),
        "global_attention_every": cfg.get("global_attention_every"),
        "final_logit_softcapping": cfg.get("logit_softcap"),
        "tie_word_embeddings": tie_emb,
        "qk_norm": cfg.get("qk_norm", True),
        "tokenizer_name_or_path": tokenizer_name,
        "checkpoint_format": ckpt_format,
    }
    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    if save_tokenizer:
        try:
            from tokenizer import load_tokenizer
            load_tokenizer(tokenizer_name).save_pretrained(output_dir)
        except Exception as exc:
            print(f"[export] warning: tokenizer save failed: {exc}")
            with open(os.path.join(output_dir, "TOKENIZER.txt"), "w", encoding="utf-8") as f:
                f.write(f"{tokenizer_name}\n{exc}\n")

def export_stage(cfg, stage: str) -> None:
    latest, best, _ = stage_paths(cfg, stage)
    out_root = getattr(cfg, "export_dir", "exports")
    seen_paths: set[str] = set()
    for kind, path in (("latest", latest), ("best", best)):
        if not os.path.exists(path):
            print(f"[export] {stage} {kind} checkpoint not found: {path}")
            continue
        real = os.path.realpath(path)
        if real in seen_paths:
            continue
        seen_paths.add(real)
        out_dir = os.path.join(out_root, stage, kind)
        export_checkpoint(path, out_dir)
        print(f"[export] {stage}/{kind} -> {out_dir}")

def export_latest_completed_stage(cfg=None) -> str | None:
    if cfg is None:
        from config import Config
        cfg = Config()
    for stage in ("grpo", "sft", "pretrain"):
        if stage_complete(cfg, stage):
            export_stage(cfg, stage)
            return stage
    print("[export] no completed stage checkpoint found")
    return None

if __name__ == "__main__":
    export_latest_completed_stage()