from __future__ import annotations
import itertools
import random
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator
import torch
from datasets import load_dataset
from datasets.exceptions import DatasetNotFoundError
from huggingface_hub.errors import (
    BadRequestError,
    EntryNotFoundError,
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

@dataclass(frozen=True)
class Source:
    name: str
    path: str
    config: str | None
    split: str
    text_keys: tuple[str, ...]
    gated: bool = False
    builder: str | None = None
    columns: tuple[str, ...] | None = None

SOURCES: dict[str, Source] = {
    "fineweb_edu": Source("fineweb_edu", "HuggingFaceFW/fineweb-edu", "sample-100BT", "train", ("text",)),
    "openwebmath": Source("openwebmath", "open-web-math/open-web-math", None, "train", ("text",)),
    "code_reasoning": Source("code_reasoning", "nvidia/OpenCodeReasoning", "split_0", "split_0", ("input", "output")),
    "arxiv": Source("arxiv", "hf://datasets/common-pile/arxiv_papers_filtered/arxiv-papers-*.json.gz", None, "train", ("text",), builder="json"),
    "wiki": Source("wiki", "allenai/dolmino-mix-1124", "wiki", "train", ("text",)),
    "stackexchange": Source("stackexchange", "allenai/dolmino-mix-1124", "stackexchange", "train", ("text",)),
    "pes2o": Source("pes2o", "allenai/dolmino-mix-1124", "pes2o", "train", ("text",)),
    "algebraic": Source("algebraic", "typeof/algebraic-stack", None, "train", ("text",), columns=("text",)),
    "finemath": Source("finemath", "HuggingFaceTB/finemath", "finemath-3plus", "train", ("text",)),
    "natural_reasoning": Source("natural_reasoning", "facebook/natural_reasoning", None, "train", ("question", "reference_answer", "responses")),
    "cosmopedia": Source("cosmopedia", "HuggingFaceTB/cosmopedia", "web_samples_v2", "train", ("text",)),
    "nemotron_math": Source("nemotron_math", "nvidia/Llama-Nemotron-Post-Training-Dataset", "SFT", "math", ("input", "output")),
    "nemotron_code": Source("nemotron_code", "nvidia/Llama-Nemotron-Post-Training-Dataset", "SFT", "code", ("input", "output")),
    "nemotron_science": Source("nemotron_science", "nvidia/Llama-Nemotron-Post-Training-Dataset", "SFT", "science", ("input", "output")),
}

EVAL_SOURCE = Source("wikitext_val", "Salesforce/wikitext", "wikitext-103-raw-v1", "validation", ("text",))

PHASE_1: dict[str, float] = {
    "fineweb_edu": 0.6375,
    "code_reasoning": 0.1066,
    "openwebmath": 0.0693,
    "arxiv": 0.0636,
    "wiki": 0.0503,
    "stackexchange": 0.0503,
    "algebraic": 0.0225,
}

PHASE_2: dict[str, float] = {
    "fineweb_edu": 0.5483,
    "openwebmath": 0.2333,
    "finemath": 0.0801,
    "natural_reasoning": 0.0318,
    "nemotron_math": 0.0301,
    "cosmopedia": 0.0270,
    "arxiv": 0.0132,
    "algebraic": 0.0126,
    "stackexchange": 0.0086,
    "nemotron_code": 0.0072,
    "code_reasoning": 0.0052,
    "wiki": 0.0014,
    "nemotron_science": 0.0003,
}

def _as_text(value) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(part for item in value if (part := _as_text(item)))
    if isinstance(value, dict):
        for key in ("content", "response", "text", "value", "answer", "question"):
            if key in value:
                text = _as_text(value[key])
                if text:
                    return text
        return "\n".join(part for item in value.values() if (part := _as_text(item)))
    return ""

def _extract(example: dict, keys: tuple[str, ...]) -> str:
    parts = []
    for key in keys:
        text = _as_text(example.get(key))
        if text:
            parts.append(text)
    if not parts:
        parts = [text for value in example.values() if len(text := _as_text(value)) > 64]
    return "\n".join(parts)[:100_000]

def _stream(source: Source, *, seed: int = 0, buffer_size: int = 1000) -> Iterator[str]:
    if source.builder:
        ds = load_dataset(source.builder, data_files={source.split: source.path}, split=source.split, streaming=True)
    elif source.columns:
        ds = load_dataset(source.path, name=source.config, split=source.split, streaming=True, columns=list(source.columns))
    else:
        ds = load_dataset(source.path, name=source.config, split=source.split, streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=buffer_size, max_buffer_input_shards=1)
    for example in ds:
        text = _extract(example, source.text_keys)
        if text:
            yield text

dropped_sources: dict[str, str] = {}

_PERMANENT_ERRORS = (
    GatedRepoError,
    RepositoryNotFoundError,
    EntryNotFoundError,
    RevisionNotFoundError,
    BadRequestError,
    DatasetNotFoundError,
)
_PERMANENT_RUNTIME_MARKERS = (
    "dataset scripts are no longer supported",
    "trust_remote_code",
    "config name is missing",
    "bad split",
    "unknown config",
)

def _is_transient(exc: BaseException) -> bool:
    if isinstance(exc, _PERMANENT_ERRORS):
        return False
    if isinstance(exc, HfHubHTTPError):
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
        return status is None or status in (408, 425, 429) or status >= 500
    if isinstance(exc, (ValueError, TypeError, NotImplementedError)):
        return False
    if isinstance(exc, RuntimeError) and any(m in str(exc).lower() for m in _PERMANENT_RUNTIME_MARKERS):
        return False
    return True

def _weighted(
    weights: dict[str, float],
    *,
    seed: int,
    stream_fn: Callable[[str], Iterator[str]] | None = None,
    max_retries: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Iterator[tuple[str, str]]:
    if stream_fn is None:
        stream_fn = lambda n: _stream(SOURCES[n], seed=seed)
    rng = random.Random(seed)
    iterators = {name: iter(stream_fn(name)) for name in weights}
    failures = {name: 0 for name in weights}
    yielded = {name: 0 for name in weights}
    replay = {name: 0 for name in weights}
    alive = set(weights)
    while alive:
        live = sorted(alive)
        name = rng.choices(live, weights=[weights[n] for n in live], k=1)[0]
        try:
            while replay[name]:
                replay[name] -= 1
                next(iterators[name])
                failures[name] = 0
            doc = next(iterators[name])
            failures[name] = 0
        except StopIteration:
            alive.discard(name)
        except Exception as exc:
            transient = _is_transient(exc)
            if transient and failures[name] < max_retries:
                failures[name] += 1
                delay = min(base_delay * 2 ** (failures[name] - 1), max_delay)
                print(f"[data] retry {failures[name]}/{max_retries} for {name} in {delay:.1f}s: {type(exc).__name__}: {exc}")
                sleep_fn(delay)
                iterators[name] = iter(stream_fn(name))
                replay[name] = yielded[name]
                continue
            reason = "transient, retries exhausted" if transient else "permanent"
            dropped_sources[name] = f"{reason}: {type(exc).__name__}: {exc}"
            print(f"[data] source dropped: {name} ({reason}): {type(exc).__name__}: {exc}")
            alive.discard(name)
        else:
            yielded[name] += 1
            yield name, doc

def _pack(documents: Iterable[tuple[str, str]], tokenizer, seq_len: int, token_budget: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    buffer: list[int] = []
    produced = 0
    eos = tokenizer.eos_token_id
    for _, text in documents:
        buffer.extend(tokenizer(text, add_special_tokens=False).input_ids)
        buffer.append(eos)
        while len(buffer) >= seq_len + 1:
            x = buffer[:seq_len]
            y = buffer[1 : seq_len + 1]
            yield (torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long))
            produced += seq_len
            buffer = buffer[seq_len:]
            if produced >= token_budget:
                return

class PhaseLoader(torch.utils.data.IterableDataset):
    def __init__(self, cfg, tokenizer):
        self.cfg = cfg
        self.tokenizer = tokenizer

    def __iter__(self):
        half = self.cfg.total_tokens // 2
        dropped_sources.clear()
        for idx, (phase, budget, seed_offset) in enumerate(((PHASE_1, half, 1), (PHASE_2, self.cfg.total_tokens - half, 2)), start=1):
            docs = _weighted(phase, seed=self.cfg.seed + seed_offset)
            packed = _pack(docs, self.tokenizer, self.cfg.max_seq_len, budget)
            for batch in self._batched(packed):
                yield batch
            missing = sorted(set(phase) & set(dropped_sources))
            print(f"[data] phase {idx} done: {len(phase) - len(missing)}/{len(phase)} sources active"
                  + (f", dropped: {', '.join(missing)}" if missing else ""))

    def _batched(self, pairs):
        while True:
            chunk = list(itertools.islice(pairs, self.cfg.micro_batch_size))
            if len(chunk) < self.cfg.micro_batch_size:
                return
            yield (torch.stack([x for x, _ in chunk]), torch.stack([y for _, y in chunk]))

def build_loader(cfg, tokenizer) -> torch.utils.data.DataLoader:
    dataset = PhaseLoader(cfg, tokenizer)
    return torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=0)

class EvalLoader(torch.utils.data.IterableDataset):
    def __init__(self, cfg, tokenizer):
        self.cfg = cfg
        self.tokenizer = tokenizer

    def __iter__(self):
        eval_steps = max(1, getattr(self.cfg, "eval_steps", 4))
        budget = self.cfg.max_seq_len * self.cfg.micro_batch_size * eval_steps
        docs = ((EVAL_SOURCE.name, text) for text in _stream(EVAL_SOURCE, seed=self.cfg.seed))
        packed = _pack(docs, self.tokenizer, self.cfg.max_seq_len, budget)
        while True:
            chunk = list(itertools.islice(packed, self.cfg.micro_batch_size))
            if len(chunk) < self.cfg.micro_batch_size:
                return
            yield (torch.stack([x for x, _ in chunk]), torch.stack([y for _, y in chunk]))

def build_eval_loader(cfg, tokenizer) -> torch.utils.data.DataLoader:
    dataset = EvalLoader(cfg, tokenizer)
    return torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=0)