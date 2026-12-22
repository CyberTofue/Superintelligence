from transformers import AutoTokenizer


def load_tokenizer(name: str = "microsoft/Phi-3-mini-4k-instruct", max_vocab: int | None = None):
    tokenizer = AutoTokenizer.from_pretrained(name)

    if max_vocab is not None and len(tokenizer) > max_vocab:
        raise ValueError(f"Tokenizer vocab size {len(tokenizer)} exceeds model max_vocab {max_vocab}")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError(f"Tokenizer {name} must define pad_token_id or eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.model_max_length = int(1e30)

    return tokenizer
