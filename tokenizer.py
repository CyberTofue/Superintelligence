"""Tokenizer utility that loads the Phi-3 vocabulary, chat template, and padding settings."""

from transformers import AutoTokenizer

def load_tokenizer(name: str = "microsoft/Phi-3-mini-4k-instruct", max_vocab: int | None = None):
    tokenizer = AutoTokenizer.from_pretrained(name)

    if max_vocab is not None:
        assert len(tokenizer) <= max_vocab
    assert tokenizer.pad_token_id is not None
    tokenizer.model_max_length = int(1e30)

    return tokenizer