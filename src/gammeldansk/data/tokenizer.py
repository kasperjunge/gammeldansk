"""The pinned byte-level BPE tokenizer, with EOS at ID 0."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

EOS_TOKEN = "<|endoftext|>"


class HFTokenizer:
    def __init__(self, path: str | Path, expected_sha256: str | None = None):
        from tokenizers import Tokenizer

        self.path = Path(path)
        with open(self.path, "rb") as f:
            self.sha256 = hashlib.file_digest(f, "sha256").hexdigest()
        if expected_sha256 and self.sha256 != expected_sha256:
            raise ValueError("Tokenizer file differs from the pinned SHA-256")
        self.tok = Tokenizer.from_file(str(self.path))
        self.eos_id = self.tok.token_to_id(EOS_TOKEN)
        if self.eos_id != 0:
            raise ValueError("Expected EOS at ID 0")
        self.vocab_size = self.tok.get_vocab_size()

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self.tok.encode_batch_fast(texts,
                                                          add_special_tokens=False)]

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def byte_widths(self) -> np.ndarray:
        """Raw bytes per token ID. Each ByteLevel character is one byte."""
        widths = np.zeros(self.vocab_size, np.int64)
        for symbol, i in self.tok.get_vocab().items():
            if i != self.eos_id:
                widths[i] = len(symbol)
        return widths


def from_hub(repo: str, revision: str, sha256: str) -> HFTokenizer:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, "tokenizer.json", revision=revision)
    return HFTokenizer(path, sha256)
