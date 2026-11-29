"""CLIP BPE tokenizer edge cases on a tiny byte-level vocabulary."""

import json
from pathlib import Path

import pytest

from fastforks.shared.clip_tokenizer import ClipTokenizer, _byte_chars


@pytest.fixture
def tok(tmp_path: Path) -> ClipTokenizer:
    chars = sorted(set(_byte_chars().values()))
    vocab = {c: i for i, c in enumerate(chars)} | {c + "</w>": len(chars) + i for i, c in enumerate(chars)}
    vocab["<|startoftext|>"], vocab["<|endoftext|>"] = len(vocab), len(vocab) + 1
    (tmp_path / "v.json").write_text(json.dumps(vocab))
    (tmp_path / "m.txt").write_text("#version: 0.2\n")
    return ClipTokenizer(tmp_path / "v.json", tmp_path / "m.txt", context=6)


def test_empty_and_whitespace(tok: ClipTokenizer) -> None:
    assert tok("") == tok("   \n") == [tok.sot, tok.eot]


def test_truncation_keeps_eot(tok: ClipTokenizer) -> None:
    ids = tok("a very long prompt indeed")
    assert len(ids) == 6
    assert ids[0] == tok.sot
    assert ids[-1] == tok.eot


def test_unicode_and_lone_surrogate(tok: ClipTokenizer) -> None:
    assert len(tok("über 日本 \U0001f600")) == 6  # multi-byte characters: one id per byte, no error
    assert tok("\ud800")[0] == tok.sot  # a lone surrogate (broken input) is replaced, not a UnicodeEncodeError
