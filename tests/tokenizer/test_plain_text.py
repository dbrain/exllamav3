"""
Tokenizer.encode_special_or_unspecial(plain = True): text encoded as nothing but text, no added token matched, special
or not, as Qwen4's chat encoder encodes a data segment (tiktoken, disallowed_special = ()). Qwen4 declares six added
tokens non-special (<|fim_*|>, <|repo_name|>, <|file_sep|>), which the HF backend matches even with special tokens off.
Reference ids: tests/fixtures/qwen4_plain_text_ids.json, from the checkpoint's tokenization_qwen4.py.
"""

import json
from pathlib import Path

import pytest

from exllamav3 import Config, Tokenizer

pytestmark = pytest.mark.nogpu

FIXTURE = json.loads((Path(__file__).parent.parent / "fixtures" / "qwen4_plain_text_ids.json").read_text())


@pytest.fixture(scope = "module")
def tokenizer(model_registry):
    e = model_registry.get("qwen4-moe")
    if not e.available:
        pytest.skip("test model 'qwen4-moe' not available")
    return Tokenizer.from_config(Config.from_directory(e.path))


@pytest.mark.parametrize("name", list(FIXTURE["cases"]))
def test_plain_text_matches_reference(tokenizer, name):
    case = FIXTURE["cases"][name]
    assert tokenizer.encode_special_or_unspecial(case["text"], False, [], plain = True) == case["ids"]


def test_unspecial_tokens_still_match_without_plain(tokenizer):
    ids = tokenizer.encode_special_or_unspecial("".join(FIXTURE["unspecial"]), False, [])
    assert ids == [tokenizer.tokenizer.token_to_id(p) for p in FIXTURE["unspecial"]]
