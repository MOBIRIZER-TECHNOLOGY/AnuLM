"""The HF export of a digit-isolating tokenizer agrees with bpe.py, and a plain one is unchanged."""
import json

import pytest

from anulm.bpe import BPE
from anulm.hf.hf_tokenizer import SPLIT_DIGITS, SPLIT_WORDS, build

tokenizers = pytest.importorskip("tokenizers")

TEXTS = [" 710", "Ravi had 710 rupees; 8 x 11 = 88, at 12:30, total 1,500.25",
         "उसके पास ५९० रुपये बचे, 1970 - 110 = 1860। ६ बजे", "x1y 2a3 ४क५  7\t8\n9", "  1  2", "", "9"]


def toy(digits):
    # merges that join "71", "10" and " 7" unless digits are isolated
    return BPE([(ord("7"), ord("1")), (ord("1"), ord("0")), (ord(" "), ord("7"))], digits=digits)


def fast(tok):
    return tokenizers.Tokenizer.from_str(json.dumps(build(tok)))


def test_digit_export_matches_bpe():
    tok, tk = toy(True), fast(toy(True))
    assert build(tok)["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] == SPLIT_DIGITS
    for t in TEXTS:
        assert tk.encode(t, add_special_tokens=False).ids == tok.encode(t), t
    assert len(tok.encode(" 710")) == 3


def test_plain_export_unchanged():
    tok, tk = toy(False), fast(toy(False))
    assert build(tok)["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] == SPLIT_WORDS
    for t in TEXTS:
        assert tk.encode(t, add_special_tokens=False).ids == tok.encode(t), t
    assert tok.vocab[tok.encode(" 710")[1]] == b"71"   # the digits merge across: " ", "71", "0"
