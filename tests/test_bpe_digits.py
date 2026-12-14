"""The digit-isolating tokenizer: the same merges, every digit its own token."""
import json

from anulm.bpe import BPE

TEXT = "Ravi had 710 rupees, बचे ५९० रुपये; x2 = 1,500.25\n\n  end"


def toy(digits=False):
    # merges that would join "71", "10" and " 7" if digits were not isolated
    m = [(ord("7"), ord("1")), (ord("1"), ord("0")), (ord(" "), ord("7"))]
    return BPE(m, digits=digits)


def test_digits_are_single_tokens():
    tok = toy(digits=True)
    ids = tok.encode(" 710")
    assert [tok.decode([i]) for i in ids] == [" 7", "1", "0"]   # leading space stays on the first
    plain = toy()
    assert any(len(plain.vocab[i]) == 2 and plain.vocab[i].isdigit() for i in plain.encode(" 710"))  # "71" merged


def test_devanagari_digits_are_split_too():
    tok = toy(digits=True)
    # no merges for Devanagari here, so this checks the split itself: one piece per digit
    from anulm.bpe import DIGIT_RE
    assert DIGIT_RE.findall(" ५९०") == [" ५", "९", "०"]
    assert tok.decode(tok.encode("बचे ५९०")) == "बचे ५९०"


def test_lossless():
    for d in (False, True):
        tok = toy(d)
        assert tok.decode(tok.encode(TEXT)) == TEXT


def test_save_load_keeps_the_flag(tmp_path):
    p = tmp_path / "t.json"
    toy(True).save(p)
    assert json.loads(p.read_text())["digits"] == "isolated"
    assert BPE.load(p).digits
    p2 = tmp_path / "t2.json"
    toy(False).save(p2)
    assert "digits" not in json.loads(p2.read_text())         # old files stay byte-identical
    assert not BPE.load(p2).digits
