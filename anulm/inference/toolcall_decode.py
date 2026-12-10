"""Constrained decoding for the model's tool calls: the model chooses, the grammar keeps it honest.

What the research on small tool-calling models says (reports/Agentic AI on mobile and edge.md):
constrain the call's wrapper and the tool name, not the whole JSON schema, and check values in code.
Our arguments are spans copied from the message, which allows one more cheap, exact constraint:

  name     one of the tool names, `answer` or `unsupported`
  keys     only the slots that tool takes (as in the training data), each at most once
  values   a non-empty piece of the user's own message, byte for byte: the model can pick the
           wrong span, but it cannot invent one ("aadhe ghante" can no longer become "one hour")

Greedy: at each step the highest-scoring token that keeps the output valid is taken (from the
top TOP candidates). The grammar is checked on bytes, so a token may end mid-character or cross
from a value into `", "`. Works with the project's byte-level BPE (`tok.vocab`: id -> bytes).
"""
from __future__ import annotations

import torch

TOP = 256
KEYS = {
    "set_alarm": ("time", "date"), "set_reminder": ("text", "time", "date"), "set_timer": ("duration",),
    "call": ("number", "contact"), "send_sms": ("contact", "number", "text"),
    "send_email": ("contact", "address", "subject", "text"), "add_note": ("text", "list"),
    "show_notes": ("list",), "flashlight": ("state",), "volume": ("direction",),
    "datetime": (), "calculator": (), "answer": (), "unsupported": (),
}
NAMES = tuple(KEYS)
# Enum-like slots the model writes in its own words, not copied: free text, still quoted.
FREE = {("flashlight", "state"), ("volume", "direction")}


def _copied(msg: bytes, val: bytes, closed: bool) -> bool:
    """val occurs in msg starting at a word start (and, once closed, ending at a word end)."""
    i = msg.find(val)
    while i >= 0:
        if i == 0 or msg[i - 1:i] == b" ":
            e = i + len(val)
            if not closed or e == len(msg) or msg[e:e + 1] in (b" ", b",", b".", b"?", b"!"):
                return True
        i = msg.find(val, i + 1)
    return False


class _Partial(Exception):
    """The bytes so far are a valid prefix: more must follow."""


def _lit(g: bytes, i: int, t: bytes) -> int:
    """Consume literal t at g[i:]; raise _Partial if g ends inside it; -1 if it does not match."""
    r = g[i:i + len(t)]
    if not t.startswith(r):
        return -1
    if len(r) < len(t):
        raise _Partial
    return i + len(t)


def state(g: bytes, msg: bytes) -> str:
    """'bad', 'open' (valid so far, must continue) or 'done' (a complete call; EOS allowed)."""
    try:
        return _state(g, msg)
    except _Partial:
        return "open"


def _state(g: bytes, msg: bytes) -> str:
    if not g:
        return "open"
    if g[:1] != b" ":
        return "bad"
    rest = g[1:]
    name = None
    for n in NAMES:
        nb = n.encode()
        if rest == nb:
            return "done" if not KEYS[n] or n in ("add_note", "set_reminder", "show_notes") else "open"
        if nb.startswith(rest):
            return "open"
        if rest.startswith(nb) and rest[len(nb):len(nb) + 1] == b" ":
            name = n
            i = 1 + len(nb)
            break
    if name is None or not KEYS[name]:
        return "bad"
    i = _lit(g, i, b" {")
    if i < 0:
        return "bad"
    used = set()
    while True:
        i = _lit(g, i, b'"')
        if i < 0:
            return "bad"
        j = g.find(b'"', i)
        if j < 0:                                   # inside a key
            part = g[i:]
            return "open" if any(k.encode().startswith(part) for k in KEYS[name] if k not in used) else "bad"
        key = g[i:j].decode("utf-8", "replace")
        if key not in KEYS[name] or key in used:
            return "bad"
        used.add(key)
        i = _lit(g, j + 1, b': "')
        if i < 0:
            return "bad"
        j = g.find(b'"', i)
        val = g[i:] if j < 0 else g[i:j]
        free = (name, key) in FREE
        if not free and not _copied(msg, val, closed=j >= 0):    # from the message, whole words
            return "bad"
        if j < 0:
            return "open"
        if not val.strip():
            return "bad"
        i = j + 1
        if i >= len(g):
            return "open"
        if g[i:i + 1] == b"}":
            return "done" if i + 1 == len(g) else "bad"
        i = _lit(g, i, b", ")
        if i < 0:
            return "bad"


@torch.no_grad()
def constrained_call(model, tok, prompt_ids: list[int], message: str, text_vocab: int,
                     device: str = "cuda", max_new: int = 48) -> str:
    """The model's tool call for `message`, kept inside the grammar above."""
    msg = message.encode("utf-8")
    vocab = tok.vocab
    ids = torch.tensor([prompt_ids[-(model.cfg.block_size - max_new):]], device=device)
    g = b""
    for _ in range(max_new):
        logits, _ = model(ids)
        top = torch.topk(logits[0, -1, :text_vocab].float(), TOP).indices.tolist()
        pick = None
        for t in top:
            if t == tok.eos_id:
                if state(g, msg) == "done":
                    pick = t
                    break
                continue
            tb = vocab.get(t)
            if tb and state(g + tb, msg) != "bad":
                pick = t
                break
        if pick is None or pick == tok.eos_id:
            break
        g += vocab[pick]
        ids = torch.cat([ids, torch.tensor([[pick]], device=device)], 1)
    return g.decode("utf-8", "replace").strip()
