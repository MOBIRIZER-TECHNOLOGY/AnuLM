"""Constrained decoding for the model's tool calls: the model chooses, the grammar keeps it honest.

What the research on small tool-calling models says (reports/Agentic AI on mobile and edge.md):
constrain the call's wrapper and the tool name, not the whole JSON schema, and check values in code.
Our arguments are spans copied from the message, which allows one more cheap, exact constraint:

  name     one of the tool names, `answer` or `unsupported`
  keys     only the slots that tool takes (as in the training data), each at most once
  values   a non-empty piece of the user's own message, byte for byte: the model can pick the
           wrong span, but it cannot invent one ("aadhe ghante" can no longer become "one hour")

Multi-step traces (mobile/AGENT_DISTILL_PLAN.md, Phase 3b). After a tool has run, the prompt holds
its result ("नतीजा 1: calculator = 27000") and the next call may copy from it: "send the answer to
my wife" becomes send_sms {"text": "27000"}, a number the person never said. So `state` takes the
result values too: a value is whole words from the message or from a result, which the phone's
own tools produced, never the model. With results, `done` (the task is finished) is a complete
output; without them it is not, so a single-step call cannot end a task it never started.

Greedy: at each step the highest-scoring token that keeps the output valid is taken (from the
top TOP candidates, and when none of them does, from the whole vocabulary in score order, as the
app's token grammar does). The grammar is checked on bytes, so a token may end mid-character or
cross from a value into `", "`. Works with the project's byte-level BPE (`tok.vocab`: id -> bytes).

Complete by construction: constrained_call returns only a call the grammar accepts ("done"). When
decoding stops early (max_new reached, a repeat loop cut), it returns FALLBACK ("answer": not a tool
call, the chat model answers), never a cut-off call. `complete` is the same check for any text, so a
caller holding a model output from elsewhere (tool_calls.model_plan, multistep.run_loop) refuses what
the grammar refuses. A value holds no control character and no backslash: JSON would read either
differently (a newline breaks the string, "\t" becomes a tab). Same in ToolCall.kt and the SDK's
ToolCallGrammar.kt (tests/test_toolcall_decode.py, ToolCallTest, ToolCallGrammarTest).
"""
from __future__ import annotations

import re

from anulm.inference.repeat_guard import MAX_REPEAT_NGRAM, MAX_SAME_RUN, RepeatGuard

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
DONE = "done"                                   # ends a multi-step trace; only once there are results
RESULT_SLOT = "text"                            # the only slot a tool result may be copied into
# A result line, as mobile/agent/distill/compose_traces.py writes it (RESULT): at a line start only,
# so the same words inside the person's message are not taken for a result.
RESULT_LINE = re.compile(r"^नतीजा \d+: \S+ = (.*)$", re.M)
FALLBACK = "answer"                             # what constrained_call gives when no complete call came out


def result_values(prompt: str) -> list[str]:
    """The tool results in a multi-step prompt, in order ("नतीजा 1: calculator = 27000" -> "27000")."""
    return [v.strip() for v in RESULT_LINE.findall(prompt)]


# What may follow a copied value. ":" ("text 7043201718: I am late") and the danda "।" were missing
# until the multi-step data check (tests/test_toolcall_decode.py) found numbers before a colon.
# Quotes bound a word on both sides ("text 63990 21312 with 'please send the report'").
QUOTES = tuple(q.encode() for q in ("'", '"', "‘", "’", "“", "”"))
ENDS = (b" ", b",", b".", b"?", b"!", b":", b";", "।".encode()) + QUOTES
STARTS = (b" ",) + QUOTES


def _copied(msg: bytes, val: bytes, closed: bool) -> bool:
    """val occurs in msg starting at a word start (and, once closed, ending at a word end)."""
    i = msg.find(val)
    while i >= 0:
        if i == 0 or any(msg[:i].endswith(t) for t in STARTS):
            e = i + len(val)
            if not closed or e == len(msg) or any(msg.startswith(t, e) for t in ENDS):
                return True
        i = msg.find(val, i + 1)
    return False


def _plain(val: bytes) -> bool:
    """A value JSON reads as written: no control character, no backslash."""
    return not any(b < 0x20 or b == 0x5C for b in val)


def complete(text: str, message: str, results: list[str] | tuple = ()) -> bool:
    """text (a model's call, with or without its leading space) is a whole call the grammar accepts."""
    t = text.strip()
    return state((" " + t).encode("utf-8"), message.strip().encode("utf-8"),
                 [r.encode("utf-8") for r in results]) == "done"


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


def state(g: bytes, msg: bytes, results: list[bytes] | tuple = ()) -> str:
    """'bad', 'open' (valid so far, must continue) or 'done' (a complete call; EOS allowed).

    results: the tool results so far (multi-step), as bytes; values may also be copied from them."""
    try:
        return _state(g, msg, results)
    except _Partial:
        return "open"


def _state(g: bytes, msg: bytes, results=()) -> str:
    if not g:
        return "open"
    if g[:1] != b" ":
        return "bad"
    rest = g[1:]
    name = None
    for n in NAMES + ((DONE,) if results else ()):
        nb = n.encode()
        if rest == nb:
            return "done" if not KEYS.get(n) or n in ("add_note", "set_reminder", "show_notes") else "open"
        if nb.startswith(rest):
            return "open"
        if rest.startswith(nb) and rest[len(nb):len(nb) + 1] == b" ":
            name = n
            i = 1 + len(nb)
            break
    if name is None or not KEYS.get(name):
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
        closed = j >= 0
        if not _plain(val):
            return "bad"
        # From the message, whole words; or, for a text slot only, from a tool result (a sum's answer
        # sent or noted). Other slots copying a result ("alarm" as a contact) was a probe-2 failure.
        from_result = key == RESULT_SLOT and any(_copied(r, val, closed) for r in results)
        if not free and not (_copied(msg, val, closed) or from_result):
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


def constrained_call(model, tok, prompt_ids: list[int], message: str, text_vocab: int,
                     device: str = "cuda", max_new: int = 48, results: list[str] | tuple = (),
                     max_same_run=MAX_SAME_RUN, max_repeat_ngram=MAX_REPEAT_NGRAM) -> str:
    """The model's tool call for `message`, kept inside the grammar above.

    results: the tool results so far in a multi-step trace (result_values(prompt)); empty for one step.
    max_same_run, max_repeat_ngram: serve.py's loop guard (repeat_guard.RepeatGuard), on by default,
    for a free-text slot the model fills with one id over and over; 0 or None switches a rule off.

    Returns a complete call (state "done"), or FALLBACK when none came out within max_new tokens."""
    import torch
    msg = message.strip().encode("utf-8")
    res = [r.encode("utf-8") for r in results]
    vocab = tok.vocab
    ids = torch.tensor([prompt_ids[-(model.cfg.block_size - max_new):]], device=device)
    guard = RepeatGuard(max_same_run, max_repeat_ngram)
    g = b""

    def ok(t) -> bool:
        if t == tok.eos_id:
            return state(g, msg, res) == "done"
        tb = vocab.get(t)
        return bool(tb) and state(g + tb, msg, res) != "bad"

    with torch.no_grad():
        for _ in range(max_new):
            logits, _ = model(ids)
            scores = logits[0, -1, :text_vocab].float()
            top = torch.topk(scores, min(TOP, scores.numel())).indices.tolist()
            pick = next((t for t in top if ok(t)), None)
            if pick is None:                        # none of the best TOP fits: the rest, best first
                seen = set(top)
                pick = next((t for t in torch.argsort(scores, descending=True).tolist()
                             if t not in seen and ok(t)), None)
            if pick is None or pick == tok.eos_id:
                break
            g += vocab[pick]
            if guard.push(pick):                    # stuck on one id or one phrase: stop here, this id kept
                break
            ids = torch.cat([ids, torch.tensor([[pick]], device=device)], 1)
    return g.decode("utf-8").strip() if state(g, msg, res) == "done" else FALLBACK
