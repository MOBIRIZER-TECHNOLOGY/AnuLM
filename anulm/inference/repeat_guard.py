"""
The decode loop guard: ends a reply stuck on one id or one sentence.

Stdlib only, so every decode path can import it -- serve.Engine, the API's
Generation, ask.py, sample.py, sample_many.py, the tool-call decoder, the RAG
reader, omni_eval's greedy loop, eval_speech's transcription and the eval
scripts' score() loops all run the same guard with the same defaults. A loop
that calls AnuLM.generate installs it as the `on_token` hook (`hook()`); a
hand-written loop calls `push(id)` after each id and stops when it says so,
keeping that id, as serve.py does.
"""

from __future__ import annotations

from collections import deque

# The loop guard's defaults: the same id more than 12 times in a row, or the
# same 8-token window a 3rd time, ends a reply. None turns one off. A
# legitimate repeat stays well under both: "no no no" is a run of 3, ten
# billion is nine zeros with the digit tokenizer, a sentence said twice is
# allowed and only the third copy is cut.
MAX_SAME_RUN = 12
MAX_REPEAT_NGRAM = (8, 3)


class RepeatGuard:
    """Ends a decode loop that has started repeating itself.

    Greedy decoding of a small model, even with a repetition penalty, falls
    into two loops the penalty does not break: one id over and over (the
    digit-isolating tokenizer makes "0" a token, and the math pilot once
    answered with ~2,000 of them) and a sentence said again and again ("He
    sold 24 * 2 = 48 CDs on Monday." several times in a GSM8K reply). The
    guard sees each generated id as it is sampled and says when to stop:

      * `max_same_run`: stop once the same id has come more than this many
        times in a row. Runs of identical ids only; "0 1 0 1" is not a run.
      * `max_repeat_ngram`: a pair (n, times): stop once the same n-token
        window has appeared `times` times in the generated text. Copies are
        counted without overlap, so a run of identical ids is the first
        rule's business (eight zeros nine times over would otherwise be
        "three 8-grams" at ten zeros), and a sentence that loops is cut in
        the copy that makes `times`. An int alone is n with the default
        number of times.

    None or 0 switches a rule off; with both off `enabled` is False and a
    caller need not install the hook at all, which is exactly the old
    behaviour. `push(id)` is O(1): one counter for the run and one dict
    update, keyed by the current window, for the n-grams.
    """

    def __init__(self, max_same_run=MAX_SAME_RUN, max_repeat_ngram=MAX_REPEAT_NGRAM):
        self.max_same_run = max(0, int(max_same_run or 0))
        if isinstance(max_repeat_ngram, (list, tuple)):
            n, times = (int(v) for v in max_repeat_ngram)     # not a pair: a ValueError, like a bad number
        else:
            n, times = int(max_repeat_ngram or 0), MAX_REPEAT_NGRAM[1]
        self.n, self.times = (n, times) if n > 0 and times > 0 else (0, 0)
        self.tripped: str | None = None          # "same_run" or "ngram" once the guard has stopped a reply
        self.pushed = 0
        self._last, self._run = None, 0
        self._window: deque = deque(maxlen=self.n or 1)
        self._seen: dict = {}                    # window -> (copies counted, where the last one ended)

    @property
    def enabled(self) -> bool:
        return bool(self.max_same_run or self.n)

    def push(self, token_id: int) -> bool:
        """Record one generated id; True means stop here (this id included)."""
        t = int(token_id)
        self.pushed += 1
        if self.max_same_run:
            if t == self._last:
                self._run += 1
            else:
                self._last, self._run = t, 1
            if self._run > self.max_same_run:
                self.tripped = "same_run"
                return True
        if self.n:
            self._window.append(t)
            if len(self._window) == self.n:
                key = tuple(self._window)
                count, end = self._seen.get(key, (0, 0))
                if self.pushed - self.n >= end:          # a fresh copy, not one overlapping the last
                    count += 1
                    self._seen[key] = (count, self.pushed)
                    if count >= self.times:
                        self.tripped = "ngram"
                        return True
        return False

    def hook(self):
        """The `on_token` callable for AnuLM.generate on one row: it reads the
        single id in the (B, 1) tensor the loop hands it. None when both rules
        are off, so no hook is installed and the loop runs exactly as before."""
        if not self.enabled:
            return None
        return lambda nxt: self.push(int(nxt[0, 0]))
