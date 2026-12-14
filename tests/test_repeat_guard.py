"""The decode loop guard (serve.RepeatGuard): a run of one id or a sentence said
again and again ends the reply, a normal answer is untouched, and with the
guard off the old length comes back. CPU only; no checkpoint."""
import http.client
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from anulm.inference.serve import MAX_REPEAT_NGRAM, MAX_SAME_RUN, Engine, RepeatGuard
from anulm.model import AnuLM, AnuLMConfig


def stops_after(guard: RepeatGuard, stream) -> int:
    """How many ids `guard` let through before saying stop (all of them if it never did)."""
    for i, t in enumerate(stream, 1):
        if guard.push(t):
            return i
    return len(stream)


LOOP8 = list(range(100, 108))                       # eight distinct ids
SENTENCE = list(b"He sold 24 * 2 = 48 CDs on Monday. ")     # 35 bytes, no 8-byte window twice


class RepeatGuardTests(unittest.TestCase):
    def test_a_constant_stream_stops_at_the_run_plus_one(self):
        g = RepeatGuard()
        self.assertEqual(stops_after(g, [0] * 200), MAX_SAME_RUN + 1)       # 12 allowed, the 13th stops
        self.assertEqual(g.tripped, "same_run")

    def test_only_unbroken_runs_count(self):
        # twelve zeros, something else, twelve zeros: no run goes past 12, and
        # the eight-zero window is seen twice, which is allowed
        g = RepeatGuard()
        stream = [0] * MAX_SAME_RUN + [1] + [0] * MAX_SAME_RUN
        self.assertEqual(stops_after(g, stream), len(stream))
        self.assertIsNone(g.tripped)
        # "0 1 0 1 ..." is not a run either: the n-gram rule ends that one, later
        g = RepeatGuard(max_repeat_ngram=None)
        self.assertEqual(stops_after(g, [0, 1] * 50), 100)

    def test_an_8_gram_loop_stops_at_the_third_copy(self):
        g = RepeatGuard()
        self.assertEqual(stops_after(g, LOOP8 * 6), 3 * len(LOOP8))         # exactly three copies
        self.assertEqual(g.tripped, "ngram")
        # twice is allowed, whatever follows
        g = RepeatGuard()
        stream = LOOP8 * 2 + list(range(200, 240))
        self.assertEqual(stops_after(g, stream), len(stream))
        self.assertIsNone(g.tripped)

    def test_a_looping_sentence_is_cut_in_its_third_copy(self):
        # copies are 36 apart, so the first window of the sentence is seen a
        # third time 8 ids into the third copy
        g = RepeatGuard()
        self.assertEqual(stops_after(g, SENTENCE * 5), 2 * len(SENTENCE) + MAX_REPEAT_NGRAM[0])
        self.assertEqual(g.tripped, "ngram")

    def test_copies_are_counted_without_overlap(self):
        # ten zeros hold three overlapping 8-windows; they are one copy, so a
        # number such as ten billion is left to the run rule (which allows 12)
        g = RepeatGuard(max_same_run=None)
        self.assertEqual(stops_after(g, [0] * 100), 3 * MAX_REPEAT_NGRAM[0])
        self.assertEqual(g.tripped, "ngram")

    def test_a_varied_stream_passes_untouched(self):
        g = RepeatGuard()
        stream = list(range(60))
        self.assertEqual(stops_after(g, stream), 60)
        self.assertIsNone(g.tripped)
        # short legitimate repeats: "no no no", a sentence said twice
        g = RepeatGuard()
        stream = [7, 7, 7] + list(range(10, 30)) + LOOP8 + list(range(40, 50)) + LOOP8
        self.assertEqual(stops_after(g, stream), len(stream))
        self.assertIsNone(g.tripped)

    def test_disabled_rules_never_stop(self):
        for off in (None, 0, -1):
            g = RepeatGuard(max_same_run=off, max_repeat_ngram=off)
            self.assertFalse(g.enabled)
            self.assertEqual(stops_after(g, [0] * 60), 60)
            self.assertIsNone(g.tripped)
        # one rule off leaves the other
        self.assertEqual(stops_after(RepeatGuard(max_same_run=None), [0] * 100), 24)
        self.assertEqual(stops_after(RepeatGuard(max_repeat_ngram=None), LOOP8 * 10), 80)
        self.assertTrue(RepeatGuard(max_same_run=None).enabled)

    def test_the_ngram_rule_is_a_pair_or_a_window_size(self):
        self.assertEqual(stops_after(RepeatGuard(max_repeat_ngram=(4, 2)), [1, 2, 3, 4] * 5), 8)
        self.assertEqual(stops_after(RepeatGuard(max_repeat_ngram=4), [1, 2, 3, 4] * 5), 12)    # times: 3
        self.assertEqual(stops_after(RepeatGuard(max_repeat_ngram=[4, 2]), [1, 2, 3, 4] * 5), 8)
        for bad in ("lots", [8], [8, 3, 1], [8, "x"], {"n": 8}):
            with self.assertRaises((TypeError, ValueError)):
                RepeatGuard(max_repeat_ngram=bad)
        with self.assertRaises((TypeError, ValueError)):
            RepeatGuard(max_same_run="many")


class ScriptedModel:
    """Stands in for AnuLM: `generate` replays `script` through `on_token` one
    id at a time, as AnuLM.generate does, and returns the prompt plus what was
    emitted. Records each call's keyword arguments."""

    def __init__(self, script):
        self.script, self.calls = list(script), []

    def generate(self, x, max_new_tokens, on_token=None, eos_id=None, **kw):
        self.calls.append(dict(kw, on_token=on_token, eos_id=eos_id))
        idx = x
        for t in self.script[:max_new_tokens]:
            nxt = torch.tensor([[t]], dtype=torch.long)
            idx = torch.cat((idx, nxt), dim=1)
            if on_token is not None and on_token(nxt):
                break
            if eos_id is not None and t == eos_id:
                break
        return idx


def byte_engine(model, eos_id=None, tok=None) -> Engine:
    """A serve.Engine over `model` without a checkpoint: byte tokenizer (or `tok`), no templates."""
    eng = Engine.__new__(Engine)
    eng.cfg, eng.device, eng.eos_id = SimpleNamespace(block_size=512), "cpu", eos_id
    eng.lock, eng.qa_templates, eng.coder, eng.tok = threading.Lock(), None, False, tok
    eng.model = model
    return eng


class EngineGuardTests(unittest.TestCase):
    def test_a_run_of_zeros_is_cut_at_thirteen(self):
        eng = byte_engine(ScriptedModel([ord("0")] * 160))
        r = eng.generate("2 + 2 =", 160, 0.0, 0, 0, repetition_penalty=1.1)
        self.assertEqual((r["tokens"], r["completion"], r["stopped_by_guard"]), (13, "0" * 13, "same_run"))
        self.assertFalse(r["stopped_at_eos"])
        self.assertEqual(eng.model.calls[0]["repetition_penalty"], 1.1)   # the penalty still reaches the model

    def test_a_looping_sentence_is_cut_in_its_third_copy(self):
        eng = byte_engine(ScriptedModel(SENTENCE * 5))
        r = eng.generate("Q", 160, 0.0, 0, 0)
        self.assertEqual(r["stopped_by_guard"], "ngram")
        self.assertEqual(r["tokens"], 2 * len(SENTENCE) + 8)
        self.assertEqual(r["completion"], bytes(SENTENCE * 2 + SENTENCE[:8]).decode())

    def test_a_normal_answer_is_untouched(self):
        text = "Ravi had 710 rupees and spent 25, so 710 - 25 = 685 rupees are left. No, no, no: 660."
        eng = byte_engine(ScriptedModel(list(text.encode())))
        r = eng.generate("Q", 160, 0.0, 0, 0)
        self.assertEqual((r["completion"], r["tokens"], r["stopped_by_guard"]), (text, len(text), None))

    def test_disabled_guards_give_the_old_length_and_install_no_hook(self):
        eng = byte_engine(ScriptedModel([ord("0")] * 160))
        r = eng.generate("Q", 160, 0.0, 0, 0, max_same_run=None, max_repeat_ngram=None)
        self.assertEqual((r["tokens"], r["stopped_by_guard"]), (160, None))
        self.assertIsNone(eng.model.calls[0]["on_token"])              # the loop runs exactly as before
        r = eng.generate("Q", 160, 0.0, 0, 0, max_same_run=0, max_repeat_ngram=0)
        self.assertEqual(r["tokens"], 160)

    def test_eos_still_ends_a_reply_first(self):
        eng = byte_engine(ScriptedModel([ord("A")] * 3 + [0] + [ord("A")] * 50), eos_id=0)
        r = eng.generate("Q", 60, 0.0, 0, 0)
        self.assertEqual((r["completion"], r["tokens"], r["stopped_at_eos"], r["stopped_by_guard"]),
                         ("AAA", 4, True, None))


class RealLoopTests(unittest.TestCase):
    """The hook inside AnuLM.generate itself, on a tiny random model."""

    def model(self) -> AnuLM:
        cfg = AnuLMConfig(vocab_size=64, block_size=64, n_layer=2, hidden_size=32, n_head=4, head_dim=8,
                          n_kv_head=2, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
                          intermediate_size=64, n_group=1, topk_group=1)
        torch.manual_seed(0)
        m = AnuLM(cfg).eval()
        m.text_vocab = 1            # only id 0 may be sampled: a constant stream from the real loop
        return m

    def test_the_real_loop_stops_on_the_tripping_token(self):
        m, x = self.model(), torch.tensor([[5, 6, 7]])
        g = RepeatGuard()
        out = m.generate(x, 40, temperature=0.0, repetition_penalty=1.1,
                         on_token=lambda nxt: g.push(int(nxt[0, 0])))
        new = out[0, 3:].tolist()
        self.assertEqual(new, [0] * 13)
        self.assertEqual((g.tripped, g.pushed), ("same_run", 13))
        # off: the old 40
        self.assertEqual(m.generate(x, 40, temperature=0.0).shape[1], 43)

    def test_through_the_engine(self):
        # the tiny vocabulary has 64 ids, so a stub tokenizer stands in for bytes
        tok = SimpleNamespace(encode=lambda s: [5, 6, 7], decode=lambda ids: "".join(chr(48 + i) for i in ids))
        eng = byte_engine(self.model(), tok=tok)
        r = eng.generate("ab", 40, 0.0, 0, 0)
        self.assertEqual((r["tokens"], r["completion"], r["stopped_by_guard"]), (13, "0" * 13, "same_run"))
        r = eng.generate("ab", 40, 0.0, 0, 0, max_same_run=None, max_repeat_ngram=None)
        self.assertEqual((r["tokens"], r["stopped_by_guard"]), (40, None))


class ServeBodyTests(unittest.TestCase):
    """The two fields in a POST /generate body, mirrored on repetition_penalty."""

    def setUp(self):
        from http.server import ThreadingHTTPServer
        from anulm.inference import serve
        self.calls = []

        def generate(prompt, **kw):
            self.calls.append(kw)
            return {"completion": prompt}
        self.server = ThreadingHTTPServer(("127.0.0.1", 0),
                                          serve.make_handler(SimpleNamespace(info={}, generate=generate)))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def post(self, body: dict):
        c = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=10)
        with patch("builtins.print"):
            c.request("POST", "/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
            r = c.getresponse()
            out = r.status, r.read().decode("utf-8")
        c.close()
        return out

    def test_defaults_and_explicit_values_reach_the_engine(self):
        self.assertEqual(self.post({"prompt": "hi"})[0], 200)
        self.assertEqual((self.calls[-1]["max_same_run"], self.calls[-1]["max_repeat_ngram"]),
                         (MAX_SAME_RUN, MAX_REPEAT_NGRAM))
        self.assertEqual(self.post({"prompt": "hi", "max_same_run": None, "max_repeat_ngram": [6, 2]})[0], 200)
        self.assertEqual((self.calls[-1]["max_same_run"], self.calls[-1]["max_repeat_ngram"]), (None, [6, 2]))
        self.assertEqual(self.post({"prompt": "hi", "max_same_run": 20, "max_repeat_ngram": 0})[0], 200)
        self.assertEqual((self.calls[-1]["max_same_run"], self.calls[-1]["max_repeat_ngram"]), (20, 0))

    def test_bad_guard_values_are_a_400(self):
        for body in ({"max_same_run": "many"}, {"max_repeat_ngram": "lots"},
                     {"max_repeat_ngram": [8]}, {"max_repeat_ngram": [8, 3, 1]}):
            status, text = self.post({"prompt": "hi", **body})
            self.assertEqual(status, 400, body)
            self.assertIn("max_repeat_ngram", text)
        self.assertEqual(self.calls, [])                      # none of them reached the engine


if __name__ == "__main__":
    unittest.main()
