"""
A tiny web UI for talking to an AnuLM checkpoint.

    python -m anulm serve --ckpt ckpt_hindi_mixed18k.pt
    # then open http://localhost:8000

Stdlib only (http.server + json), no Flask. Loads the checkpoint once (a .pt
or a folder from export_hf.py), serves web/index.html at /, model facts at
/info, and generation at POST /generate with a JSON body
{prompt, max_tokens, temperature, top_k, seed, mode, repetition_penalty,
max_same_run, max_repeat_ngram}; mode is "continue", "question" or
"translate", and one the checkpoint has no template for falls back to
"continue" and says so in the reply. The last two are the loop guard
(RepeatGuard below): on by default, null to switch either off.

What to expect depends on the checkpoint, and the page adapts from /info:

  * a base model continues whatever you type (Hindi article style);
  * a question-tuned or translation checkpoint offers those modes;
  * the Python coder (ckpt_coder_sft.pt, docs/MODEL_CARD.md) offers
    "write a function" (the MBPP setting, 12.5% pass@1) and "continue the
    code" (the HumanEval setting), greedy by default as it was evaluated.

Every checkpoint invents things; run the code, check the facts.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
import uuid
from collections import deque
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from anulm.data.make_qa import template_for, translation_lang
from anulm.model import AnuLM, load_checkpoint

HERE = Path(__file__).resolve().parents[2]
INDEX = HERE / "web" / "index.html"
# A /generate body is a prompt and a few numbers; the prompt is cut to the
# context (at most 2,048 tokens) anyway, so 1 MB is generous.
MAX_BODY_BYTES = 1 << 20
# The loop guard's defaults (RepeatGuard): the same id more than 12 times in
# a row, or the same 8-token window a 3rd time, ends a reply. None turns one
# off. A legitimate repeat stays well under both: "no no no" is a run of 3,
# ten billion is nine zeros with the digit tokenizer, a sentence said twice
# is allowed and only the third copy is cut.
MAX_SAME_RUN = 12
MAX_REPEAT_NGRAM = (8, 3)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass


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


class Engine:
    """One loaded checkpoint plus a lock: the GPU model is not re-entrant."""

    def __init__(self, ckpt: str, device: str):
        ck = load_checkpoint(ckpt, device)          # a .pt, or a folder from export_hf.py
        cfg = ck["cfg"]
        # grouped = one grouped GEMM per projection, bf16, CUDA only; sparse
        # is the portable path. A checkpoint trained with either decodes with
        # either, so pick by device rather than by what the checkpoint says.
        cfg = replace(cfg, moe_impl="grouped" if device.startswith("cuda") else "sparse")
        self.cfg, self.device = cfg, device
        self.model = AnuLM(cfg).to(device).eval()
        self.model.load_state_dict(ck["model"])
        self.model.text_vocab = ck.get("speech_text_vocab")      # set on the one joint model (omni_train.py)
        self.tok = None
        if getattr(cfg, "tokenizer_path", None):
            from anulm.hf_tok import load_tokenizer       # the project's BPE or a HF tokenizer.json
            self.tok = load_tokenizer(cfg.tokenizer_path)
            self.eos_id = self.tok.eos_id if cfg.vocab_size > self.tok.eos_id else None
        else:
            self.eos_id = 257
        # A fine-tuned checkpoint (finetune.py) carries the prompt template it
        # was trained on; with it the page offers a question mode.
        self.qa_template = ck.get("qa_template")
        # Newer fine-tunes carry one template per language; older ones a
        # single Hindi template, which template_for falls back to.
        self.qa_templates = ck.get("qa_templates") or ({"hi": self.qa_template} if self.qa_template else None)
        # And the other way round. A .pt from finetune.py carries both keys,
        # but export_hf.py writes only the plural -- so a checkpoint loaded
        # from an exported folder, which is how everyone loads the released
        # ones, had qa_template None and /info reported a plain base model.
        # The page then hid "answer a question" on the question-answering
        # model while the capability worked perfectly if you called it.
        if self.qa_template is None and self.qa_templates:
            self.qa_template = (self.qa_templates.get("hi")
                                or next(iter(self.qa_templates.values())))
        # The coder was tuned with the code32k tokenizer on Python pairs. It
        # inherits every template in make_qa.PROMPTS (finetune.py saves them
        # all), so without this flag the page would offer translation.
        tok_name = Path(cfg.tokenizer_path).stem if self.tok else ""
        self.coder = (tok_name.startswith("code")
                      or str(ck.get("base_ckpt") or "").startswith("ckpt_coder")
                      or Path(ckpt).name.startswith("ckpt_coder"))
        total, active = self.model.num_params()
        self.info = {
            "qa_template": self.qa_template, "base_ckpt": ck.get("base_ckpt"),
            "coder": self.coder,
            "translate": bool(self.qa_templates and "en-hi" in self.qa_templates and not self.coder),
            "ckpt": Path(ckpt).name, "step": ck.get("step"), "val_loss": ck.get("val_loss"),
            "params_total_m": round(total / 1e6, 1), "params_active_m": round(active / 1e6, 1),
            "attn": cfg.attn, "layers": cfg.n_layer, "experts": cfg.num_experts,
            "top_k": cfg.num_experts_per_tok, "block_size": cfg.block_size,
            "tokenizer": Path(cfg.tokenizer_path).stem if self.tok else "bytes",
            "vocab": cfg.vocab_size, "device": device,
        }
        self.lock = threading.Lock()
        # Warm up: the first CUDA call and the grouped-GEMM weight stack are slow.
        self.generate("def f(" if self.coder else "भारत", 4, 0.8, 50, 0)



    def encode(self, s: str) -> list[int]:
        """Ids for `s` with the checkpoint's tokenizer, or UTF-8 bytes for a byte
        model. Never empty: an empty prompt becomes a space or a newline."""
        if self.tok:
            return self.tok.encode(s) or self.tok.encode(" ")
        return list(s.encode("utf-8")) or [10]

    def decode(self, ids) -> str:
        """Text for `ids`; a byte model drops ids >= 256 (BOS, EOS, PAD)."""
        if self.tok:
            return self.tok.decode(ids)
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")

    def decode_complete(self, ids) -> str:
        """`decode` for text still being generated: a trailing, incomplete UTF-8
        character is held back instead of showing as U+FFFD (api.py streams
        with it). A tokenizer without byte-level decoding falls back to `decode`."""
        if self.tok:
            fn = getattr(self.tok, "decode_complete", None)
            return fn(ids) if fn else self.tok.decode(ids)
        from anulm.bpe import complete_utf8
        return complete_utf8(bytes(i for i in ids if i < 256))

    def generate(self, prompt: str, max_tokens: int, temperature: float, top_k: int, seed: int,
                 mode: str = "continue", repetition_penalty: float = 1.0,
                 max_same_run=MAX_SAME_RUN, max_repeat_ngram=MAX_REPEAT_NGRAM):
        """Sample a completion of `prompt` under the lock, with `seed` set first.
        "question" and "translate" wrap the prompt in the checkpoint's
        template; without one they fall back to "continue", and the returned
        `mode` says which ran. `max_same_run` and `max_repeat_ngram` are the
        loop guard (RepeatGuard), on by default; None switches one off.
        Returns {prompt, completion, tokens, seconds, stopped_at_eos,
        stopped_by_guard, mode}; `stopped_by_guard` is "same_run", "ngram"
        or None."""
        if mode == "translate" and self.qa_templates and "en-hi" in self.qa_templates and not self.coder:
            prompt = self.qa_templates[translation_lang(prompt)].format(q=" ".join(prompt.split()))
        elif mode == "question" and self.qa_templates:
            prompt = template_for(prompt.strip(), self.qa_templates).format(q=prompt.strip())
        elif mode in ("question", "translate"):
            mode = "continue"                       # no template: report what actually ran
        ids = self.encode(prompt)[-(self.cfg.block_size - 1):]
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        guard = RepeatGuard(max_same_run, max_repeat_ngram)
        # One row, so the (B, 1) tensor the model hands on_token is one id.
        # With both rules off no hook is installed and the loop is as before.
        on_token = (lambda nxt: guard.push(int(nxt[0, 0]))) if guard.enabled else None
        with self.lock:
            torch.manual_seed(seed)
            t0 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
                out = self.model.generate(x, max_tokens, temperature=temperature,   # 0 = exact greedy
                                          top_k=top_k or None, eos_id=self.eos_id,
                                          repetition_penalty=repetition_penalty, on_token=on_token)
            dt = time.time() - t0
        new = out[0, len(ids):].tolist()
        stopped = self.eos_id is not None and self.eos_id in new
        # Decode only what came before EOS: a HF tokenizer would otherwise
        # write the control token ("<|endoftext|>") into the reply.
        text = self.decode(new[:new.index(self.eos_id)] if stopped else new)
        if mode == "translate":
            text = text.strip().split("\n")[0]      # one sentence out
        elif mode == "question" and not self.coder:
            # A tuned model ends its answer with EOS; only when it ran on
            # without EOS is the first line the answer.
            text = text.strip() if stopped else text.strip().split("\n")[0]
        elif mode == "question":
            text = text.strip("\n")                  # code spans lines: keep all of it
        return {"prompt": prompt, "completion": text, "tokens": len(new),
                "seconds": round(dt, 2), "stopped_at_eos": stopped,
                "stopped_by_guard": guard.tripped, "mode": mode}


def make_handler(engine: Engine):
    """The request handler class bound to `engine`: GET / and /info, POST
    /generate (max_tokens clamped to 1..400). Errors come back as JSON with
    a status code instead of killing the server."""
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/info":
                self._json(engine.info)
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            if self.path != "/generate":
                return self._json({"error": "not found"}, 404)
            try:
                n = int(self.headers.get("Content-Length", 0))
            except ValueError:
                return self._json({"error": "bad Content-Length"}, 400)
            # n comes straight from the client: without a cap one request could
            # ask the server to allocate and wait for gigabytes.
            if n < 0 or n > MAX_BODY_BYTES:
                return self._json({"error": f"request body must be at most {MAX_BODY_BYTES} bytes"}, 413)
            try:
                req = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            except (UnicodeDecodeError, ValueError):
                return self._json({"error": "the body must be UTF-8 JSON"}, 400)
            if not isinstance(req, dict):
                return self._json({"error": "the body must be a JSON object"}, 400)
            prompt = str(req.get("prompt", "")).strip()
            if not prompt:
                return self._json({"error": "empty prompt"}, 400)
            try:                                         # a client's mistake is a 400, not a 500
                kw = dict(max_tokens=max(1, min(int(req.get("max_tokens", 150)), 400)),
                          temperature=float(req.get("temperature", 0.8)),
                          top_k=int(req.get("top_k", 50)),
                          seed=int(req.get("seed", 1337)),
                          mode=req.get("mode") if req.get("mode") in ("question", "translate") else "continue",
                          repetition_penalty=float(req.get("repetition_penalty", 1.0)),
                          max_same_run=req.get("max_same_run", MAX_SAME_RUN),
                          max_repeat_ngram=req.get("max_repeat_ngram", MAX_REPEAT_NGRAM))
                RepeatGuard(kw["max_same_run"], kw["max_repeat_ngram"])     # checks the two guard values
            except (TypeError, ValueError):
                return self._json({"error": "max_tokens, temperature, top_k, seed and repetition_penalty "
                                            "must be numbers; max_same_run an integer or null and "
                                            "max_repeat_ngram an integer, an [n, times] pair or null"}, 400)
            try:
                self._json(engine.generate(prompt, **kw))
            except Exception:                            # report, don't die
                # The details (exception text, file paths) go to the server log
                # only; the client gets an id to quote, which finds them there.
                eid = uuid.uuid4().hex[:12]
                print(f"error {eid} on POST /generate:\n{traceback.format_exc()}", file=sys.stderr, flush=True)
                self._json({"error": f"internal error (id {eid}); the server log has the details"}, 500)

        def log_message(self, fmt, *args):             # one quiet line per request
            print(f"{self.address_string()} {fmt % args}")

    return Handler


def main():
    """Command-line entry point: load `--ckpt` on `--device` and serve it on
    `--host`:`--port` until Ctrl+C."""
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="ckpt_hindi_mixed18k.pt")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    print(f"loading {args.ckpt} on {args.device} ...")
    engine = Engine(args.ckpt, args.device)
    i = engine.info
    print(f"  {i['params_total_m']}M params ({i['params_active_m']}M active), "
          f"{i['attn']} x{i['layers']}, {i['experts']} experts top-{i['top_k']}, "
          f"tokenizer {i['tokenizer']}, step {i['step']}")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"serving on http://{args.host}:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
