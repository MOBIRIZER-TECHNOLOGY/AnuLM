"""A small, dependency-free port of the EmbeddingGemma (Gemma 3) SentencePiece BPE tokenizer.

Mirrors GemmaTokenizer.kt in the Android app line by line, so the phone and the PC give the same ids;
check it against the reference with:  python -X utf8 edtech/packs/vectors/gemma_tok.py <tokenizer.model> [texts.jsonl ...]

Rules (from tokenizer.model's spec: model_type BPE, byte_fallback, no dummy prefix, identity normaliser):
  1. spaces become U+2581 "▁";
  2. user-defined pieces (type 4: "\n" runs, "▁▁" runs, <table> tags ...) are cut out first, longest match;
  3. the rest starts as one symbol per code point (unknown code point -> its UTF-8 bytes as <0xXX> pieces);
  4. repeatedly merge the adjacent pair whose joined string is a normal piece (type 1) with the highest
     score (leftmost on a tie), until no pair joins;
  5. ids are framed as <bos> ... <eos> (2 ... 1), as the HF tokenizer's post-processor does.
"""
from __future__ import annotations

import heapq
import struct
import sys


def _varint(b: bytes, i: int) -> tuple[int, int]:
    v = s = 0
    while True:
        x = b[i]; i += 1
        v |= (x & 0x7F) << s; s += 7
        if x < 0x80:
            return v, i


def read_pieces(path: str) -> list[tuple[str, float, int]]:
    """(piece, score, type) for every piece in a SentencePiece ModelProto (field 1, repeated)."""
    b = open(path, "rb").read()
    out, i = [], 0
    while i < len(b):
        key, i = _varint(b, i)
        f, wt = key >> 3, key & 7
        if wt == 2:
            n, i = _varint(b, i)
            body, i = b[i:i + n], i + n
            if f == 1:
                piece, score, typ, j = "", 0.0, 1, 0
                while j < len(body):
                    k, j = _varint(body, j)
                    ff, ww = k >> 3, k & 7
                    if ww == 2:
                        m, j = _varint(body, j); s = body[j:j + m]; j += m
                        if ff == 1: piece = s.decode("utf-8")
                    elif ww == 5:
                        if ff == 2: score = struct.unpack("<f", body[j:j + 4])[0]
                        j += 4
                    elif ww == 0:
                        v, j = _varint(body, j)
                        if ff == 3: typ = v
                    elif ww == 1: j += 8
                out.append((piece, score, typ))
        elif wt == 0: _, i = _varint(b, i)
        elif wt == 5: i += 4
        elif wt == 1: i += 8
        else: raise ValueError(f"wire type {wt}")
    return out


class GemmaTokenizer:
    BOS, EOS, PAD = 2, 1, 0

    def __init__(self, path: str):
        ps = read_pieces(path)
        self.normal = {p: (i, s) for i, (p, s, t) in enumerate(ps) if t == 1}
        self.user = {p: i for i, (p, s, t) in enumerate(ps) if t == 4}
        self.byte = {p: i for i, (p, s, t) in enumerate(ps) if t == 6}
        self.unk = next(i for i, (p, s, t) in enumerate(ps) if t == 2)
        self.max_user = max(len(p) for p in self.user)

    def _bpe(self, text: str) -> list[int]:
        sym = list(text)                     # code points
        if not sym:
            return []
        n = len(sym)
        prev = list(range(-1, n - 1)); nxt = list(range(1, n + 1)); nxt[-1] = -1
        alive = [True] * n
        heap: list = []

        def push(a: int) -> None:
            b = nxt[a]
            if b < 0: return
            hit = self.normal.get(sym[a] + sym[b])
            if hit is not None:
                heapq.heappush(heap, (-hit[1], a, sym[a], sym[b]))

        for a in range(n - 1): push(a)
        while heap:
            _, a, la, rb = heapq.heappop(heap)
            b = nxt[a] if alive[a] else -1
            if b < 0 or not alive[b] or sym[a] != la or sym[b] != rb:
                continue                      # stale
            sym[a] = la + rb; alive[b] = False
            nxt[a] = nxt[b]
            if nxt[b] >= 0: prev[nxt[b]] = a
            if prev[a] >= 0: push(prev[a])
            push(a)
        ids = []
        i = 0
        while i >= 0 and i < n:
            if alive[i]:
                s = sym[i]
                hit = self.normal.get(s)
                if hit is not None: ids.append(hit[0])
                else:
                    for byt in s.encode("utf-8"):
                        ids.append(self.byte.get(f"<0x{byt:02X}>", self.unk))
            i = nxt[i] if alive[i] else i + 1
        return ids

    def encode(self, text: str, frame: bool = True) -> list[int]:
        t = text.replace(" ", "▁")
        ids, start, i = [], 0, 0
        while i < len(t):
            m = None
            for L in range(min(self.max_user, len(t) - i), 0, -1):
                if t[i:i + L] in self.user:
                    m = t[i:i + L]; break
            if m is None:
                i += 1; continue
            ids += self._bpe(t[start:i]); ids.append(self.user[m])
            i += len(m); start = i
        ids += self._bpe(t[start:])
        return [self.BOS] + ids + [self.EOS] if frame else ids


if __name__ == "__main__":
    import json
    import sentencepiece as spm
    tok = GemmaTokenizer(sys.argv[1])
    ref = spm.SentencePieceProcessor(model_file=sys.argv[1])
    texts = ["AP ka 10th term kaise nikale", "  two  spaces\nnew 12345 ²", "गोले का आयतन", "x² + 5x + 6 = 0 ⇒ (x+2)(x+3)", "a\n\n\nb  \t c", "😀 emoji 𝛑 ½"]
    for f in sys.argv[2:]:
        for l in open(f, encoding="utf-8"):
            if l.strip():
                o = json.loads(l)
                texts += [v for k, v in o.items() if isinstance(v, str)]
                texts += [s for v in o.values() if isinstance(v, list) for s in v if isinstance(s, str)]
    bad = 0
    for t in texts:
        a, b = tok.encode(t, frame=False), ref.encode(t)
        if a != b:
            bad += 1
            if bad <= 5: print("DIFF", repr(t[:80]), a[:20], b[:20])
    print(f"{len(texts)} texts, {bad} differ from sentencepiece")
