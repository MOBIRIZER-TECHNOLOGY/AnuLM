"""EmbeddingGemma (onnx-community/embeddinggemma-300m-ONNX, q4) on the CPU, the same way the phone runs it.

One text at a time (batch 1, no padding), ids from gemma_tok.GemmaTokenizer (the port the app uses), the
model's own `sentence_embedding` output (mean pool + dense + L2 norm), then Matryoshka: keep the first
`dims` numbers and L2-normalise again. Prompts are the model card's:
  query    "task: search result | query: {q}"
  document "title: {title | none} | text: {text}"

    from embed import Embedder; e = Embedder(); v = e.query("गोले का आयतन", dims=256)
    python -X utf8 embed.py vectors <chunks.jsonl> <dims> <out.f16>   (used by build_pack.py --vectors)

Chunk vectors are made here, on the PC, once per pack; the phone never embeds a chunk (only the student's
question, at search time). The JSON printed with the vectors is the manifest's "embedding" block: it pins the
model (repo, revision, sha256 of every file), the prompts and their version, dims and count; the SDK uses the
vectors only with that model (ai.anulm.sdk.rag.Pack, PackStore) and EmbedDrift.check compares a few chunks
embedded on the phone with these vectors at start-up.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gemma_tok import GemmaTokenizer  # noqa: E402

MODEL_DIR = Path(os.environ.get("ANULM_EMBED_DIR", "C:/workspace/AnuLM/data/models/embeddinggemma"))
MODEL_FILE = "onnx/model_q4.onnx"
MODEL_REPO = "onnx-community/embeddinggemma-300m-ONNX"
MODEL_REVISION = "5090578d9565bb06545b4552f76e6bc2c93e4a66"
PROMPT_QUERY = "task: search result | query: "
PROMPT_DOC = "title: {title} | text: "
# Names the two prompts above (the model card's retrieval prompts). Change it whenever a prompt changes: the
# manifest carries it, the phone's store keeps it (meta prompt_version), and old vectors are then known to differ.
PROMPT_VERSION = "embeddinggemma-retrieval-v1"
MAX_TOKENS = 512          # chunks are 250-600 characters (< 300 tokens); the phone uses the same cap


def doc_text(chunk: dict, title: bool = True) -> str:
    t = f"{chunk.get('chapter', '')}: {chunk.get('topic', '')}".strip(": ") if title else "none"
    return PROMPT_DOC.format(title=t or "none") + chunk["text"]


class Embedder:
    def __init__(self, model_dir: Path = MODEL_DIR, threads: int = 4):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        o.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(model_dir / MODEL_FILE), o, providers=["CPUExecutionProvider"])
        self.tok = GemmaTokenizer(str(model_dir / "tokenizer.model"))

    def embed(self, text: str, dims: int = 768) -> np.ndarray:
        ids = self.tok.encode(text)
        if len(ids) > MAX_TOKENS:
            ids = ids[:MAX_TOKENS - 1] + [GemmaTokenizer.EOS]
        a = np.asarray([ids], dtype=np.int64)
        _, v = self.sess.run(None, {"input_ids": a, "attention_mask": np.ones_like(a)})
        return truncate(v[0], dims)

    def query(self, q: str, dims: int = 768) -> np.ndarray:
        return self.embed(PROMPT_QUERY + q, dims)


def truncate(v: np.ndarray, dims: int) -> np.ndarray:
    v = np.asarray(v[:dims], dtype=np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def sha256_file(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _vectors_cli(chunks_file: str, dims: int, out: str) -> None:
    import json
    chunks = [json.loads(l) for l in open(chunks_file, encoding="utf-8") if l.strip()]
    e = Embedder(threads=1)
    v = np.stack([e.embed(doc_text(c), dims) for c in chunks]).astype("<f2")
    Path(out).write_bytes(v.tobytes())
    print(json.dumps({
        "model": f"{MODEL_REPO} (converted from google/embeddinggemma-300m), {MODEL_FILE}", "revision": MODEL_REVISION,
        "model_sha256": {MODEL_FILE: sha256_file(MODEL_DIR / MODEL_FILE),
                         MODEL_FILE + "_data": sha256_file(MODEL_DIR / (MODEL_FILE + "_data")),
                         "tokenizer.model": sha256_file(MODEL_DIR / "tokenizer.model")},
        "prompt_doc": PROMPT_DOC.format(title="{chapter}: {topic}") + "{text}", "prompt_query": PROMPT_QUERY + "{query}",
        "prompt_version": PROMPT_VERSION, "count": len(chunks), "dims": dims}, ensure_ascii=False))


def _qvectors_cli(qa_file: str, dims: int, out: str) -> None:
    """Answer-bank questions (qa.jsonl rows) with the QUERY prompt: a child's question is matched against
    our questions, both sides questions (edtech/packs/vectors/qa_bench.py)."""
    import json
    rows = [json.loads(l) for l in open(qa_file, encoding="utf-8") if l.strip()]
    e = Embedder(threads=4)
    v = np.stack([e.query(r["question"], dims) for r in rows]).astype("<f2")
    Path(out).write_bytes(v.tobytes())
    print(json.dumps({"model_sha256": {MODEL_FILE: sha256_file(MODEL_DIR / MODEL_FILE)},
                      "prompt": PROMPT_QUERY + "{question}", "prompt_version": PROMPT_VERSION,
                      "count": len(rows), "dims": dims}, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "vectors":
        _vectors_cli(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif len(sys.argv) == 5 and sys.argv[1] == "qvectors":
        _qvectors_cli(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    else:
        print(__doc__)
