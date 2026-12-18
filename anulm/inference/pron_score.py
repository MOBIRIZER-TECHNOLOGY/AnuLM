"""Pronunciation step 1 (docs/PLAN_AUDIO_PRONUNCIATION.md): how well each word of a known sentence was
said, from AnuLM's own ear, with no training.

The child is asked to say a known sentence. Instead of decoding freely and comparing words (what the
app does now), we feed the audio and then the *target* sentence and read, for every target token, how
likely the model found it after hearing the audio ("goodness of pronunciation", teacher-forced):

    <|speech|> [audio] <|text|>  " the cat sat" EOS
                                   ^ log p of each target token given the audio and the words before it

A clearly said word is likely; a mispronounced or missing one is not. Per word we keep:
  lp      mean log p of its tokens
  lp_min  the worst token's log p (one bad sound in a long word)
  gop     mean of log p(target) - log p(best token): 0 when the target is the model's own first choice
Pauses come from the waveform alone (energy, 20 ms frames): long silences inside the sentence.

    sm, enc, tok = speech_encoder.load_trained("ckpt_omni_tools.pt", "cuda")
    r = score(sm, enc, tok, read_wav("x.wav", 16000), "the cat sat on the mat")
"""
from __future__ import annotations

import re

import numpy as np
import torch

RATE = 16000


def words_of(text: str) -> list[str]:
    """The sentence as the ear was trained on it: lowercase words, letters and apostrophes."""
    return re.findall(r"[a-z0-9']+", text.lower())


def word_ids(tok, words: list[str]) -> list[list[int]]:
    """Token ids per word, each with its leading space, as in training (" " + text)."""
    return [tok.encode(" " + w) for w in words]


@torch.no_grad()
def score(sm, enc, tok, audio: np.ndarray, text: str, device: str = "cuda") -> dict:
    words = words_of(text)
    per = word_ids(tok, words)
    answer = [t for ids in per for t in ids] + [tok.eos_id]
    states = torch.from_numpy(enc.encode(audio)).to(device, next(sm.proj.parameters()).dtype)
    embeds, targets = sm.build(states, [], answer)
    ac = torch.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else torch.autocast("cpu", enabled=False)
    with ac:
        logits, _ = sm.model(None, targets=targets[None], embeds=embeds[None])
    logp = torch.log_softmax(logits[0].float(), -1)
    pos = (targets >= 0).nonzero()[:, 0]
    tgt = targets[pos]
    lp = logp[pos, tgt]
    gop = lp - logp[pos].max(-1).values
    lp, gop = lp.cpu().numpy(), gop.cpu().numpy()
    out, k = [], 0
    for w, ids in zip(words, per):
        n = len(ids)
        out.append({"w": w, "lp": float(lp[k:k + n].mean()), "lp_min": float(lp[k:k + n].min()),
                    "gop": float(gop[k:k + n].mean())})
        k += n
    return {"words": out, "eos_lp": float(lp[-1]), **pauses(audio, len(words))}


def pauses(audio: np.ndarray, n_words: int, frame: float = 0.02, min_pause: float = 0.3) -> dict:
    """Silences inside the speech (not before or after), from frame energy."""
    n = int(RATE * frame)
    f = audio[: len(audio) // n * n].reshape(-1, n)
    rms = np.sqrt((f.astype(np.float64) ** 2).mean(1) + 1e-12)
    if len(rms) == 0:
        return {"pauses": 0, "longest_pause": 0.0, "speech_s": 0.0, "rate": 0.0}
    thr = max(np.percentile(rms, 10) * 3, rms.max() * 0.05)
    sp = np.nonzero(rms > thr)[0]
    if len(sp) == 0:
        return {"pauses": 0, "longest_pause": 0.0, "speech_s": 0.0, "rate": 0.0}
    gaps = np.diff(sp) - 1                       # silent frames between speech frames
    long = gaps[gaps * frame >= min_pause] * frame
    span = (sp[-1] - sp[0] + 1) * frame
    return {"pauses": int(len(long)), "longest_pause": float(long.max()) if len(long) else 0.0,
            "speech_s": float(span), "rate": float(n_words / span) if span else 0.0}
