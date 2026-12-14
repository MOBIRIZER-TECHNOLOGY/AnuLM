"""
AnuLM training loop.

    python -m anulm train --preset tiny-gqa --steps 2000
    python -m anulm train --preset tiny-mla --data mycorpus.txt --device cuda --compile
    python -m anulm train --preset 1b --data data/v3/meta.json ...   # docs/PLAN_1B.md

With a plain text file, tokenisation is byte-level, so any script works out of
the box -- Devanagari, Tamil, Latin, code-mixed Hinglish -- without a tokenizer
to train first. Bytes have the worst fertility (tokens per word) and cost
nothing to set up; the project's own BPE (bpe.py, multi32k) is what the real
runs use, through a pre-encoded corpus (`--data <meta.json or .bin>`).
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from anulm.bigram_teacher import teacher_kl, teacher_weight
from anulm.bpe import DOC_SEP
from anulm.model import AnuLM, AnuLMConfig, Router, UnsafeCheckpointError, safe_load

# `--preset` names -> AnuLMConfig builders (anulm/model.py).
PRESETS = {"tiny-gqa": AnuLMConfig.tiny_gqa, "tiny-mla": AnuLMConfig.tiny_mla,
           "350m": AnuLMConfig.base_350m, "1b": AnuLMConfig.base_1b}


def atomic_save(obj, path) -> None:
    """torch.save, but a kill mid-write cannot destroy the existing file.

    `<out>.last` is 4.8 GB on the 400M coder and takes seconds to write.
    Killed in the middle -- and on Windows a scheduled task shares the
    interactive console, so Ctrl+C reaches it -- `torch.save` leaves a
    truncated zip that `torch.load` refuses with "failed finding central
    directory", i.e. the resume point is gone. That happened at step
    265,000 of the coder run on 2026-09-12 and cost the optimizer state.
    Write beside it and rename: `os.replace` is atomic within a volume, so
    the old checkpoint survives until the new one is complete.
    """
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)

HERE = Path(__file__).resolve().parents[2]

# A tiny multilingual fallback so the script runs with no data and no network.
FALLBACK = """भारत एक विशाल देश है जहाँ अनेक भाषाएँ बोली जाती हैं।
India is a vast country where many languages are spoken.
தமிழ் ஒரு பழமையான மொழி ஆகும்.
ಕನ್ನಡ ಭಾಷೆಯು ಸುಂದರವಾಗಿದೆ.
আমি বাংলায় গান গাই।
Yaar, this code-mixing is totally normal na?
मैं office जा रहा हूँ, meeting है आज।
The quick brown fox jumps over the lazy dog.
"""


def load_bytes(path: str | None) -> torch.Tensor:
    """Return the corpus as a tensor of ids. Bytes 0..255 map to ids 0..255.
    At every DOC_SEP an EOS (257) is inserted, which needs int16 storage; a
    corpus without separators stays uint8 -- one document, no EOS."""
    if path:
        raw = Path(path).read_bytes()
    else:
        default = HERE / "data" / "input.txt"
        if default.exists():
            raw = default.read_bytes()
        else:
            default.parent.mkdir(parents=True, exist_ok=True)
            try:
                import urllib.request
                url = ("https://raw.githubusercontent.com/karpathy/char-rnn/"
                       "master/data/tinyshakespeare/input.txt")
                raw = urllib.request.urlopen(url, timeout=15).read()
                default.write_bytes(raw)
                print(f"downloaded tinyshakespeare -> {default}")
            except Exception as e:
                print(f"no data and download failed ({type(e).__name__}); "
                      f"using the built-in fallback corpus")
                raw = (FALLBACK * 400).encode("utf-8")
                default.write_bytes(raw)
    # Text files written on Windows carry CRLF; the tokenizer path reads them
    # in text mode and never sees it, so the byte path normalises too -- one
    # byte per newline, and DOC_SEP matches whichever platform wrote the file.
    raw = raw.replace(b"\r\n", b"\n")
    sep = DOC_SEP.encode("utf-8")
    if sep not in raw:
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    parts = []
    for doc in raw.split(sep):
        if doc.strip():
            parts.append(torch.frombuffer(bytearray(doc), dtype=torch.uint8).to(torch.int16))
            parts.append(torch.tensor([BYTE_EOS], dtype=torch.int16))
    return torch.cat(parts)


BYTE_EOS = 257          # byte mode: 256 BOS, 257 EOS, 258 PAD


class WindowSampler:
    """Training windows without replacement, in epochs.

    Each epoch lays a grid of non-overlapping `block_size` windows over the
    data from a fresh random offset -- so window boundaries move between
    epochs -- and visits them in a fresh random order. Every token is seen once
    per epoch (bar the sub-window remainder at each end). Sampling with
    replacement, which this replaces, sees some windows three times and others
    never over the 1.25-2.4 epochs the 350M runs make.

    Restartable: `state()` / `load_state()` ride in the `.last` checkpoint so
    `--resume` continues the same permutation rather than restarting the epoch.
    """

    def __init__(self, n_tokens: int, block_size: int, batch_size: int, seed: int):
        self.n, self.bs, self.B = n_tokens, block_size, batch_size
        self.g = torch.Generator().manual_seed(seed)
        self.epoch = 0
        self._new_epoch()

    def _new_epoch(self):
        offset = int(torch.randint(self.bs, (1,), generator=self.g))
        n_win = (self.n - 1 - offset) // self.bs          # each window needs block_size + 1 ids
        if n_win < 1:
            raise RuntimeError(
                f"training split has {self.n} tokens but produced zero windows at block size {self.bs}; "
                f"provide more training data or reduce --block-size below {self.bs}"
            )
        starts = offset + self.bs * torch.arange(n_win)
        self.order = starts[torch.randperm(n_win, generator=self.g)]
        self.pos = 0

    def next(self) -> torch.Tensor:
        """The next `batch_size` window start offsets, (B,) int64. Starts a new
        epoch, with a fresh offset and order, when the current one cannot fill a
        whole batch; the leftover windows of that epoch are skipped."""
        if self.pos + self.B > len(self.order):
            self.epoch += 1
            self._new_epoch()
        ix = self.order[self.pos: self.pos + self.B]
        self.pos += self.B
        return ix

    @property
    def epochs_done(self) -> float:
        """Fractional epochs completed, for the training log."""
        return self.epoch + self.pos / max(len(self.order), 1)

    def state(self) -> dict:
        """Epoch, position, current order and generator state, for the `.last`
        checkpoint."""
        return {"epoch": self.epoch, "pos": self.pos, "order": self.order, "g": self.g.get_state()}

    def load_state(self, s: dict):
        """Restore what `state()` saved, so a resumed run continues the same order."""
        self.epoch, self.pos, self.order = s["epoch"], s["pos"], s["order"]
        self.g.set_state(s["g"])


def load_memmap(meta_path: str):
    """A corpus from experiments/build_v2.py: meta.json beside train.u16 and
    val.u16, raw uint16 token ids. Memory-mapped, so an 11B-token corpus costs
    no RAM up front -- torch.load of the same ids as one tensor would need 22 GB
    at once. The build holds out val by document hash, so no split here."""
    import json
    meta = json.load(open(meta_path))
    root = Path(meta_path).parent
    tr = np.memmap(root / meta["train"], dtype=np.uint16, mode="r")
    va = np.memmap(root / meta["val"], dtype=np.uint16, mode="r")
    return tr, va, meta


def load_encoded_splits(meta_path: str):
    """Load train/validation/test token files prepared by train_from_scratch.py."""
    import json
    from anulm.training.train_from_scratch import ENCODED_FORMAT, sha256
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    if meta.get("format") != ENCODED_FORMAT:
        raise RuntimeError(f"unsupported encoded corpus metadata: {meta_path}")
    blobs = {}
    for name, record in meta["splits"].items():
        path = Path(record["path"])
        if sha256(path) != record["sha256"]:
            raise RuntimeError(f"encoded {name} split changed after completion: {path}")
        blobs[name] = safe_load(path, map_location="cpu")
    train = blobs["train"]["ids"]
    val = blobs.get("validation", {}).get("ids")
    test = blobs.get("test", {}).get("ids")
    first = blobs["train"]
    for name, blob in blobs.items():
        if (blob["vocab_size"] != first["vocab_size"]
                or Path(blob["tokenizer"]).resolve() != Path(first["tokenizer"]).resolve()):
            raise RuntimeError(f"encoded {name} split uses a different tokenizer")
    combined = dict(first)
    combined["splits"] = meta["splits"]
    return train, val, test, combined


def interleaved_split(data: torch.Tensor, chunk: int = 262144, every: int = 10):
    """Hold out every `every`-th chunk of `chunk` tokens instead of the tail.

    The build scripts concatenate sources in order, so the tail is not a
    sample of the corpus. Measured on data/ctx_mix.multi32k.bin (Hindi,
    English, Python): 60 random windows from the first 30% were 43 Hindi /
    9 English / 8 code, and from the last 10% -- the default validation
    split -- 0 Hindi / 57 English / 3 code. Every val loss read on that file
    through the tail split is an English number. Interleaving gives the
    split the corpus's own mix (160 / 153 / 71 of 384 windows).
    """
    chunks = list(data.split(chunk))
    val = torch.cat(chunks[every // 2::every])
    train = torch.cat([c for i, c in enumerate(chunks) if i % every != every // 2])
    return train, val


def warn_if_spilling(device: str, frac: float = 0.92) -> bool:
    """Warn when the first step reserved nearly all of the card.

    On Windows (WDDM) an allocation past physical VRAM does not fail: the
    driver pages it to system RAM and the run continues 4x slower. Measured on
    the 16 GB card: batch 16 x 512 without --grad-ckpt reserved 19.3 GB and ran
    at 3,657 tok/s against 13,639 with it. Nothing errors, so check here.
    """
    total = torch.cuda.get_device_properties(device).total_memory
    peak = torch.cuda.max_memory_reserved(device)
    if peak > frac * total:
        print(f"WARNING: step 0 reserved {peak/2**30:.1f} of {total/2**30:.1f} GB. On Windows "
              f"this spills to system RAM silently and runs several times slower -- "
              f"lower --batch-size, or add --grad-ckpt / --ce-chunk.")
        return True
    return False


def make_batch(data: torch.Tensor, ix: torch.Tensor, block_size: int, device: str):
    """Inputs and next-token targets for the windows starting at `ix`: two
    (len(ix), block_size) int64 tensors on `device`, y shifted one id right of
    x. Accepts a tensor or a memory-mapped numpy array; pinned on CUDA so the
    copy can be asynchronous."""
    if isinstance(data, np.ndarray):            # a memory-mapped corpus (load_memmap)
        rows = np.stack([data[i: i + block_size + 1] for i in ix.tolist()]).astype(np.int64)
        x, y = torch.from_numpy(rows[:, :-1]), torch.from_numpy(rows[:, 1:])
    else:
        x = torch.stack([data[i: i + block_size] for i in ix]).long()
        y = torch.stack([data[i + 1: i + 1 + block_size] for i in ix]).long()
    if device.startswith("cuda"):
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def validate_split_lengths(train_data, val_data, test_data, block_size: int) -> None:
    """Raise a readable RuntimeError when a split is too short for one window
    at `block_size`, instead of an indexing error later. Train needs
    block_size + 1 tokens, validation and test block_size + 2; a split given
    as None is skipped."""
    if len(train_data) <= block_size:
        raise RuntimeError(
            f"training split has {len(train_data)} tokens; training needs at least {block_size + 1} "
            f"for block size {block_size}. Provide more training data or use a smaller --block-size."
        )
    minimum = block_size + 2
    for name, split in (("validation", val_data), ("test", test_data)):
        if split is not None and len(split) < minimum:
            raise RuntimeError(
                f"{name} split has {len(split)} tokens; evaluation needs at least {minimum} "
                f"for block size {block_size}. Provide more {name} data or use a smaller --block-size."
            )


def real_data_preflight(model, data, args) -> dict:
    """Run one real training batch without changing weights or training state."""
    if len(data) <= args.block_size:
        raise RuntimeError("training split is shorter than one preflight window")
    if args.device.startswith("cuda") and args.report_gpu_memory:
        torch.cuda.reset_peak_memory_stats(args.device)
    ix = torch.arange(args.batch_size) % (len(data) - args.block_size)
    x, y = make_batch(data, ix, args.block_size, args.device)
    routers = [(m, m.load_counts.detach().clone(), m.expert_bias.detach().clone())
               for m in model.modules() if isinstance(m, Router)]
    missing_aux = object()
    aux_losses = [(m, getattr(m, "aux_loss", missing_aux)) for m in model.modules()]
    was_training = model.training
    cpu_rng = torch.random.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state_all() if args.device.startswith("cuda") else None
    model.train()
    model.zero_grad(set_to_none=True)
    try:
        with args.autocast:
            _, loss = model(x, y)
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"real-data preflight produced non-finite loss: {loss.item()}")
        loss.backward()
        gradients = [(name, p.grad) for name, p in model.named_parameters() if p.grad is not None]
        if not gradients:
            raise RuntimeError("real-data preflight produced no gradients")
        for name, grad in gradients:
            if not torch.isfinite(grad).all().item():
                raise FloatingPointError(f"real-data preflight produced non-finite gradient: {name}")
        grad_norm = sum(float(g.detach().float().pow(2).sum()) for _, g in gradients) ** 0.5
        if not math.isfinite(grad_norm):
            raise FloatingPointError("real-data preflight produced a non-finite gradient norm")
        report = {"loss": float(loss.item()), "gradient_norm": grad_norm, "gradient_tensors": len(gradients)}
        if args.device.startswith("cuda"):
            torch.cuda.synchronize(args.device)
            if args.report_gpu_memory:
                report.update({
                    "allocated_gib": torch.cuda.memory_allocated(args.device) / 2**30,
                    "reserved_gib": torch.cuda.memory_reserved(args.device) / 2**30,
                    "peak_allocated_gib": torch.cuda.max_memory_allocated(args.device) / 2**30,
                    "peak_reserved_gib": torch.cuda.max_memory_reserved(args.device) / 2**30,
                })
    finally:
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            for router, load_counts, expert_bias in routers:
                router.load_counts.copy_(load_counts)
                router.expert_bias.copy_(expert_bias)
        for module, aux_loss in aux_losses:
            if aux_loss is missing_aux:
                if hasattr(module, "aux_loss"):
                    del module.aux_loss
            else:
                module.aux_loss = aux_loss
        model.train(was_training)
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    print(f"preflight: real-data forward/backward passed | loss {report['loss']:.4f} | "
          f"gradient norm {grad_norm:.4f} across {len(gradients)} tensors", flush=True)
    if "peak_reserved_gib" in report:
        print(f"preflight GPU memory: {report['peak_allocated_gib']:.2f} GiB peak allocated / "
              f"{report['peak_reserved_gib']:.2f} GiB peak reserved", flush=True)
    return report


def eval_windows(data: torch.Tensor, batch_size: int, block_size: int, iters: int, seed: int = 0):
    """The SAME windows every evaluation: a private generator, reseeded on each
    call. Two evals then differ only by the model, and evaluation no longer
    consumes the global RNG the training data order depends on.

    Kept exactly as it was, because every val loss in docs/RESULTS.md was read
    through it and changing which windows it returns would silently move all of
    them. `--eval-windows N` selects `strided_windows` instead."""
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(len(data) - block_size - 1, (batch_size,), generator=g)
            for _ in range(iters)]


def strided_windows(data: torch.Tensor, batch_size: int, block_size: int, n: int):
    """`n` windows spread evenly across the whole split, in batches.

    Two things this fixes about the random set above. It **covers** the split
    instead of sampling it, so the same number of windows carries less
    variance -- random draws clump, and a clump of one register (all code, or
    all headings) is exactly the accident that moves a small estimate. And it
    does not depend on `batch_size`: the random set redraws when the batch
    size changes, so two runs that differ only in `--batch-size` cannot be
    compared. Here `n` windows are `n` windows.

    Deterministic by construction, so there is nothing to cache: the same
    corpus and the same `n` give the same windows on any machine.
    """
    span = len(data) - block_size - 1
    assert span > 0, "validation split is shorter than one window"
    n = min(n, span)
    step = span / n
    # round-half-down on the midpoint of each cell: evenly spaced, no duplicates
    # until n approaches span, and independent of how they are then batched.
    idx = torch.tensor([int(i * step + step / 2) for i in range(n)], dtype=torch.long)
    return [idx[i:i + batch_size] for i in range(0, n, batch_size)]


def lr_at(step: int, args, start_step: int = 0) -> float:
    """Learning rate at `step`: linear warmup over `--warmup`, then cosine decay
    to `--min-lr` by `--steps`, or with `--schedule wsd` a flat peak and a
    linear decay over the last `--decay-frac`. On a resume from `start_step`,
    `--rewarmup` scales the cosine value up from 0 over that many steps."""
    if step < args.warmup:
        return args.lr * (step + 1) / max(args.warmup, 1)
    if getattr(args, "schedule", "cosine") == "wsd":
        # Warmup-stable-decay (MiniCPM, DeepSeek-V3): flat at the peak, then a
        # linear decay over the last --decay-frac of --steps. A phased run can
        # stop or be extended anywhere in the flat part without the jump a
        # cosine re-declared over new --steps makes; only the tail is final.
        decay_start = int(args.steps * (1 - args.decay_frac))
        if step < decay_start:
            return args.lr
        frac = min((step - decay_start) / max(args.steps - decay_start, 1), 1.0)
        return args.lr + (args.min_lr - args.lr) * frac
    progress = min((step - args.warmup) / max(args.steps - args.warmup, 1), 1.0)
    lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))
    # Extending a finished run (--resume with a larger --steps) lands mid-cosine,
    # several times the lr the weights last saw. --rewarmup ramps back up to
    # the schedule over N steps instead of jumping.
    rewarmup = getattr(args, "rewarmup", 0)
    if rewarmup and start_step and step < start_step + rewarmup:
        lr *= (step - start_step + 1) / rewarmup
    return lr


class OptimizerSet:
    """One handle over possibly several optimizers.

    Muon needs a companion AdamW for the 1D and embedding parameters, and the
    two run at very different base learning rates (0.02 vs 3e-4). The schedule
    scales every group by the same *factor* rather than assigning one absolute
    lr, so the ratio between them is preserved.
    """

    def __init__(self, opts):
        self.opts = opts if isinstance(opts, (list, tuple)) else [opts]
        self._base = [[g["lr"] for g in o.param_groups] for o in self.opts]

    def set_lr_scale(self, scale: float):
        """Set every param group's lr to its initial lr times `scale`."""
        for o, bases in zip(self.opts, self._base):
            for g, b in zip(o.param_groups, bases):
                g["lr"] = b * scale

    @property
    def lr(self):                       # representative lr, for logging
        """The first group's current lr."""
        return self.opts[0].param_groups[0]["lr"]

    def zero_grad(self, set_to_none=True):
        """zero_grad on every optimizer."""
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        """step every optimizer."""
        for o in self.opts:
            o.step()

    def state_dict(self):
        """A list with one state dict per optimizer, in construction order."""
        return [o.state_dict() for o in self.opts]

    def load_state_dict(self, sd):
        """Load the list `state_dict()` returned, one entry per optimizer."""
        for o, s in zip(self.opts, sd):
            o.load_state_dict(s)


def make_optimizer(model: AnuLM, args):
    """Weight-decay the matmul weights, not the norms/biases/router bias.

    The router's `expert_bias` is a buffer rather than a parameter precisely so
    it cannot end up here -- it is updated by its own rule, and letting AdamW
    or weight decay touch it would fight the balancing.
    """
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    fused = args.device.startswith("cuda") and "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
    if args.optimizer == "muon":
        from anulm.muon import build_optimizers
        opts, desc = build_optimizers(model, muon_lr=args.muon_lr, adamw_lr=args.lr,
                                      weight_decay=args.weight_decay, fused=fused)
        print(f"optimizer: {desc}")
        return OptimizerSet(opts)
    if args.optimizer == "adamw-lowmem":
        from anulm.training.adamw_lowmem import AdamWLowMem
        opt = AdamWLowMem(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
        print(f"optimizer: AdamW, bf16 moments, {sum(p.numel() for p in decay+no_decay)/1e6:.1f}M params")
        return OptimizerSet(opt)
    adamw = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
                              **({"fused": True} if fused else {}))
    print(f"optimizer: AdamW{' (fused)' if fused else ''}, "
          f"{sum(p.numel() for p in decay+no_decay)/1e6:.1f}M params")
    return OptimizerSet(adamw)


@torch.no_grad()
def evaluate(model, data, args, iters: int | None = None) -> tuple[float, float]:
    """(mean LM loss, its standard error) over a fixed set of windows (see eval_windows). In eval mode
    the router regularisers are off, so this is pure cross-entropy.

    **How many windows this needs.** The default of 20 iterations is 20 x
    batch_size windows -- 160 on the coder run, 82k tokens, 0.03% of a 278M
    token val split. Measured on `ckpt_coder.pt` at step 265,000, six
    different window sets of that size gave 3.11, 3.22, 3.26, 3.32, 3.37,
    3.48: a spread of 0.36 and a standard deviation of 0.125. At iters=100
    the standard error is 0.039, at 400 it is 0.019.

    The fixed seed means successive evals see the *same* windows, so the
    curve is internally consistent and its large moves are real -- phase 2
    of the coder run fell 0.160, well outside the noise. But a delta of
    0.01-0.03 read off this curve says nothing about the model, and
    best-checkpoint selection is picking between numbers that differ by
    less than the sampling error of the estimate. Use `--eval-iters 200`
    on a new run; it costs ~30 s per eval, under 2% of a 33-minute eval
    interval. It is not changed mid-run, because adding windows shifts the
    mean and breaks comparability with the run's earlier points.

    **Returns `(mean, standard_error)`,** and the log prints both, so the
    size of the delta you are reading is on the screen beside it rather
    than in this docstring. The error is the standard error of the mean
    across batches -- it describes how much this estimate would move if it
    had drawn different windows, which is the question being asked when two
    checkpoints are 0.01 apart. It does not describe how much the model
    would move on a different corpus.

    `--eval-windows N` swaps the random set for `strided_windows`, which
    covers the split evenly and does not change when the batch size does.
    """
    model.eval()
    fixed = getattr(args, "eval_windows", 0)
    if fixed:
        batches = strided_windows(data, args.batch_size, args.block_size, fixed)
    else:
        iters = iters if iters is not None else getattr(args, "eval_iters", 20)
        batches = eval_windows(data, args.batch_size, args.block_size, iters)
    losses = torch.zeros(len(batches))
    counts = torch.zeros(len(batches))
    for i, ix in enumerate(batches):
        x, y = make_batch(data, ix, args.block_size, args.device)
        with args.autocast:
            _, loss = model(x, y)
        losses[i] = loss.item()
        counts[i] = len(ix)
    model.train()
    # Weighted by windows, because a strided set can end in a short batch.
    mean = float((losses * counts).sum() / counts.sum())
    if len(batches) > 1:
        var = float((counts * (losses - mean) ** 2).sum() / counts.sum())
        sem = (var / len(batches)) ** 0.5
    else:
        sem = float("nan")
    return mean, sem


def main():
    """Command-line training entry point (`python -m anulm train`). Loads byte
    text, a BPE `.bin`, a memory-mapped `meta.json` corpus or encoded
    `splits.json`, builds the model from a preset, trains with periodic
    evaluation, and writes the best-val checkpoint to `--out` and a resume
    point to `<out>.last`. With a test split, the best checkpoint is scored on
    it at the end."""
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=list(PRESETS), default="tiny-gqa",
                   help="tiny-gqa = 17M, grouped-query attention (CPU is fine); tiny-mla = the same "
                        "scale with latent attention; 350m = 353M, needs a GPU and --grad-ckpt; "
                        "1b = 1,008M (284M active), needs --grad-ckpt and --optimizer adamw-lowmem")
    p.add_argument("--data", type=str, default=None)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-windows", type=int, default=0,
                   help="evaluate on N windows spread evenly over the split instead of "
                        "--eval-iters random batches. Deterministic, independent of "
                        "--batch-size, and lower variance for the same N. Off by default "
                        "so existing runs keep reading the same number; 400 is a good "
                        "value on a large split")
    p.add_argument("--eval-iters", type=int, default=20,
                   help="batches of --batch-size windows per evaluation. The "
                        "default 20 is cheap and NOISY: +/-0.125 on the coder "
                        "run's val split, so only moves larger than ~0.03 mean "
                        "anything. 200 costs ~30 s and cuts that ~3x. Changing "
                        "it mid-run breaks the curve's comparability.")
    p.add_argument("--test-iters", type=int, default=20,
                   help="batches for final-only test evaluation when a test split is supplied")
    p.add_argument("--report-gpu-memory", action="store_true",
                   help="report real-data preflight CUDA allocation and reservation")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--moe-impl", choices=["sparse", "dense", "grouped"], default="sparse",
                   help="sparse: one GEMM per expert (default, best in fp32 eager); "
                        "grouped: one grouped GEMM for all experts, bf16, static "
                        "shapes -- the one to use on a GPU and under --compile; "
                        "dense: every expert on every token, static but E/k x FLOPs")
    p.add_argument("--seq-balance-alpha", type=float, default=0.0,
                   help="DeepSeek-V3 sequence-wise balance loss weight (they use 1e-4)")
    p.add_argument("--router-z-alpha", type=float, default=0.0,
                   help="router z-loss weight (ST-MoE uses 1e-3)")
    p.add_argument("--sliding-window", type=int, default=None,
                   help="window size for the first --max-window-layers layers")
    p.add_argument("--max-window-layers", type=int, default=0)
    p.add_argument("--sample-with-replacement", action="store_true",
                   help="the pre-WindowSampler behaviour: random windows with "
                        "replacement from the global RNG. Kept for A/B runs.")
    p.add_argument("--cfg", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override any AnuLMConfig field on top of the preset, "
                        "e.g. --cfg num_shared_experts=0 num_experts=24. Values are "
                        "cast to the field's type; this is how the ablations run.")
    p.add_argument("--yarn", action="store_true",
                   help="enable YaRN band-blending (for context extension runs)")
    p.add_argument("--out", type=str, default=str(HERE / "ckpt.pt"))
    p.add_argument("--resume", action="store_true",
                   help="continue from <out>.last (weights + optimizer state)")
    p.add_argument("--stop-at", type=int, default=None,
                   help="end this invocation once this step is reached, after an eval "
                        "and a <out>.last save, so a multi-day run proceeds in phases "
                        "between which the machine may sleep; rerun with --resume to continue")
    p.add_argument("--init-from", type=str, default=None,
                   help="start from this checkpoint's weights only (continued pretraining); "
                        "ignored when --resume finds <out>.last")
    p.add_argument("--rewarmup", type=int, default=0,
                   help="on --resume, ramp the lr from 0 back to the schedule over "
                        "this many steps -- for extending a finished run with a "
                        "larger --steps, where the cosine would otherwise jump")
    p.add_argument("--optimizer", choices=["adamw", "muon", "adamw-lowmem"], default="adamw",
                   help="muon = Muon on 2D hidden weights + AdamW on the rest; "
                        "one momentum buffer instead of two moments, so 12 vs 16 "
                        "bytes/param, which is what makes 443M fit 8 GB. "
                        "adamw-lowmem = AdamW with bf16 moments, also 12 bytes/param, "
                        "without Muon's 2.6x step cost (anulm/training/adamw_lowmem.py)")
    p.add_argument("--muon-lr", type=float, default=0.02,
                   help="not comparable to --lr; Muon updates are orthogonalised")
    p.add_argument("--grad-ckpt", action="store_true",
                   help="recompute activations in backward; ~30%% slower, much "
                        "less activation memory")
    p.add_argument("--schedule", choices=["cosine", "wsd"], default="cosine",
                   help="wsd = warmup, flat at --lr, linear decay to --min-lr over the "
                        "last --decay-frac of --steps; extendable mid-run")
    p.add_argument("--decay-frac", type=float, default=0.2)
    p.add_argument("--ce-chunk", type=int, default=0,
                   help="compute lm_head + cross-entropy this many positions at a time "
                        "under checkpointing, never holding the full logit tensor "
                        "(model.enable_chunked_loss). 0 = off; 2048 is a good value")
    p.add_argument("--bigram-teacher", type=float, default=0.0,
                   help="KL weight toward the corpus bigram distribution, fading linearly "
                        "to 0 by --teacher-until of --steps (bigram_teacher.py). 2.0 was best "
                        "in the lab; 0 = off")
    p.add_argument("--teacher-until", type=float, default=0.5)
    p.add_argument("--val-interleave", action="store_true",
                   help="hold out every 10th 256k-token chunk instead of the last 10%%; "
                        "the tail of an ordered multi-source corpus is one source "
                        "(see interleaved_split). Off by default so earlier curves "
                        "stay comparable; use it on every new run")
    p.add_argument("--native-gqa", action="store_true",
                   help="GQA through SDPA's enable_gqa instead of repeat_interleave")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()
    if args.native_gqa:
        from anulm import model as _model
        _model.NATIVE_GQA = True

    torch.manual_seed(args.seed)
    dtype = (torch.bfloat16 if args.device.startswith("cuda")
             and torch.cuda.is_bf16_supported() else torch.float32)
    args.autocast = (torch.autocast(device_type="cuda", dtype=dtype)
                     if args.device.startswith("cuda") and dtype is torch.bfloat16
                     else torch.autocast(device_type="cpu", enabled=False))

    # --- data --------------------------------------------------------------
    # Two formats: raw text (byte-level, vocab 259) or a .bin from
    # `bpe.py encode` (token ids + metadata). bits/byte stays comparable across
    # both because the .bin remembers how many bytes each token covers.
    tokenizer_path, vocab_size, args.bytes_per_token = None, 259, 1.0
    test_data = None
    split_encoded = bool(args.data and args.data.endswith("splits.json"))
    memmapped = bool(args.data and args.data.endswith("meta.json"))
    if split_encoded:
        train_data, val_data, test_data, meta = load_encoded_splits(args.data)
        data = train_data
        vocab_size, tokenizer_path = meta["vocab_size"], meta["tokenizer"]
        args.bytes_per_token = meta["bytes_per_token"]
        print(f"document-grouped token data: {len(train_data)} train / "
              f"{len(val_data) if val_data is not None else 0} validation / "
              f"{len(test_data) if test_data is not None else 0} test tokens")
    elif memmapped:
        train_data, val_data, meta = load_memmap(args.data)
        vocab_size, tokenizer_path = meta["vocab_size"], meta["tokenizer"]
        args.bytes_per_token = meta["bytes_per_token"]
        data = train_data
        print(f"memory-mapped corpus: {len(train_data)/1e9:.2f}B train / {len(val_data)/1e6:.1f}M val "
              f"tokens, vocab {vocab_size}, {args.bytes_per_token:.2f} bytes/token "
              f"({', '.join(meta.get('sources', {}))})")
    elif args.data and args.data.endswith(".bin"):
        blob = safe_load(args.data)
        data = blob["ids"]
        vocab_size = blob["vocab_size"]
        tokenizer_path = blob["tokenizer"]
        args.bytes_per_token = blob["bytes_per_token"]
        print(f"token data: {len(data)/1e6:.1f}M tokens, vocab {vocab_size}, "
              f"{args.bytes_per_token:.2f} bytes/token ({tokenizer_path})")
    else:
        data = load_bytes(args.data)
        n_docs = int((data == BYTE_EOS).sum()) if data.dtype != torch.uint8 else 0
        if n_docs:
            print(f"byte data: {n_docs} documents, EOS ({BYTE_EOS}) after each")
    if memmapped or (split_encoded and val_data is not None):
        pass
    elif args.val_interleave:
        train_data, val_data = interleaved_split(data)
    else:
        n = int(0.9 * len(data))
        train_data, val_data = data[:n], data[n:]
    print(f"corpus {len(data)/1e6:.2f}M {'tokens' if tokenizer_path else 'bytes'}"
          f"  ->  train {len(train_data)/1e6:.2f}M / val {len(val_data)/1e6:.2f}M")
    validate_split_lengths(train_data, val_data, test_data, args.block_size)
    teacher = None
    if args.bigram_teacher:
        if args.ce_chunk:
            p.error("--bigram-teacher needs the logits; drop --ce-chunk")
        from anulm.bigram_teacher import build_bigram_teacher
        teacher = build_bigram_teacher(train_data, vocab_size, device=args.device)
        print(f"bigram teacher: weight {args.bigram_teacher}, fading to 0 by "
              f"{args.teacher_until:.0%} of the run")
    sampler = WindowSampler(len(train_data), args.block_size, args.batch_size, args.seed)
    print(f"sampler: {len(sampler.order)} windows/epoch, no replacement; "
          f"{args.steps * args.grad_accum / len(sampler.order) * args.batch_size:.2f} epochs planned")

    # --- model -------------------------------------------------------------
    builder = PRESETS[args.preset]
    overrides = {}
    for kv in args.cfg:
        key, _, val = kv.partition("=")
        field = AnuLMConfig.__dataclass_fields__.get(key)
        if field is None or not _:
            p.error(f"--cfg: unknown field {kv!r}")
        cast = {"int": int, "float": float, "bool": lambda s: s.lower() in ("1", "true", "yes"),
                "str": str}.get(str(field.type).replace("Optional[", "").rstrip("]"), str)
        overrides[key] = None if val.lower() == "none" else cast(val)
    if overrides:
        print(f"config overrides: {overrides}")
    kw = dict(block_size=args.block_size, yarn=args.yarn,
              yarn_original_context=args.block_size, moe_impl=args.moe_impl,
              vocab_size=vocab_size, tokenizer_path=tokenizer_path,
              seq_balance_alpha=args.seq_balance_alpha, router_z_alpha=args.router_z_alpha,
              sliding_window=args.sliding_window, max_window_layers=args.max_window_layers)
    kw.update(overrides)                      # --cfg wins over the named flags
    cfg = builder(**kw)
    if args.moe_impl == "grouped" and not args.device.startswith("cuda"):
        print("note: --moe-impl grouped computes in bf16 by the kernel's contract; "
              "on CPU without autocast that is slower than sparse, not faster")
    model = AnuLM(cfg).to(args.device)
    if args.grad_ckpt:
        model.enable_gradient_checkpointing()
    if args.ce_chunk:
        model.enable_chunked_loss(args.ce_chunk)
    total, active = model.num_params()
    n_routers = sum(1 for m in model.modules() if isinstance(m, Router))
    print(f"preset {args.preset}: attn={cfg.attn}  layers={cfg.n_layer}  "
          f"experts={cfg.num_experts} top-{cfg.num_experts_per_tok} "
          f"(+{cfg.num_shared_experts} shared)  moe layers={n_routers}")
    print(f"params: {total/1e6:.2f}M total, {active/1e6:.2f}M active/token "
          f"({100*active/total:.1f}%)  |  device={args.device} dtype={dtype}")

    raw_model = model
    if args.compile:
        if args.moe_impl == "sparse":
            print("warning: --compile with --moe-impl sparse gives ~8 graph breaks "
                  "per forward\n         (data-dependent `nonzero`), so it buys "
                  "little. Use --moe-impl dense\n         for a single captured graph.")
        print("compiling ...")
        compiled = torch.compile(model)
        # Inductor generates C++ and needs a host compiler (MSVC `cl` on Windows,
        # gcc/clang elsewhere). It only discovers that on the first real forward,
        # so probe here rather than letting it explode 200 steps in.
        try:
            # eval(): nn.Module starts in training mode, and a probe forward
            # in it would bank 8 tokens of router load_counts before step 0.
            model.eval()
            with torch.no_grad():
                compiled(torch.zeros(1, 8, dtype=torch.long, device=args.device))
            model = compiled
            print("  compiled backend ready")
        except Exception as e:
            print(f"  compile unavailable ({type(e).__name__}: {str(e).splitlines()[0][:80]})")
            print("  falling back to eager")

    opt = make_optimizer(raw_model, args)

    # --- resume --------------------------------------------------------------
    # A long run that dies at step 3000 should not start over. `--out` holds the
    # best-val checkpoint (what you sample from); `<out>.last` holds the most
    # recent step with optimizer state, which is what resuming actually needs --
    # AdamW's moments matter as much as the weights.
    # How the val loss is measured. Recorded in every checkpoint, because a
    # curve read on one window set cannot be compared with a curve read on
    # another -- and the random set silently changes when --batch-size does.
    eval_spec = ({"mode": "strided", "windows": args.eval_windows,
                  "block_size": args.block_size}
                 if args.eval_windows else
                 {"mode": "random-seed0", "iters": args.eval_iters,
                  "batch_size": args.batch_size, "block_size": args.block_size})

    start_step, best_val = 0, float("inf")
    last_path = Path(str(args.out) + ".last")
    if args.resume and last_path.exists():
        # Load to CPU, not the training device. Optimizer.load_state_dict moves
        # state tensors to each param's device by itself; loading the whole
        # 4.6 GB blob straight onto an 8 GB GPU -- and then keeping `ck`
        # referenced for the life of the run -- forced WDDM spillover and a 20x
        # slowdown. Measured the hard way.
        try:
            ck = safe_load(last_path, map_location="cpu")
        except UnsafeCheckpointError:
            # Readable but refused by the weights-only loader: a policy
            # decision for the user (the error names the escape), not damage
            # to paper over by silently dropping the optimizer state.
            raise
        except Exception as e:
            # A resume point written before atomic_save existed, or truncated
            # some other way, is unreadable. Do not start from scratch and do
            # not stop: fall back to the best-val checkpoint, which is a
            # separate smaller file and survives when the big one does not.
            # The cost is the optimizer moments and the sampler position --
            # expect a visible dent in the loss for a few hundred steps.
            print(f"WARNING: {last_path} is unreadable ({type(e).__name__}: "
                  f"{str(e)[:80]}).")
            if not Path(args.out).exists():
                raise
            ck = safe_load(args.out, map_location="cpu")
            ck = {"model": ck["model"], "step": ck["step"],
                  "best_val": ck.get("val_loss", float("inf"))}
            print(f"WARNING: falling back to {args.out} at step {ck['step'] + 1} "
                  f"WITHOUT optimizer state or sampler position.")
        raw_model.load_state_dict(ck["model"])
        if "opt" in ck:
            if len(ck["opt"]) != len(opt.opts):
                p.error(f"{last_path} holds state for {len(ck['opt'])} optimizer(s) but --optimizer "
                        f"{args.optimizer} builds {len(opt.opts)}; resume with the optimizer the run used")
            opt.load_state_dict(ck["opt"])
        start_step = ck["step"] + 1
        best_val = ck.get("best_val", float("inf"))
        if "sampler" in ck:
            sampler.load_state(ck["sampler"])
        prev = ck.get("eval_spec")
        if prev and prev != eval_spec:
            print(f"  NOTE: this run measures val loss differently from the one it "
                  f"resumes ({prev} -> {eval_spec}). The curve's earlier points are "
                  f"not comparable with the ones from here.")
        print(f"resuming from {last_path} at step {start_step} "
              f"(best val so far {best_val:.4f}, epoch {sampler.epochs_done:.2f})")
        del ck
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    elif args.resume:
        print(f"--resume given but {last_path} does not exist; starting fresh")
    if args.init_from and start_step == 0:
        # Continued pretraining: another run's weights, a fresh optimizer, sampler and schedule
        # (e.g. a re-warm and anneal on a new mix). A resume, when there is one, wins.
        ck = safe_load(args.init_from, map_location="cpu")
        raw_model.load_state_dict(ck["model"])
        print(f"weights from {args.init_from} (its step {ck.get('step')}); optimizer and schedule start fresh")
        del ck

    # --- loop ---------------------------------------------------------------
    real_data_preflight(model, train_data, args)
    t0 = time.time()
    tokens_seen = 0
    aux_on = args.seq_balance_alpha > 0 or args.router_z_alpha > 0
    model.train()

    end = min(args.steps, args.stop_at) if args.stop_at else args.steps
    for step in range(start_step, end):
        t_step = time.time()
        lr = lr_at(step, args, start_step)
        opt.set_lr_scale(lr / args.lr)

        opt.zero_grad(set_to_none=True)
        loss_acc = aux_acc = 0.0
        for _ in range(args.grad_accum):
            ix = (torch.randint(len(train_data) - args.block_size - 1, (args.batch_size,))
                  if args.sample_with_replacement else sampler.next())
            x, y = make_batch(train_data, ix, args.block_size, args.device)
            with args.autocast:
                logits, loss = model(x, y)
            lm_loss = loss
            tw = (teacher_weight(step, args.steps, args.bigram_teacher, args.teacher_until)
                  if teacher is not None else 0.0)
            if tw > 0:
                loss = loss + tw * teacher_kl(logits, x, teacher)
            (loss / args.grad_accum).backward()
            loss_acc += lm_loss.item() / args.grad_accum
            if raw_model.aux_loss is not None:
                aux_acc += raw_model.aux_loss.item() / args.grad_accum
            tokens_seen += x.numel()

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
        opt.step()
        # Out-of-band, after the gradient step, never part of the loss.
        imbalance = raw_model.update_expert_biases()
        if step == start_step and args.device.startswith("cuda"):
            warn_if_spilling(args.device)

        if step % args.log_every == 0 or step == args.steps - 1:
            dt = time.time() - t0
            # `loss` is the LM cross-entropy alone, so it stays comparable
            # across runs with and without the regularisers.
            print(f"step {step:5d} | loss {loss_acc - aux_acc:6.4f} | "
                  f"{f'aux {aux_acc:.4f} | ' if aux_on else ''}lr {lr:.2e} | "
                  f"imbalance {imbalance:5.2f}x (median {getattr(raw_model, 'imbalance_median', imbalance):4.2f}x) | {tokens_seen/max(dt,1e-9):8.0f} tok/s | "
                  f"{(time.time()-t_step)*1e3:5.0f} ms/step | epoch {sampler.epochs_done:.2f}")

        if (step + 1) % args.eval_every == 0 or step == end - 1:
            val, val_sem = evaluate(raw_model, val_data, args)
            flag = ""
            if val < best_val:
                best_val = val
                atomic_save({"model": raw_model.state_dict(), "cfg": cfg,
                             "step": step, "val_loss": val, "val_sem": val_sem,
                             "eval_spec": eval_spec}, args.out)
                flag = "  <- saved"
            # Always write the resume point, best or not: it exists to recover
            # from a kill, and the newest step is what we want to continue from.
            atomic_save({"model": raw_model.state_dict(), "opt": opt.state_dict(),
                         "cfg": cfg, "step": step, "val_loss": val, "val_sem": val_sem,
                         "eval_spec": eval_spec, "best_val": best_val,
                         "sampler": sampler.state()}, last_path)
            bpb = val / math.log(2) / args.bytes_per_token
            print(f"  eval @ {step:5d} | val loss {val:6.4f} +/- {val_sem:.4f} | "
                  f"bits/byte {bpb:5.3f}{flag}")

    if end < args.steps:
        print(f"\nphase done at step {end} of {args.steps} in {time.time()-t0:.0f}s | best val {best_val:.4f}"
              f" | resume point {last_path}\ncontinue with:  the same command plus --resume "
              f"(--stop-at {end} raised, or dropped for the rest of the run)")
        return
    if test_data is not None:
        if Path(args.out).exists():
            best = safe_load(args.out, map_location="cpu")
            raw_model.load_state_dict(best["model"])
            del best
        test, test_sem = evaluate(raw_model, test_data, args, iters=args.test_iters)
        print(f"  final test | loss {test:6.4f} +/- {test_sem:.4f} | "
              f"bits/byte {test / math.log(2) / args.bytes_per_token:5.3f}")
    print(f"\ndone in {time.time()-t0:.0f}s | best val {best_val:.4f} | ckpt {args.out}")
    print("sample with:  python -m anulm sample --ckpt", args.out)


if __name__ == "__main__":
    main()
