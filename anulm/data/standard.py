"""The one row format of the clean data folder, and the way back to the fields the trainers use.

Pretraining text:   {"text", "dataset", "source", "license", "language", "class", "subject", "split"}
Everything else:    {"messages": [{"role": "user", "content"}, {"role": "assistant", "content"}], "dataset", "source", "license",
                     "language", "class", "subject", "split", "media"?, "form", "extra"}

`media` names an audio or image file relative to the data folder. `form` says which original fields the messages came from, and
`extra` keeps every other field, so `from_standard(to_standard(row, ...)) == row`. A row that is not in this format passes
through from_standard unchanged, so loaders can call it on any jsonl.
"""
from __future__ import annotations

from pathlib import Path

FORMS = {"audio": ("prompt", "text"), "image": ("question", "text"), "qa": ("question", "answer"), "test": ("q", "answer"), "cloze": ("prefix", "answer")}
LANG = {"hl": "hi-Latn", "hi-latn": "hi-Latn", "hinglish": "hi-Latn", "rc-en": "en", "rc-hi": "hi"}
META = ("dataset", "source", "license", "language", "class", "subject", "split")


def form_of(row: dict) -> str:
    return "audio" if "audio" in row else "image" if "image" in row else "qa" if "question" in row else "test" if "q" in row else "cloze"


def to_standard(row: dict, *, dataset: str, source: str, license: str, split: str, language: str | None = None) -> dict:
    form = form_of(row)
    user, reply = FORMS[form]
    if not isinstance(row.get(user, ""), str) or not isinstance(row.get(reply, ""), str):
        raise ValueError(f"{dataset}: {user!r} and {reply!r} must be text")
    lang = row.get("language") or row.get("lang") or language
    out = {"messages": [{"role": "user", "content": row.get(user, "")}] + ([{"role": "assistant", "content": row[reply]}] if reply in row else []),
           "dataset": dataset, "source": source, "license": license, "language": LANG.get(lang, lang), "class": row.get("class"),
           "subject": row.get("subject"), "split": split}
    if form in ("audio", "image"):
        out["media"] = row[form]
    return {**out, "form": form, "extra": {k: v for k, v in row.items() if k not in (user, reply, form if form in ("audio", "image") else None)} | ({} if user in row else {"_no_user": True})}


def from_standard(row: dict) -> dict:
    if "messages" not in row or "form" not in row:
        return row
    user, reply = FORMS[row["form"]]
    extra = dict(row["extra"])
    out = {} if extra.pop("_no_user", False) else {user: row["messages"][0]["content"]}
    if len(row["messages"]) > 1:
        out[reply] = row["messages"][1]["content"]
    if "media" in row:
        out[row["form"]] = row["media"]
    return {**out, **extra}


def find_media(path: str, manifest: Path) -> str:
    """An absolute path as it is; a relative one beside the list, in a folder above it (the data folder), or in the current folder."""
    p = Path(path)
    if p.is_absolute():
        return str(p)
    for base in Path(manifest).resolve().parents:
        if (base / p).is_file():
            return str(base / p)
    return str(p)
