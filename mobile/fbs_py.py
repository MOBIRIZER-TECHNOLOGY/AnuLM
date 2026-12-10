"""`flatc --binary` in Python, for the subset of FlatBuffers schema that ExecuTorch uses.

Smart App Control on this PC blocks every flatc.exe (they are unsigned). ExecuTorch calls flatc
only to turn its JSON into a binary FlatBuffer, so this does that step with the `flatbuffers`
Python Builder: tables, enums, unions, strings, vectors (with force_align), scalars with
defaults, include, file_identifier. Structs and fixed arrays are not used by these schemas and
raise. Fields equal to their default are left out, as flatc does without --force-defaults.

    import fbs_py; fbs_py.install()      # before ExecuTorch serializes anything

The result is checked the only way that matters: the ExecuTorch runtime loads the .pte and its
outputs match eager PyTorch (speech/export_omni.py --check).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import flatbuffers
import numpy as np

SCALARS = {
    "bool": ("<?", 1, "Bool"), "byte": ("<i1", 1, "Int8"), "ubyte": ("<u1", 1, "Uint8"),
    "int8": ("<i1", 1, "Int8"), "uint8": ("<u1", 1, "Uint8"),
    "short": ("<i2", 2, "Int16"), "ushort": ("<u2", 2, "Uint16"),
    "int16": ("<i2", 2, "Int16"), "uint16": ("<u2", 2, "Uint16"),
    "int": ("<i4", 4, "Int32"), "uint": ("<u4", 4, "Uint32"),
    "int32": ("<i4", 4, "Int32"), "uint32": ("<u4", 4, "Uint32"),
    "long": ("<i8", 8, "Int64"), "ulong": ("<u8", 8, "Uint64"),
    "int64": ("<i8", 8, "Int64"), "uint64": ("<u8", 8, "Uint64"),
    "float": ("<f4", 4, "Float32"), "double": ("<f8", 8, "Float64"),
    "float32": ("<f4", 4, "Float32"), "float64": ("<f8", 8, "Float64"),
}


class Schema:
    def __init__(self, path: str):
        self.enums: dict[str, tuple[str, dict[str, int]]] = {}
        self.unions: dict[str, list[tuple[str, str]]] = {}        # [(member name, table type)]
        self.tables: dict[str, list[dict]] = {}
        self.root = self.ident = None
        self._load(Path(path), set())

    def _load(self, path: Path, seen: set):
        if path in seen:
            return
        seen.add(path)
        text = re.sub(r"//[^\n]*", "", path.read_text(encoding="utf-8"))
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        for inc in re.findall(r'include\s+"([^"]+)"\s*;', text):
            self._load(path.parent / inc, seen)
        if m := re.search(r'file_identifier\s+"([^"]+)"', text):
            self.ident = m.group(1).encode()
        if m := re.search(r"root_type\s+(\w+)", text):
            self.root = m.group(1)
        if re.search(r"\bstruct\s+\w+\s*{", text):
            raise NotImplementedError(f"{path.name}: structs are not supported")
        for kind, name, base, body in re.findall(r"\b(enum|union|table)\s+(\w+)\s*(?::\s*(\w+))?\s*{([^}]*)}", text):
            if kind == "enum":
                vals, nxt = {}, 0
                for item in [s.strip() for s in body.split(",") if s.strip()]:
                    k, _, v = item.partition("=")
                    nxt = int(v.strip(), 0) if v.strip() else nxt
                    vals[k.strip()] = nxt
                    nxt += 1
                self.enums[name] = (base, vals)
            elif kind == "union":
                mem = []
                for item in [s.strip() for s in body.split(",") if s.strip()]:
                    k, _, t = item.partition(":")
                    mem.append((k.strip(), (t or k).strip()))
                self.unions[name] = mem
            else:
                fields, slot = [], 0
                for decl in [s.strip() for s in body.split(";") if s.strip()]:
                    m = re.fullmatch(r"(\w+)\s*:\s*(\[\s*\w+\s*\]|\w+)\s*(?:=\s*([^\s(]+))?\s*(?:\((.*)\))?", decl, re.S)
                    if not m:
                        raise ValueError(f"cannot parse field {decl!r} in {name}")
                    fname, ftype, default, attrs = m.groups()
                    attrs = attrs or ""
                    if re.search(r"\bid\s*:", attrs):
                        raise NotImplementedError("explicit field ids")
                    al = re.search(r"force_align\s*:\s*(\d+)", attrs)
                    f = {"name": fname, "type": ftype.replace(" ", ""), "default": default, "slot": slot,
                         "align": int(al.group(1)) if al else 0, "deprecated": "deprecated" in attrs}
                    fields.append(f)
                    slot += 2 if ftype in self.unions or self._is_union_later(text, ftype) else 1
                self.tables[name] = fields

    @staticmethod
    def _is_union_later(text, t):
        return re.search(rf"\bunion\s+{t}\b", text) is not None


class Encoder:
    def __init__(self, schema: Schema):
        self.s = schema
        self.b = flatbuffers.Builder(1 << 20)

    def scalar_kind(self, t):
        if t in SCALARS:
            return t
        if t in self.s.enums:
            return self.s.enums[t][0]
        return None

    def enum_value(self, t, v):
        if isinstance(v, str) and t in self.s.enums:
            return self.s.enums[t][1][v]
        return v

    @staticmethod
    def num(kind, v):
        if kind in ("float", "double", "float32", "float64"):
            return float(v) if not isinstance(v, str) else float(v.replace("Infinity", "inf"))
        if kind == "bool":
            return bool(v)
        return int(v)

    def default_of(self, f, kind):
        d = f["default"]
        if d is None:
            return False if kind == "bool" else 0
        if f["type"] in self.s.enums and not re.fullmatch(r"-?\d+", d):
            return self.s.enums[f["type"]][1][d]
        return self.num(kind, {"true": 1, "false": 0}.get(d, d))

    def vector(self, elem, items, align):
        b = self.b
        kind = self.scalar_kind(elem)
        if kind:
            dt, size, _ = SCALARS[kind]
            vals = [self.num(kind, self.enum_value(elem, x)) for x in items]
            data = np.asarray(vals, dtype=dt).tobytes()
            b.StartVector(size, len(vals), max(size, align))
            b.head -= len(data)
            b.Bytes[b.head: b.head + len(data)] = data
            return b.EndVector()
        if elem == "string":
            offs = [b.CreateString(x) for x in items]
        elif elem in self.s.tables:
            offs = [self.table(elem, x) for x in items]
        else:
            raise NotImplementedError(f"vector of {elem}")
        b.StartVector(4, len(offs), max(4, align))
        for o in reversed(offs):
            b.PrependUOffsetTRelative(o)
        return b.EndVector()

    def table(self, name, obj: dict) -> int:
        fields = self.s.tables[name]
        known = {f["name"] for f in fields} | {f["name"] + "_type" for f in fields if f["type"] in self.s.unions}
        extra = set(obj) - known
        if extra:
            raise KeyError(f"{name}: unknown fields {sorted(extra)}")
        offs, scal = [], []
        for f in fields:
            t, v = f["type"], obj.get(f["name"])
            if t in self.s.unions:
                tv = obj.get(f["name"] + "_type")
                if tv in (None, 0, "NONE") or v is None:
                    continue
                mem = self.s.unions[t]
                idx = tv if isinstance(tv, int) else 1 + [m[0] for m in mem].index(tv)
                scal.append((f["slot"], "ubyte", idx, 0))
                offs.append((f["slot"] + 1, self.table(mem[idx - 1][1], v)))
            elif v is None:
                continue
            elif t.startswith("["):
                offs.append((f["slot"], self.vector(t[1:-1], v, f["align"])))
            elif t == "string":
                offs.append((f["slot"], self.b.CreateString(v)))
            elif t in self.s.tables:
                offs.append((f["slot"], self.table(t, v)))
            else:
                kind = self.scalar_kind(t)
                if kind is None:
                    raise NotImplementedError(f"{name}.{f['name']}: type {t}")
                scal.append((f["slot"], kind, self.num(kind, self.enum_value(t, v)), self.default_of(f, kind)))
        b = self.b
        b.StartObject(max([f["slot"] + (2 if f["type"] in self.s.unions else 1) for f in fields], default=0))
        for slot, kind, val, d in sorted(scal, key=lambda x: -SCALARS[x[1]][1]):
            getattr(b, "Prepend" + SCALARS[kind][2] + "Slot")(slot, val, d)
        for slot, o in offs:
            b.PrependUOffsetTRelativeSlot(slot, o, 0)
        return b.EndObject()

    def finish(self, obj) -> bytes:
        root = self.table(self.s.root, obj)
        self.b.Finish(root, file_identifier=self.s.ident)
        return bytes(self.b.Output())


def json_to_binary(schema_path: str, json_path: str) -> bytes:
    raw = Path(json_path).read_text(encoding="utf-8")
    return Encoder(Schema(schema_path)).finish(json.loads(raw))


def _run_flatc(args):
    args = list(args)
    if "--binary" not in args:
        raise RuntimeError(f"fbs_py only replaces `flatc --binary`, got {args}")
    out_dir = args[args.index("-o") + 1]
    rest = [a for a in args if a not in ("--binary", "-o", out_dir)]
    schema, js = rest[0], rest[1]
    Path(out_dir, Path(js).stem + ".bin").write_bytes(json_to_binary(schema, js))


def install():
    import executorch.exir._serialize._flatbuffer as fb
    fb._run_flatc = _run_flatc
