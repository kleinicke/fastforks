"""Read-only 16-bit weights survey: cards + cached checkpoint headers -> weights.tsv (per weight file), models.tsv.

    python3 -I results/weights_16bit_survey/survey.py            (run from the repo root; no torch, no weights loaded)

Checkpoint dtypes come from safetensors headers or from a *stub* unpickler over the zip's data.pkl of torch
checkpoints (storage dtypes and tensor shapes only, never the tensor data). Files not in ~/.cache/fastforks are
reported "not cached". Policy and verdict rules: see SURVEY.md.
"""

from __future__ import annotations

import collections
import glob
import json
import pickle
import re
import struct
import tomllib
import zipfile
from pathlib import Path

ROOT = Path.cwd()
CACHE = Path.home() / ".cache/fastforks/blobs/sha256"
OUT = ROOT / "results/weights_16bit_survey"
ITEM = {"F32": 4, "F16": 2, "BF16": 2, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
SKIP_FORMATS = {"json", "txt", "yml", "usda", "pkl", "npy", "npz", "pdiparams", "pb", "mge", "task", "pt2", "tar"}
STORAGE = {
    "FloatStorage": "F32", "HalfStorage": "F16", "BFloat16Storage": "BF16", "DoubleStorage": "F64",
    "LongStorage": "I64", "IntStorage": "I32", "ShortStorage": "I16", "CharStorage": "I8", "ByteStorage": "U8",
    "BoolStorage": "BOOL",
}  # fmt: skip


# ---------------------------------------------------------------- checkpoint header readers (no tensor data)
class _S:
    """Stub for every global the pickle references: swallows calls, keeps dict items and tensor shapes."""

    def __init__(self, *a: object, **k: object) -> None:
        self._a = a
        self._d: dict = {}
        if a and isinstance(a[0], (list, tuple)):  # OrderedDict(items)
            for it in a[0]:
                if isinstance(it, (list, tuple)) and len(it) == 2 and isinstance(it[0], str):
                    self._d[it[0]] = it[1]

    def __getattr__(self, n: str) -> object:
        if n == "_d":  # instance built via __new__ without __init__
            self.__dict__["_d"] = {}
            return self.__dict__["_d"]
        raise AttributeError(n)

    def __call__(self, *a: object, **k: object) -> "_S":
        return _S(*a, **k)

    def __setitem__(self, key: object, v: object) -> None:
        self._d[key] = v

    def __getitem__(self, key: object) -> object:
        return self._d.get(key)

    def __setstate__(self, s: object) -> None:
        if isinstance(s, dict):
            self._d.update({k: v for k, v in s.items() if isinstance(k, str)})

    def update(self, *a: object, **k: object) -> None:
        return None

    def append(self, v: object) -> None:
        return None

    def extend(self, v: object) -> None:
        return None


class _Tensor(_S):
    pass


def _rebuild(storage: object, offset: object, size: object, *a: object) -> _Tensor:
    t = _Tensor()
    t.storage, t.size = storage, tuple(size) if isinstance(size, (tuple, list)) else ()
    return t


class _Unp(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> object:
        if name == "_rebuild_from_type_v2":
            return lambda func, typ, args, state: func(*args)
        if name.startswith("_rebuild_tensor") or name == "_rebuild_parameter":
            return _rebuild if name.startswith("_rebuild_tensor") else (lambda t, *a: t)
        return type(name, (_S,), {})

    def persistent_load(self, pid: tuple) -> str:
        return STORAGE.get(getattr(pid[1], "__name__", ""), "?")


LAST_ERR: dict[str, str] = {}
LOC: dict[str, str] = json.loads(Path(__file__).with_name("located.json").read_text())


def _flatten(o: object, prefix: str = "", depth: int = 0) -> list[tuple[str, str, tuple]]:
    out = []
    if isinstance(o, _Tensor):
        s = getattr(o, "storage", "?")
        out.append((prefix, s, o.size))
    elif isinstance(o, (_S, dict)) and depth < 6:
        for k, v in (o._d if isinstance(o, _S) else o).items():
            out += _flatten(v, f"{prefix}.{k}" if prefix else str(k), depth + 1)
    return out


def tensors(path: Path, ext: str) -> tuple[str, list[tuple[str, str, tuple]]]:
    """(kind, [(key, dtype, shape)]) of a safetensors / torch zip checkpoint; kind 'torchscript' / 'unparsed' else."""
    with path.open("rb") as f:
        head = f.read(8)
    if ext == "safetensors" or not head.startswith(b"PK"):
        if ext != "safetensors" and head[:1] == b"\x80":  # legacy (pre-1.6) torch pickle stream
            try:
                with path.open("rb") as f:
                    for _ in range(3):  # magic, protocol, sys_info: plain data
                        pickle.load(f)  # noqa: S301 - header values only, local trusted cache
                    t = _flatten(_Unp(f).load())
                return ("torch", t) if t else ("unparsed", [])
            except Exception as e:  # noqa: BLE001
                LAST_ERR[str(path)] = repr(e)[:120]
                return "unparsed", []
        if ext == "safetensors":
            with path.open("rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            return "safetensors", [(k, v["dtype"], tuple(v["shape"])) for k, v in h.items() if k != "__metadata__"]
        return "unparsed", []
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            if any(n.endswith("constants.pkl") for n in names):
                return "torchscript", []
            pk = [n for n in names if n.endswith("data.pkl")]
            if not pk:
                return "unparsed", []
            with z.open(pk[0]) as f:
                obj = _Unp(f).load()
        t = _flatten(obj)
        return ("torch", t) if t else ("unparsed", [])
    except Exception as e:  # noqa: BLE001 - survey tool: any parse failure = unparsed
        LAST_ERR[str(path)] = repr(e)[:120]
        return "unparsed", []


def classify(key: str, dtype: str, shape: tuple) -> str:
    """Tensor class for the keep-fp32 decision."""
    k = key.lower()
    if dtype not in ("F32", "F64"):
        return "nonfloat32"
    if re.search(r"running_(mean|var)|num_batches", k):
        return "bn_stats"
    if re.search(r"pos_embed|position|rel_pos|relative_position|rope|freqs|pos_emb|cls_token|reg_token|query_embed|"
                 r"embed_tokens|token_embedding|positional|pe\.|rpb|logit_scale|temperature|ln_post|time_embed", k):
        return "pos_embed_etc"
    if len(shape) <= 1:
        return "vec_1d"  # biases, norm affine, layer scales
    return "matrix"


# ---------------------------------------------------------------- licence rules
PERM = ("Apache-2.0", "MIT", "BSD-3-Clause", "BSD-2-Clause", "ISC", "WTFPL", "CC-BY-4.0")
RANK = {"YES": 0, "YES-sa": 1, "YES-openrail": 2, "YES-custom": 2, "YES-nc": 3, "UNCLEAR": 4, "NO": 5}


def token_verdict(tok: str, family: str, model: str) -> tuple[str, str]:
    if tok in PERM:
        return "YES", f"{tok}: redistribution of modified copies allowed with notice"
    if tok in ("CC-BY-SA-3.0", "CC-BY-SA-4.0"):
        return "YES-sa", f"{tok}: adaptations allowed, must be shared under the same licence"
    if tok == "CC-BY-NC-4.0":
        return "YES-nc", "CC-BY-NC-4.0: adapted material may be shared non-commercially with attribution"
    if tok == "CC-BY-NC-SA-4.0":
        return "YES-nc", "CC-BY-NC-SA-4.0: non-commercial + share-alike"
    if tok.startswith("LicenseRef-CreativeML-OpenRAIL"):
        return "YES-openrail", "OpenRAIL++: redistribution of derivatives allowed only with the use restrictions carried along"
    if tok == "LicenseRef-NVIDIA-Open-Model-License":
        return "YES-custom", "NVIDIA Open Model License: derivatives may be distributed with licence copy + attribution (custom, owner confirm)"
    if tok == "LicenseRef-NVIDIA-Source-Code-License-NC":
        return "YES-nc", "NVIDIA Source Code License (NSCL, non-commercial): Work + derivative works may be distributed under the same licence with a copy"
    if tok == "LicenseRef-Sapiens2-License" or tok == "other" and model.startswith("sapiens2"):
        return "YES-custom", "Sapiens2 License (Meta): derivatives may be distributed under the same agreement + copy; AUP applies"
    if tok == "LicenseRef-VGGT":
        return "YES-custom", "VGGT License (Meta): derivatives under the same agreement + copy + AUP"
    if tok == "LicenseRef-FAIR-Noncommercial-Research":
        return "NO", "FAIR NC Research licence, gated on HF (VGGT-Omega): our rule = gated weights are never mirrored"
    if tok == "LicenseRef-SAM-License":
        return "NO", "SAM License weights are gated on HF (cards: 'fastforks never mirrors them')"
    if tok == "LicenseRef-DINOv3-License":
        if family == "features":
            return "NO", "DINOv3 weights are gated on HF; licence text allows derivatives only under the agreement (owner could override)"
        return "UNCLEAR", "contains DINOv3-licensed (gated) component weights; DINOv3 License would have to be carried (owner decision)"
    if tok == "LicenseRef-noncommercial":
        if model in ("codeformer", "gimm_vfi", "matanyone"):
            return "YES-nc", "S-Lab License 1.0: redistribution in binary form, with modification, for non-commercial purposes, notice retained"
        if model in ("monster", "monster_plusplus", "rt_monster_plusplus"):
            return "NO", "MonSter(++) licence: redistribution only within academic/research contexts, commercial redistribution prohibited"
        return "UNCLEAR", "'non-commercial research use' stated without licence text (no redistribution clause readable); owner decision"
    if tok == "LicenseRef-Apple-Sample-Code":
        return "UNCLEAR", "Apple sample-code licence covers 'Apple Software'; whether the weights fall under it is not stated"
    if tok == "LicenseRef-research-only":
        if model == "depth_pro":
            return "YES-nc", "Apple AMLR: distribution + Model Derivatives allowed exclusively for Research Purposes under the same terms"
        return "UNCLEAR", "research-only code licence; weights licence not separately stated"
    if tok == "LicenseRef-none":
        return "UNCLEAR", "no weights licence stated (card: LicenseRef-none)"
    if tok == "LicenseRef-Apple-AMLR":
        return "YES-nc", "Apple AMLR: distribution + Model Derivatives allowed exclusively for Research Purposes under the same terms"
    return "UNCLEAR", f"unrecognised licence {tok}"


def licence_verdict(w: str, code: str, family: str, model: str) -> tuple[str, str, bool]:
    assumed = w == "assumed from code"
    eff = code if assumed else w
    if model == "lvface":
        return "UNCLEAR", "HF metadata says MIT but README says the models are non-commercial research only (Glint360K)", False
    res = [token_verdict(t.strip(), family, model) for t in eff.split(" AND ")]
    worst = max(res, key=lambda r: RANK[r[0]])
    reasons = "; ".join(dict.fromkeys(r[1] for r in res if r[0] != "YES")) or res[0][1]
    return worst[0], (("inherited from code: " if assumed else "") + reasons), assumed


# ---------------------------------------------------------------- main
def main() -> None:
    rows, models = [], []
    for f in sorted(glob.glob("src/fastforks/*/models/*/card.toml")):
        p = f.split("/")
        fam, mid = p[2], p[4]
        d = tomllib.load(open(f, "rb"))  # noqa: SIM115
        L = d["licence"]
        portable = d["modes"]["portable"].get("cuda_dtype", "float32")
        risk = [x for x in d.get("limitations", []) if re.search(r"fp16|float16|overflow|fp32|float32|bf16", x, re.I)]
        mrows = []
        for v in d["variants"]:
            vl = {**L, **v.get("licence", {})}
            verdict, reason, assumed = licence_verdict(vl["weights"], vl["code"], fam, mid)
            for w in v["weights"]:
                ext = w["name"].rsplit(".", 1)[-1]
                blob = CACHE / w["sha256"][:2] / w["sha256"]
                kind, tl = ("notcached", [])
                if ext in SKIP_FORMATS:
                    kind = "format-" + ext
                elif blob.exists() or f"{mid}|{w['name']}" in LOC:
                    if not blob.exists():
                        blob = Path(LOC[f"{mid}|{w['name']}"])  # found elsewhere on disk (located.json, matched by name+size)
                    kind, tl = tensors(blob, ext)
                    if blob.suffix == "" and w["name"].endswith(".safetensors") and kind == "unparsed":
                        pass
                bydt, bycls_f32, after = collections.Counter(), collections.Counter(), 0
                tgt = {"float16": 2, "bfloat16": 2, "float32": 4}[portable]
                for k, dt, sh in tl:
                    n = 1
                    for s in sh:
                        n *= s
                    nb = n * ITEM.get(dt, 4)
                    bydt[dt] += nb
                    c = classify(k, dt, sh)
                    if dt in ("F32", "F64"):
                        bycls_f32[c] += nb
                        after += nb if c in ("bn_stats", "pos_embed_etc", "vec_1d") else min(nb, n * tgt)
                    else:
                        after += nb
                total = sum(bydt.values())
                url = w["url"]
                hf = re.match(r"https://huggingface.co/([^/]+/[^/]+)/", url)
                host = f"hf:{hf.group(1)}" if hf else re.sub(r"https?://([^/]+)/?.*", r"\1", url)
                rows.append(dict(
                    family=fam, model=mid, variant=v["id"], file=w["name"], size=w["size"], url=url, host=host,
                    kind=kind, dtype_bytes=dict(bydt), f32_by_class=dict(bycls_f32), est_after=after if total else None,
                    runtime=portable, code=vl["code"], wlic=vl["weights"], verdict=verdict, reason=reason,
                    assumed=assumed, evidence=vl.get("evidence", L.get("evidence", "")), planned=bool(v.get("planned")),
                    member=bool(w.get("member")),
                ))
                mrows.append(rows[-1])
        models.append(dict(family=fam, model=mid, risk=risk, runtime=portable, n=len(mrows)))
    (OUT / "rows.json").write_text(json.dumps(rows, indent=0))
    (OUT / "models.json").write_text(json.dumps(models, indent=0))
    print(len(rows), "weight files,", len(models), "models,", sum(r["kind"] == "notcached" for r in rows), "not cached")


if __name__ == "__main__":
    main()
