"""Kernels vs portable outputs on this device: one synthetic input with any weights, or many real ones (`--images`).

    python tools/mode_parity_device.py REF 224x224 [--dtype float16] [--out rows.jsonl]
    python tools/mode_parity_device.py REF... --images 32 64 128 --references DIR --out rows.jsonl [--max-seconds 280]
    python tools/mode_parity_device.py --table rows.jsonl [--against older.jsonl]      # no GPU
    python tools/mode_parity_device.py --accept rows.jsonl      # GPU; needs the goldens

**`--images N...`: is a model worse?** For models over a limit of their golden (one picture cannot tell a worse model
from an unlucky one), not for every merge. A run changes no golden, limit or validation record. `--accept` writes the
models that are `not worse` to `tools/golden/not_worse.json`: their golden then passes with exactly the kernel builds of
the rows, up to 1.1 x the golden errors measured now. No other verdict is accepted.

On N real inputs (tools/_real_inputs.py) every output of kernels and of portable float16 is compared with portable
float32. The *distance* is the mean |difference|; for masks, labels and texts the share that differs. The *ratio* is
the geometric mean over the inputs of the kernels distance over the portable one, with 99 % bounds (Student's t over
the log ratios). For the ratio each value is capped at the model's own error E (its float32 distance to the ground
truth), so that the sky of a depth map does not decide; the distance itself is not capped. Verdict per output:

- `worse`: the ratio is proved above 1.25 and the mean distance above 3 % of E; `farther` if E is unknown.
- `not worse`: the ratio is proved below 1.5, or the mean distance below 3 % of E (or 0.1 % of the pixels, labels or
  words). A mean absolute error changes by the distance at most, also if all of it is bias. A ranking metric (AP) has
  no such bound.
- `open`: neither; the next N of the list is taken, which contains the inputs of the last one. Three looks at 99 % are
  wrong in up to 3 % of the cases.

A model is `not worse` if every output is. `bias` is the mean signed difference, of kernels and of portable float16.
The reference arm is portable float16, with `--against` the kernels rows of an older run. A model that runs in float32
has no such arm and no ratio; only its distance can decide. `REF+samurai` loads the model
with that boolean option on.

The float32 and float16 references are stored in DIR and used again (at most 32768 values per output and input, the
same places in every arm); `--fresh` records them anew, which is needed after a change of the portable code. Rows hold
the distances of every input; `peak` is the largest |activation| of the float32 model over 65504, float16's largest
number. A model with a decided row in the rows file is skipped; exit status 3: out of time, call again.

**`REF HxW`: is a kernel broken here?** A check that needs no golden. Three loads on the same `bench_inputs`: portable
float32 (the reference), portable at the survey's dtype (the control) and kernels at that dtype (as the survey loads
it). The kernels error against the reference is judged against the control's: random stand-in weights (`randrun.sh` on
a board without the checkpoint) amplify ordinary float16 rounding far beyond what trained weights do, so a fixed bound
cannot tell a broken kernel from precision noise, while a kernel that misbehaves on this GPU only is far worse than the
plain float16 path. It does not judge accuracy; the goldens on other hardware do. Float leaves report the
99th-percentile difference relative to the reference's largest magnitude and the cosine similarity, integer and bool
leaves the fraction of equal elements. Leaves whose shapes differ (detections after a score threshold, for instance)
decide nothing.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import gc
import json
import math
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

import fastforks
from fastforks._core import registry
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._core.tasks import spec

sys.path.insert(0, str(Path(__file__).parent))
from _real_inputs import Item, items, own_error, pair
from speed_check import SWAPPED, VIEWS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

# Kernels may be this many times further from the float32 reference than portable at the same dtype, or within the
# floors, before a leaf counts as a mismatch. The cosine floor allows decoded outputs (keypoints, labels) whose
# near-tied maxima flip on random weights; a broken kernel lands far below it.
FACTOR, REL_P99_FLOOR, COS_FLOOR = 3.0, 0.02, 0.99
INT_EQUAL_OK = 0.99  # labels / indices: near-ties may flip a few

FARTHER, NOT_WORSE = 1.25, 1.5  # `--images`: a ratio proved above / below
SMALL, SMALL_SHARE = 0.03, 1e-3  # distances that do not matter: of the model's own error; of the pixels, labels, words
MIN_IMAGES, ARM_SECONDS = 8, 60.0  # fewer inputs prove nothing; a slow model stops there after this time
KEEP = 32768  # values stored per output and input
ORDER = ("worse", "farther", "open", "not worse")
WINDOWS = sys.platform == "win32"  # its DLLs are other builds: `--accept` keeps a proof per system


def _leaves(out: Any, prefix: str = "") -> dict[str, np.ndarray]:  # noqa: ANN401 - any task's result
    """The tensors / arrays of a result, by path."""
    if isinstance(out, torch.Tensor):
        t = out.detach().cpu()
        return {prefix: (t.float() if t.dtype == torch.bfloat16 else t).numpy()}
    if isinstance(out, np.ndarray):
        return {prefix: out}
    if isinstance(out, (int, float, bool)) and not isinstance(out, str):
        return {prefix: np.asarray(out)}
    if isinstance(out, dict):
        items = out.items()
    elif isinstance(out, (list, tuple)):
        items = enumerate(out)
    elif dataclasses.is_dataclass(out):
        items = ((f.name, getattr(out, f.name)) for f in dataclasses.fields(out))
    elif hasattr(out, "__dict__"):
        items = vars(out).items()
    else:
        return {}
    leaves: dict[str, np.ndarray] = {}
    for k, v in items:
        leaves |= _leaves(v, f"{prefix}.{k}")
    return leaves


def _outputs(ref: str, mode: str, h: int, w: int, dtype: str) -> dict[str, np.ndarray]:
    model = fastforks.load(ref, mode=mode, device="cuda", dtype=dtype)
    torch.manual_seed(0)
    args, kw = bench_inputs(model, BenchSize(h, w, VIEWS.get(ref, 8)))
    model(*args, **kw)  # first call: compiles / tunes / captures as a user's does
    torch.manual_seed(0)
    leaves = _leaves(model(*args, **kw))
    torch.cuda.synchronize()
    del model, args, kw
    gc.collect()
    torch.cuda.empty_cache()
    return {k: np.array(v, copy=True) for k, v in leaves.items()}


def _error(ref: np.ndarray, got: np.ndarray) -> dict[str, Any]:
    """`got` against the float32 `ref`: shapes, non-finite counts, relative p99 difference, cosine / equal fraction."""
    if ref.shape != got.shape:
        return {"kind": "shape", "shape": list(got.shape)}
    if ref.dtype.kind in "iub" and got.dtype.kind in "iub":
        return {"kind": "int", "equal": round(float(np.mean(ref == got)) if ref.size else 1.0, 6)}
    x, y = ref.astype(np.float64).ravel(), got.astype(np.float64).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    row: dict[str, Any] = {"kind": "float", "nonfinite": int((~np.isfinite(y)).sum())}
    if not ok.any():
        return row
    x, y = x[ok], y[ok]
    scale = float(np.max(np.abs(x))) or 1.0
    nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    cos = float(x @ y / (nx * ny)) if nx and ny else float(nx == ny)
    return row | {"rel_p99": round(float(np.percentile(np.abs(x - y), 99)) / scale, 6), "cos": round(cos, 6)}


def _leaf_verdict(ctl: dict[str, Any], ker: dict[str, Any]) -> str | None:
    """`mismatch`, `ok`, or None when the leaf decides nothing (shapes differ, nothing finite to compare)."""
    if "shape" in (ctl["kind"], ker["kind"]):
        return None
    if ker["kind"] == "int":
        return "ok" if ker["equal"] >= min(INT_EQUAL_OK, ctl.get("equal", 1.0)) else "mismatch"
    if ker["nonfinite"] > ctl["nonfinite"]:
        return "mismatch"
    if "cos" not in ker:
        return None
    if "cos" not in ctl:  # the control overflowed where kernels did not: no yardstick, kernels within the floors
        return "ok" if ker["rel_p99"] <= REL_P99_FLOOR and ker["cos"] >= COS_FLOOR else None
    p99_ok = ker["rel_p99"] <= max(REL_P99_FLOOR, FACTOR * ctl["rel_p99"])
    cos_ok = 1 - ker["cos"] <= max(1 - COS_FLOOR, FACTOR * (1 - ctl["cos"]))
    return "ok" if p99_ok and cos_ok else "mismatch"


def verdict(leaves: dict[str, dict[str, Any]]) -> str:
    """`mismatch` if any leaf is one, `ok` if every array leaf decided `ok`, else `inconclusive` (scalars: flags)."""
    seen = [_leaf_verdict(v["control"], v["kernels"]) for v in leaves.values() if v["size"] > 1]
    if "mismatch" in seen:
        return "mismatch"
    return "ok" if seen and all(v == "ok" for v in seen) else "inconclusive"


# ---------------------------------------------------------------- `--images`: the statistics


def t99(df: int) -> float:
    """The one-sided 99 % quantile of Student's t (Cornish-Fisher; within 0.1 % from 7 degrees of freedom on)."""
    z = statistics.NormalDist().inv_cdf(0.99)
    terms = (z**3 + z) / 4, (5 * z**5 + 16 * z**3 + 3 * z) / 96, (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384
    return z + sum(x / df ** (i + 1) for i, x in enumerate(terms))


def bounds(x: list[float]) -> tuple[float, float, float]:
    """The mean and its lower and upper 99 % bounds (each one-sided); too few values prove nothing."""
    mean = statistics.fmean(x)
    half = t99(len(x) - 1) * statistics.stdev(x) / math.sqrt(len(x)) if len(x) >= MIN_IMAGES else math.inf
    return mean, mean - half, mean + half


def ratio(new: list[float | None], old: list[float | None]) -> tuple[float, float, float, int] | None:
    """Geometric mean of new / old over the inputs, its lower and upper 99 % bounds, and the number of inputs.

    Inputs on which neither differs from float32 say nothing and are left out. 1 % of the mean distance is added to
    both sides, so one distance of exactly 0 does not decide.
    """
    both = [(x, y) for x, y in zip(new, old, strict=False) if x is not None and y is not None and x + y > 0]
    if len(both) < MIN_IMAGES:
        return None
    floor = 0.01 * (statistics.fmean(y for _, y in both) or statistics.fmean(x for x, _ in both))
    logs = [math.log((x + floor) / (y + floor)) for x, y in both]
    mean, low, high = map(math.exp, bounds(logs))
    return mean, low, high, len(logs)


def judge(
    new: list[float | None],
    old: list[float | None],
    own: float | None,
    raw: list[float | None] | None = None,
    *,
    share: bool = False,
) -> dict[str, Any]:
    """The verdict on one output.

    `new`, `old`: the distances to float32 of the new and the reference arm, capped at the model's `own` error; `raw`:
    those of the new arm without the cap; `share`: a distance is the share that differs.
    """
    far = [x for x in raw or new if x is not None]
    mean, low, high = bounds(far) if far else (None, -math.inf, math.inf)
    small = max(SMALL * (own or 0), SMALL_SHARE if share else 0)
    row: dict[str, Any] = {"mean": mean, "n": len(far)}
    row["share"], row["share_high"] = (mean / own, high / own) if far and own else (None, None)  # of the own error
    if r := ratio(new, old):
        row |= {"ratio": r[0], "low": r[1], "high": r[2]}
    if high <= small:
        return row | {"verdict": "not worse", "by": "distance"}
    if r and r[1] > FARTHER:  # farther than portable float16; does it matter?
        return row | (
            {"verdict": "farther" if own is None else "worse", "by": "ratio"} if low > small else {"verdict": "open"}
        )
    return row | ({"verdict": "not worse", "by": "ratio"} if r and r[2] < NOT_WORSE else {"verdict": "open"})


def judge_row(row: dict[str, Any], base: dict[str, Any] | None = None) -> tuple[str, dict[str, dict[str, Any]]]:
    """The verdict on a model (its worst output) and on every output; against portable float16, or the row `base`."""
    out = {}
    control = row.get("references", {}).get("dtype") != "float32"
    for name, f in row["fields"].items():
        old = (f["portable"] if control else []) if base is None else base["fields"].get(name, {}).get("kernels", [])
        out[name] = judge(f["kernels"], old, f["own"], f.get("raw"), share=f.get("share", False))
        for k in ("bias", "bias16"):
            out[name][k] = statistics.fmean(x) if (x := [v for v in f.get(k, ()) if v is not None]) else None
        if f.get("nonfinite"):  # NaN or inf where float32 has a number, and portable float16 too
            out[name] |= {"verdict": "worse", "by": "not finite"}
    return min((v["verdict"] for v in out.values()), key=ORDER.index, default="open"), out


def table(rows: Iterable[dict[str, Any]], base: dict[str, dict[str, Any]] | None = None) -> str:
    """One markdown line per model and output, the worst first."""

    def num(x: float | None, form: str) -> str:
        return "" if x is None else format(x, form)

    lines = []
    for row in rows:
        if "error" in row:
            lines.append((0, f"| {row['ref']} |" + " |" * 8 + f" error: {row['error'][:120]} |"))
            continue
        if base is not None and row["ref"] not in base:
            continue
        for name, v in judge_row(row, None if base is None else base[row["ref"]])[1].items():
            own = row["fields"][name]["own"]
            bias = [
                num(x / own if own and x is not None else x, "+.2%" if own else "+.1g")
                for x in (v["bias"], v["bias16"])
            ]
            cells = [row["ref"], name, str(v["n"]), num(v["mean"], ".3g"), num(own, ".3g")]
            cells.append(f"{v['share']:.1%} (< {v['share_high']:.1%})" if v["share"] is not None else "")
            cells += [
                " / ".join(bias),
                num(v.get("ratio"), ".2f"),
                f"{num(v.get('low'), '.2f')}-{num(v.get('high'), '.2f')}",
            ]
            cells.append(v["verdict"] + (f" ({v['by']})" if "by" in v else ""))
            lines.append((ORDER.index(v["verdict"]) + 1, "| " + " | ".join(cells) + " |"))
    head = "| model | output | inputs | distance | own error E | distance / E | bias / E, kernels / fp16 "
    head += "| ratio | 99 % bounds | verdict |"
    return "\n".join([head, "|" + "---|" * 10, *(line for _, line in sorted(lines, key=lambda x: x[0]))])


# ---------------------------------------------------------------- `--images`: the runs


def _pick(t: torch.Tensor) -> np.ndarray:
    """At most `KEEP` values of a tensor, at places that depend on its size alone."""
    t = _places(t.detach().flatten()[None], KEEP)[0]
    return (t.float() if t.is_floating_point() else t).cpu().numpy()


def _places(t: torch.Tensor, keep: int) -> torch.Tensor:
    """`keep` columns of `[N, M]`, the same ones for every tensor of this width; all if there are fewer."""
    if t.shape[1] <= keep:
        return t
    return t[:, torch.randint(t.shape[1], (keep,), generator=torch.Generator().manual_seed(0)).to(t.device)]


def _instances(r: Any) -> dict[str, np.ndarray]:  # noqa: ANN401 - Instances or OCRResult
    """Everything with one entry per instance, masks and meshes at 1024 places each."""
    n = len(r.boxes)
    out = {"boxes": np.zeros((0, 4), np.float32)}
    if n:  # OCR: the box around the quad
        corners = r.boxes.float().reshape(n, -1, 2)
        out["boxes"] = torch.cat([corners.amin(1), corners.amax(1)], 1).cpu().numpy()
    if hasattr(r, "texts"):
        return out | {"scores": r.scores.float().cpu().numpy(), "texts": np.array(r.texts, dtype=str)}
    for k in type(r)._per_instance:  # noqa: SLF001 - the library's own list of these fields
        v = getattr(r, k)
        if k != "boxes" and v is not None:
            v = _places(v.reshape(n, -1) if n else v.new_zeros((0, 1)), KEEP // 32)
            out[k] = (v.float() if v.is_floating_point() else v).cpu().numpy()
    return out


def maps(model: Any, r: Any) -> dict[str, np.ndarray]:  # noqa: ANN401, C901, PLR0911 - one return per kind of result
    """The outputs of a result that are compared, reduced to what is stored."""
    task = model.card.task
    if isinstance(r, dict):  # tensors by name, or results by the prefix of their outputs (SAM: one per prompt)
        out: dict[str, np.ndarray] = {}
        for k, v in r.items():
            out |= {k: _pick(v)} if torch.is_tensor(v) else {k + name: x for name, x in maps(model, v).items()}
        return out
    if hasattr(r, "boxes") and hasattr(r, "scores"):
        return _instances(r)
    if hasattr(r, "pairs"):  # sparse matches: both points, and the score
        points = [r.keypoints1[r.pairs[:, 0]], r.keypoints2[r.pairs[:, 1]]]
        return {"matches": torch.cat(points, 1).float().cpu().numpy(), "scores": r.scores.float().cpu().numpy()}
    if task == "classification":
        return {"probs": _pick(r.logits.sigmoid() if r.multi_label else r.logits.float().softmax(-1))}
    if task == "segmentation":
        return {"labels": _pick(r.labels)}
    if task == "vision_language":
        return {"token_ids": r.token_ids.flatten().cpu().numpy()}
    if task == "matching":
        return {"warp.x": _pick(r.warp[0]), "warp.y": _pick(r.warp[1]), "certainty": _pick(r.certainty)}
    names = (*spec(task).standard, "object_score_logits")  # the latter: of a video
    out = {k: getattr(r, k, None) for k in names} | {f"extras.{k}": v for k, v in _extras(r).items()}
    out.pop("gravity", None)  # roll and pitch once more
    if out.get("pred_masks") is not None:
        out["mask_probs"] = out.pop("pred_masks").sigmoid()
    if (g := out.pop("gaussians", None)) is not None:
        out |= {f"gaussians.{f.name}": getattr(g, f.name) for f in dataclasses.fields(g)}
    for k in [k for k, v in out.items() if isinstance(v, (tuple, list))]:
        out |= {f"{k}.{i}": v for i, v in enumerate(out.pop(k))}
    return {k: _pick(v) for k, v in out.items() if isinstance(v, torch.Tensor) and v.numel()}


def _extras(r: Any) -> dict[str, Any]:  # noqa: ANN401
    return dict(getattr(r, "extras", None) or {})


def _share(a: np.ndarray, b: np.ndarray) -> float:
    """The share of the points of `a` with one of `b` within 1 px."""
    if not len(a) or not len(b):
        return float(not len(a))
    return float((torch.cdist(torch.from_numpy(a), torch.from_numpy(b)).amin(1) <= 1).double().mean())


Distance = tuple[float, float, float]  # each value capped at the model's own error; uncapped; signed


def _values(a: np.ndarray, b: np.ndarray, cap: float | None) -> Distance | None:
    """The distance of `b` to `a` where both are finite; for integers and masks the share that differs."""
    if a.shape != b.shape or not a.size:
        return None
    if a.dtype.kind != "f":
        return (share := float(np.mean(a != b))), share, 0.0
    ok = np.isfinite(a) & np.isfinite(b)
    d = b[ok].astype(np.float64) - a[ok]
    if not d.size:
        return None
    return float(np.minimum(np.abs(d), np.inf if cap is None else cap).mean()), float(np.abs(d).mean()), float(d.mean())


def distances(
    want: dict[str, np.ndarray], got: dict[str, np.ndarray], own: dict[str, float]
) -> dict[str, Distance | None]:
    """Distance of every output of `got` to the float32 `want`."""
    if "matches" in want:  # the share of the matches that the other side does not have
        a, b = want["matches"], got["matches"]
        lost = 1 - (_share(a, b) + _share(b, a)) / 2
        return {"matches": (lost, lost, 0.0)}
    if "token_ids" in want:
        a, b = want["token_ids"], got["token_ids"]
        n = min(len(a), len(b))
        lost = 1 - float((a[:n] == b[:n]).sum()) / max(len(a), len(b), 1)
        return {"token_ids": (lost, lost, 0.0)}
    if "boxes" not in want:
        if "certainty" in want:  # a warp means nothing where the second image does not show the pixel
            blind = want["certainty"] <= 0.5  # noqa: PLR2004
            want = want | {k: np.where(blind, np.nan, want[k]) for k in ("warp.x", "warp.y")}
        return {k: _values(v, got[k], own.get(k)) if k in got else None for k, v in want.items()}
    labels = [x.get("labels") for x in (want, got)]
    same = None if labels[0] is None or labels[1] is None else labels[0].reshape(-1, 1) == labels[1].reshape(1, -1)
    i, j = pair(want["boxes"], got["boxes"], same)
    out = {
        k: _values(want[k][i], got[k][j], own.get(k)) for k in want.keys() & got.keys() - {"labels", "scores", "texts"}
    }
    scores = [x["scores"].flatten() for x in (want, got)]
    if len(scores[0]) + len(scores[1]):  # an instance without a partner fell below the threshold on the other side
        low = min(float(s.min()) for s in scores if len(s))
        lost = [float((np.delete(s, k) - low).sum()) for s, k in zip(scores, (i, j), strict=True)]
        d, count = scores[1][j] - scores[0][i], len(scores[0]) + len(scores[1]) - len(i)
        far = (float(np.abs(d).sum()) + sum(lost)) / count
        out["scores"] = far, far, (float(d.sum()) + lost[1] - lost[0]) / count
    if "texts" in want and len(want["texts"]):
        missing = 1 - float((want["texts"][i] == got["texts"][j]).sum()) / len(want["texts"])
        out["texts"] = missing, missing, 0.0
    return out


class Peak:
    """Forward hook: the largest finite |value| that any module of a network puts out."""

    def __init__(self, model: Any) -> None:  # noqa: ANN401, D107
        self.top: torch.Tensor | None = None
        try:
            nets = model._runner.networks()  # noqa: SLF001 - the task's own runner contract
        except (NotImplementedError, RuntimeError):
            nets = ()
        for m in {m for net in nets for m in net.modules()}:
            m.register_forward_hook(self)

    def __call__(self, _module: Any, _args: Any, out: Any) -> None:  # noqa: ANN401, D102
        for t in out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(t, torch.Tensor) and t.is_floating_point() and t.numel():
                top = torch.stack(torch.aminmax(t.detach())).abs().amax().float()
                top = torch.where(torch.isfinite(top), top, 0.0)
                self.top = top if self.top is None else torch.maximum(self.top, top.to(self.top.device))


def _call(model: Any, item: Item) -> Any:  # noqa: ANN401
    torch.manual_seed(0)
    if model.card.task == "segmentation":
        return model(*item.args, logits=True)
    if "caption" in item.gt:  # both towers
        return {"descriptor": model(*item.args).descriptor, "text": model.encode_text([item.gt["caption"]])}
    if "box" in item.gt:  # SAM: a point (three masks), a box with it (one mask), a clip if the model takes one
        emb = model.get_image_embeddings(*item.args)
        out = {
            "": model(emb, **item.kw),
            "box_": model(emb, **item.kw, input_boxes=item.gt["box"], multimask_output=False),
        }
        if "clip" in item.gt:
            out["video_"] = model.video(item.gt["clip"][0], input_boxes=item.gt["clip"][1])
        return out
    if model.card.task == "features" and model._runner.video:  # noqa: SLF001 - a clip that pans over the photo
        return model.video([item.args[0][16 * s : 16 * s + 352, 16 * s : 16 * s + 512] for s in range(8)])
    return model(*item.args, **item.kw)


_INPUTS: dict[tuple[str, int], list[Item]] = {}  # of the current model: its three arms take the same


def _arm(
    ref: str, n: int, load: dict[str, Any], each: Callable[..., Any], *, peak: bool = False
) -> tuple[list[Any], str, float]:
    """`each(model, item, result)` over the inputs of a model loaded with `load`; the dtype and the largest |value|."""
    name, _, option = ref.partition("+")
    on = {option} if option else {"normals"} & set(registry.resolve(_task(name), name)[0].options)
    model = fastforks.load(name, device="cuda", **load, **dict.fromkeys(on, True))
    if (ref, n) not in _INPUTS:
        _INPUTS.clear()
        _INPUTS[ref, n] = items(model, n)
    inputs = _INPUTS[ref, n]
    _call(model, inputs[0])  # plans and tables of the size, as after a user's first call
    top = Peak(model) if peak else None
    out, begin = [], time.perf_counter()
    for i, item in enumerate(inputs):
        if i >= MIN_IMAGES and time.perf_counter() - begin > ARM_SECONDS:
            break
        out.append(each(model, item, _call(model, item)))
    dtype = str(model.backend.dtype)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out, dtype, 0.0 if top is None or top.top is None else float(top.top)


def _task(ref: str) -> str:
    return next(t for t in registry.TASKS if ref.split("@", maxsplit=1)[0] in registry.cards(t))


def _commit() -> str:
    """The last commit of the library this process imported."""
    where = str(Path(fastforks.__file__).parent)
    cmd = ["git", "-C", where, "log", "-1", "--format=%h", "--", "."]
    return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout.strip()


def _references(ref: str, n: int, folder: Path, *, fresh: bool) -> dict[str, Any]:
    """The stored float32 and portable float16 outputs of a model, recorded if they are missing.

    `want` and `p16`: per input the outputs; `own`: the model's own error per output (mean over the inputs).
    """
    path = folder / f"{ref.replace('@', '-')}-{n}.npz"
    if fresh or not path.exists():
        both = lambda model, item, r: (maps(model, r), own_error(model, item, r))  # noqa: E731
        got, _, top = _arm(ref, n, {"mode": "portable", "dtype": "float32"}, both, peak=True)
        half, dtype, _ = _arm(ref, n, {"mode": "portable"}, lambda model, _, r: maps(model, r))
        got = got[: len(half)]
        errors: dict[str, list[float]] = {}
        for _, e in got:
            for k, v in e.items():
                errors.setdefault(k, []).extend([] if v is None or not math.isfinite(v) else [v])
        meta = {"own": {k: statistics.fmean(v) for k, v in errors.items() if v}, "peak": top / 65504, "dtype": dtype}
        meta |= {"commit": _commit(), "torch": torch.__version__, "date": time.strftime("%Y-%m-%d"), "n": len(got)}
        arrays = {f"want/{i}/{k}": v for i, (m, _) in enumerate(got) for k, v in m.items()}
        arrays |= {f"p16/{i}/{k}": v for i, m in enumerate(half) for k, v in m.items()}
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(path.with_suffix(".tmp.npz"), meta=json.dumps(meta), **arrays)
        path.with_suffix(".tmp.npz").replace(path)
    with np.load(path) as z:
        out = json.loads(str(z["meta"]))
        for arm in ("want", "p16"):
            out[arm] = [{} for _ in range(out["n"])]
            for k in z.files:
                side, _, rest = k.partition("/")
                i, _, name = rest.partition("/")
                if side == arm and int(i) < out["n"]:  # one arm may have come further than the other in its time
                    out[arm][int(i)][name] = z[k]
    return out


def measure(ref: str, n: int, folder: Path, *, fresh: bool = False) -> dict[str, Any]:
    """The row of a model: the distances of kernels and portable float16 to float32 on every input."""
    refs = _references(ref, n, folder, fresh=fresh)
    builds: set[str] = set()

    def each(model: Any, _: Item, r: Any) -> dict[str, np.ndarray]:  # noqa: ANN401
        builds.update(model.backend.kernels)
        return maps(model, r)

    got, dtype, _ = _arm(ref, n, {"mode": "kernels"}, each)
    bad = lambda x: {k: int((~np.isfinite(v)).sum()) for k, v in x.items() if v.dtype.kind == "f"}  # noqa: E731
    fields: dict[str, dict[str, Any]] = {}
    for i in range(min(len(got), refs["n"])):
        want = refs["want"][i]
        for out, names in ((got[i], ("kernels", "raw", "bias")), (refs["p16"][i], ("portable", None, "bias16"))):
            for k, d in distances(want, out, refs["own"]).items():
                f = fields.setdefault(k, {"own": refs["own"].get(k), "nonfinite": 0})
                f["share"] = want[k].dtype.kind != "f" or k == "matches"
                for name, x in zip(names, d or (None,) * 3, strict=True):
                    if name is not None:
                        row = f.setdefault(name, [])
                        row += [None] * (i - len(row)) + [None if x is None else float(f"{x:.4g}")]
        ours, theirs, base = bad(got[i]), bad(refs["p16"][i]), bad(want)
        for k in fields.keys() & ours.keys() & base.keys():  # more than float32 and portable float16 have
            fields[k]["nonfinite"] += max(0, ours[k] - max(base[k], theirs.get(k, 0)))
    return {
        "ref": ref,
        "asked": n,
        "images": min(len(got), refs["n"]),
        "dtype": dtype,
        "kernels": sorted(builds),
        "gpu": torch.cuda.get_device_name(),
        "commit": _commit(),
        "date": time.strftime("%Y-%m-%d"),
        "peak": round(refs["peak"], 4),
        "references": {k: refs[k] for k in ("commit", "date", "dtype")},
        "fields": fields,
    }


def _done(row: dict[str, Any] | None, n: int) -> bool:
    """Is the model decided, or are `n` inputs no more than the row has or could get?"""
    if row is None or "error" in row:
        return row is not None
    return row["asked"] >= n or row["images"] < row["asked"] or judge_row(row)[0] != "open"


def many(a: argparse.Namespace) -> int:
    """`--images`: a row per model in `a.out`; 1 if a model is worse, 3 if the time is over before the last one."""
    out, begin = Path(a.out), time.perf_counter()
    rows = {r["ref"]: r for r in _rows(a.out)} if out.exists() else {}
    for ref in a.ref:
        for n in a.images:
            if _done(rows.get(ref), n):
                continue
            if time.perf_counter() - begin > a.max_seconds:
                return 3
            try:
                row = measure(ref, n, Path(a.references), fresh=a.fresh)
            except Exception as e:  # noqa: BLE001 - recorded; the other models go on
                traceback.print_exc()
                row = {"ref": ref, "error": f"{type(e).__name__}: {e}"[:300]}
            gc.collect()
            torch.cuda.empty_cache()
            rows[ref] = row
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            verdict_ = "error" if "error" in row else judge_row(row)[0]
            print(f"{ref}: {verdict_}, {row.get('images')} inputs ({time.perf_counter() - begin:.0f} s)", flush=True)
    return int(any("error" not in rows[r] and judge_row(rows[r])[0] == "worse" for r in a.ref))


def accept(path: str) -> int:
    """`--accept`: a proof for every model over a golden limit whose rows (`REF`, `REF+option`) are all `not worse`."""
    sys.path.insert(0, str(Path(__file__).parents[1] / "tests"))
    import goldens  # noqa: PLC0415 - tests and goldens are needed by this command alone
    import test_golden as tg  # noqa: PLC0415

    proofs = json.loads(goldens.PROOFS.read_text(encoding="utf-8")) if goldens.PROOFS.is_file() else {}
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in _rows(path):
        groups.setdefault(row["ref"].partition("+")[0].partition("@")[0], []).append(row)
    for name, rows in groups.items():
        ref = registry.resolve(_task(name), name)[1].ref
        verdicts = ["error" if "error" in r else judge_row(r)[0] for r in rows]
        entry = proofs.pop(ref, {})  # {Linux proof..., "windows": proof}: a run replaces only its own system's
        other = {k: v for k, v in entry.items() if (k == "windows") != WINDOWS}
        if other:
            proofs[ref] = other
        if set(verdicts) != {"not worse"}:
            print(f"{ref}: {', '.join(verdicts)}, not accepted")
            continue
        want = tg.golden(ref)
        opts = tg.options(ref, want)
        calls, backend = tg.run(
            ref, mode="kernels", device="cuda", opts=opts, want=want, built=tg.gpu_built(ref, "kernels")
        )
        proved = set.intersection(*(set(r["kernels"]) for r in rows))
        if missing := set(backend.kernels) - proved:
            print(f"{ref}: the rows were measured with other builds than {sorted(missing)}, not accepted")
            continue
        over: dict[str, list[float]] = {}
        for got in calls:
            for k, (mean, p99, limit, limit99) in tg.gpu_errors(ref, "kernels", tg.outputs(ref, want), got)[
                "rows"
            ].items():
                if mean >= limit or p99 >= limit99:
                    old = over.get(k, [0.0, 0.0])
                    over[k] = [float(f"{max(x, y):.4g}") for x, y in zip(old, (mean, p99), strict=True)]
        print(f"{ref}: accepted {over}" if over else f"{ref}: within its limits, needs no proof")
        if over:
            keep = ("ref", "images", "gpu", "commit", "date")
            proof = {
                "kernels": sorted(backend.kernels),
                "golden": over,
                "runs": [{k: r[k] for k in keep} for r in rows],
            }
            proofs[ref] = other | ({"windows": proof} if WINDOWS else proof)
    text = ",\n".join(f"{json.dumps(k)}: {json.dumps(proofs[k])}" for k in sorted(proofs))
    goldens.PROOFS.write_text(f"{{\n{text}\n}}\n", encoding="utf-8", newline="\n")
    return 0


def _rows(path: str) -> list[dict[str, Any]]:
    """The last row of every model."""
    return list({r["ref"]: r for r in map(json.loads, Path(path).read_text(encoding="utf-8").splitlines())}.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref", nargs="*", help="REF HxW (HxW as a survey row has it), or models for --images")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--out")
    ap.add_argument("--images", type=int, nargs="+", help="numbers of inputs; the next one is for undecided models")
    ap.add_argument("--references", help="folder of the stored reference outputs")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=1e9)
    ap.add_argument("--table", help="print the verdicts of a rows file")
    ap.add_argument("--accept", metavar="ROWS", help="write the proofs of a rows file for the golden tests")
    ap.add_argument("--against", help="an older rows file as the reference arm of --table")
    a = ap.parse_args()
    if a.table:
        print(table(_rows(a.table), {r["ref"]: r for r in _rows(a.against)} if a.against else None))
        return
    if a.accept:
        sys.exit(accept(a.accept))
    if a.images:
        if not (a.references and a.out and a.ref):
            ap.error("--images needs models, --references and --out")
        sys.exit(many(a))
    if len(a.ref) != 2:  # noqa: PLR2004
        ap.error("give REF HxW, --images or --table")
    a.ref, a.input = a.ref
    h, w = (int(v) for v in a.input.split("x")[-2:])
    if a.ref in SWAPPED:
        h, w = w, h
    ref = _outputs(a.ref, "portable", h, w, "float32")
    ctl = _outputs(a.ref, "portable", h, w, a.dtype)
    ker = _outputs(a.ref, "kernels", h, w, a.dtype)
    keys = ref.keys() & ctl.keys() & ker.keys()
    leaves = {
        k: {"size": int(ref[k].size), "control": _error(ref[k], ctl[k]), "kernels": _error(ref[k], ker[k])}
        for k in sorted(keys)
    }
    missing = sorted((ref.keys() | ker.keys()) - keys)
    row = {
        "ref": a.ref,
        "input": a.input,
        "dtype": a.dtype,
        "gpu": torch.cuda.get_device_name(),
        "date": dt.datetime.now(dt.timezone.utc).date().isoformat(),
        "verdict": "mismatch" if ref.keys() ^ ker.keys() else verdict(leaves),
        "missing": missing,
        "leaves": leaves,
    }
    line = json.dumps(row)
    print(line)
    if a.out:
        with Path(a.out).open("a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
