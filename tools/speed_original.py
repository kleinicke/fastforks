"""Speed + peak memory of the authors' original code per precision tier (`tools/_original.py`), bench_upstream inputs.

    VENV/python tools/speed_original.py TASK REF[,REF...] --tiers upstream,upstream16,upstreamhalf --out rows.jsonl

Same inputs and timing as `bench/bench_upstream.py run` (its `inputs(ref)` / `inputs_for(task)`, `measure`: median of
`--runs` after `--warmup` calls, CUDA-synchronized; peak_first = first call after a reset; peak = over all calls), but
one row per tier: `mode` "upstream" with `dtype` and `how` (`fp32`, `authors flag`, `autocast`, `half`) of the tier as
the accuracy evals run it, so the docs' "original fp32" / "original fp16" columns time exactly the measured code path.
`commit` = the card's upstream pin, `ff_commit` = the fastforks commit (`git log -1 -- src`). Resumable: (ref, tier,
input) rows already in `--out` are skipped; exit 3 when `--max-seconds` is spent (call again). Failures are rows with
`error` (OOM prefixed "OOM, "). Multiview uses eight 512 x 640 RGB images, as in the main FastForks speed table.
Use --legacy-multiview for historical profiles.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))
import _original


def _commit() -> str:
    root = Path(__file__).resolve().parents[1]
    return subprocess.run(
        ["git", "-C", str(root), "log", "-1", "--format=%h", "--", "src"], capture_output=True, text=True, check=False
    ).stdout.strip()


class _Features:
    """eval_features' original builder as an `Original`-like callable (prep = identity)."""

    def __init__(self, ref: str, tier: str) -> None:
        import eval_features  # noqa: PLC0415

        self.fn, meta = eval_features._original(ref, tier)  # noqa: SLF001
        self.dtype, self.how = meta["dtype"], meta["how"]
        notes = {
            "bioclip": "timm CLIP ViT pooled features before projection",
            "dinov3": "transformers pooler_output",
            "convnext": "timm num_classes=0 (pooled, head norm)",
            "tipsv2": "tips image_encoder first cls token",
            "c": "NVIDIA RADIOModel (trust_remote_code) summary",  # c-radio-*
        }
        self.note = notes.get(ref.replace("_", "-").split("-", maxsplit=1)[0], "dinov2 forward_features CLS")

    def prep(self, args: tuple[Any, ...]) -> tuple[Any, ...]:
        return args

    def __call__(self, *args: Any) -> Any:  # noqa: ANN401
        import torch  # noqa: PLC0415

        with torch.no_grad():
            return self.fn(*args)


def _pin(adapter: Any) -> str:  # noqa: ANN401
    if adapter is None:
        return ""
    try:
        return getattr(adapter, "COMMIT", None) or adapter.mod().REF_COMMIT
    except Exception:  # noqa: BLE001 - the pin is informational
        return ""


def _multiview_inputs(device: str = "cuda") -> list[tuple[str, str, tuple[Any, ...]]]:
    """The same unquantized RGB views and synthetic calibration as the FastForks eight-view speed profile."""
    import torch  # noqa: PLC0415

    from fastforks.multiview._api import _rig  # noqa: PLC0415

    rig = _rig(512, 640, 8, torch.device(device))
    args = tuple(rig[key] for key in ("images", "intrinsics", "cam_to_world", "depth_range"))
    return [("8x512x640", "synthetic (fastforks bench), 8 views", args)]


def main() -> int:  # noqa: C901, PLR0912, PLR0915 - one resumable loop
    """Command line entry; 3 = budget spent, call again."""
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("refs")
    ap.add_argument("--tiers", default="upstream,upstream16,upstreamhalf")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--max-seconds", type=float, default=200.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", default="call", choices=("call", "network"), help="network: pose network alone")
    ap.add_argument(
        "--legacy-multiview", action="store_true", help="use each adapter's historical sizes and view counts"
    )
    a = ap.parse_args()
    standard_mvs = a.task == "multiview" and not a.legacy_multiview
    input_kind = "float RGB CUDA" if standard_mvs else "uint8 CUDA"
    t0 = time.perf_counter()
    bu = _original.bench()
    import torch  # noqa: PLC0415

    measure = getattr(bu, "measure", None)
    if measure is None:
        from bench_gaps import measure  # noqa: PLC0415  # ty: ignore[unresolved-import]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    have = set()
    if out.exists():
        rows = [
            r for r in map(json.loads, out.read_text(encoding="utf-8").splitlines()) if r.get("part", "call") == a.part
        ]
        have = {(r["ref"], r["tier"], r.get("input")) for r in rows}
    torch.zeros(1, device="cuda").sum().item()
    for ref in a.refs.split(","):
        full, card, _ = _original.full_ref(a.task, ref)
        adapter = _original.LOCAL.get(card.family) or bu.FAM.get(card.family)
        for tier in a.tiers.split(","):
            own = a.task != "features" and _original.own_option(a.task, ref)
            if (tier == "upstreamhalf" and own) or (tier == "upstreamac" and not own):
                continue  # .half() only without an own option; upstreamac = upstream16 without one
            if any(k[:2] == (ref, tier) and (k[2] is None) for k in have):
                continue  # a recorded failure
            if time.perf_counter() - t0 > a.max_seconds:
                return 3
            base: dict[str, Any] = {"ref": ref, "task": a.task, "mode": "upstream", "tier": tier}
            if a.part != "call":
                base["part"] = a.part
            torch.cuda.empty_cache()
            try:
                torch.cuda.synchronize()
                tb = time.perf_counter()
                if a.task == "features":  # the accuracy eval's builder (tools/eval_features.py), batch 1
                    o = _Features(ref, tier)
                    ins = [("224x224", "synthetic (fastforks bench)", (bu.synth_u8(224, 224)[None],))]
                else:
                    o = _original.load(a.task, ref, tier, a.part)
                    if standard_mvs:
                        ins = _multiview_inputs()
                    else:
                        ins = adapter.inputs(full) if hasattr(adapter, "inputs") else bu.inputs_for(a.task)
                torch.cuda.synchronize()
                load_s = time.perf_counter() - tb
            except Exception as e:  # noqa: BLE001 - recorded
                err = f"{type(e).__name__}: {str(e)[:300]}"
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(base | {"error": ("OOM, " if "out of memory" in err else "") + err}) + "\n")
                continue
            source_input = input_kind
            if card.family in {"grounding_dino", "dfine", "lwdetr", "owlv2"}:
                source_input = "decoded RGB uint8 NumPy"
            elif card.family == "table_transformer":
                source_input = "decoded RGB PIL"
                base["comparison_scope"] = "decoded-cpu-rgb-to-cpu-detections"
            base |= {"dtype": o.dtype, "how": o.how, "note": o.note}
            for label, scene, args in ins:
                views = None
                if a.task == "multiview" and args and getattr(args[0], "ndim", None) == 4:  # noqa: PLR2004
                    views = int(args[0].shape[0])
                    if label == "512x640" and views == 8:  # noqa: PLR2004 - shared DTU profile
                        label = f"{views}x{label}"  # noqa: PLW2901 - disambiguate from the legacy HxW input
                if (ref, tier, label) in have:
                    continue
                row = base | {"input": label, "scene": scene}
                try:
                    if views is not None:
                        row["views"] = views
                    # Like FastForks bench_inputs, use the ReSplat checkpoint defaults on the synthetic rig.
                    # Only the accuracy evaluator supplies an explicit near/far range for this family.
                    pa = o.prep(args[:3] if card.family == "resplat" else args)
                    torch.cuda.empty_cache()
                    first, pf, ts = measure(lambda pa=pa, o=o: o(*pa), a.warmup, a.runs)
                    row |= {
                        "ms": round(1e3 * statistics.median(ts), 2), "ms_min": round(1e3 * min(ts), 2),
                        "runs": len(ts), "load_s": round(load_s, 2), "first_call_s": round(first, 3),
                        "peak_first_alloc_mb": round(pf[0]), "peak_first_reserved_mb": round(pf[1]),
                        "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20),
                        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
                    }  # fmt: skip
                except Exception as e:  # noqa: BLE001 - recorded
                    err = f"{type(e).__name__}: {str(e)[:300]}"
                    row["error"] = ("OOM, " if "out of memory" in err else "") + err
                    torch.cuda.empty_cache()
                row |= {
                    "protocol": f"median of {a.runs} after {a.warmup} warm-up, {source_input} input, "
                    "original code at the pinned commit, torch.no_grad; peak = max over first and timed calls",
                    "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                    "date": time.strftime("%Y-%m-%d"),
                    "commit": card.upstream_commit if card.family == "bioclip" else _pin(adapter),
                    "ff_commit": _commit(),
                    "source": "", "command": " ".join(["python", "tools/speed_original.py", *sys.argv[1:]]),
                }  # fmt: skip
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(json.dumps({k: row.get(k) for k in ("ref", "tier", "input", "ms", "peak_reserved_mb", "error")}))
            del o
    return 0


if __name__ == "__main__":
    sys.exit(main())
