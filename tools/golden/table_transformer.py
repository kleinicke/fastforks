"""Table Transformer goldens from the reference implementation.

Reference: upstream microsoft/table-transformer (`COMMIT`), CPU float32: the vendored DETR (`detr/models`, built by its
`build_model` from `src/detection_config.json` / `src/structure_config.json`, strict checkpoint load) with the
reference's own `MaxResize`, ImageNet normalisation and `outputs_to_objects` (the functions are taken from
`src/inference.py` by name; the module itself imports PyMuPDF, pandas and matplotlib). Files are fetched with `gh api`
into a temporary folder; the only change is that torchvision is not asked for pretrained ResNet-18 weights (the
checkpoint overwrites them). The repository has no test images, so the input is a page rendered here, deterministically
(`page`: A4 at 100 dpi, a title, text lines and a ruled table of 5 columns x 7 rows with Pillow's bundled font); the
detector runs on the page, the structure models on the table crop with `PAD` pixels of margin (the structure models
expect tightly cropped tables). The score threshold (the ref's `options` in golden.toml, which the test loads with) is
the midpoint of the widest gap between consecutive object scores (the lowest against 0) in `GAP_RANGE`, so fp16
GPU runs keep the same set.
Stored: the input image (`input`, RGB), boxes (input pixels), scores and labels (the checkpoint's class index), as
float32. Needs torch, torchvision, scipy and packaging.

    FASTFORKS_GOLDEN_PATH=... FASTFORKS_WEIGHTS_PATH=... python tools/golden/table_transformer.py [tatr-detection ...]
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from _common import goldens, write
from PIL import Image, ImageDraw, ImageFont

from fastforks._core import registry

FAMILY = "table_transformer"
UPSTREAM = "https://github.com/microsoft/table-transformer"
COMMIT = "16d124f616109746b7785f03085100f1f6247575"
CONFIGS = {"tatr-detection": "detection", "tatr-structure": "structure", "tatr-structure-v1.1": "structure"}
INFERENCE_NAMES = {"MaxResize", "box_cxcywh_to_xyxy", "rescale_bboxes", "outputs_to_objects", "get_class_map"}
PAD = 5  # margin of the table crop for the structure models
GAP_RANGE = (0.3, 0.9)
COLUMNS = ("Group", "Samples", "Mean", "Std. dev.", "p-value")
ROWS = (
    ("Control", "48", "12.4", "3.1", "0.412"),
    ("Dose A", "51", "14.9", "3.6", "0.031"),
    ("Dose B", "47", "17.2", "4.0", "0.004"),
    ("Dose C", "50", "19.8", "4.4", "0.001"),
    ("Placebo", "49", "12.1", "2.9", "0.538"),
    ("Pooled", "245", "15.3", "4.7", "0.012"),
)


def fetch(path: str) -> bytes:
    """A file of the reference repository at `COMMIT` (through the GitHub API)."""
    cmd = [
        "gh",
        "api",
        f"repos/microsoft/table-transformer/contents/{path}?ref={COMMIT}",
        "-H",
        "Accept: application/vnd.github.raw",
    ]
    return subprocess.run(cmd, check=True, capture_output=True).stdout


def reference_files(root: Path) -> None:
    """Write the configs, `src/inference.py` and the python files of `detr/models` and `detr/util` below `root`."""
    names = ["src/detection_config.json", "src/structure_config.json", "src/inference.py"]
    tree = subprocess.run(
        ["gh", "api", f"repos/microsoft/table-transformer/git/trees/{COMMIT}?recursive=1", "--jq", ".tree[].path"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    names += [p for p in tree if p.startswith(("detr/models/", "detr/util/")) and p.endswith(".py")]
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(fetch(name))


def inference_functions(source: str) -> dict[str, Any]:
    """`INFERENCE_NAMES` of `src/inference.py` (class and function definitions, executed on their own)."""
    tree = ast.parse(source)
    keep = [n for n in tree.body if isinstance(n, ast.ClassDef | ast.FunctionDef) and n.name in INFERENCE_NAMES]
    module = ast.Module(body=keep, type_ignores=[])
    scope: dict[str, Any] = {"torch": torch}
    exec(compile(module, "inference.py", "exec"), scope)  # noqa: S102 - the pinned reference code
    return scope


def page() -> tuple[Image.Image, tuple[int, int, int, int]]:
    """The test page (RGB) and the table's box: A4 at 100 dpi, a title, text lines and a ruled table."""
    img = Image.new("RGB", (827, 1169), "white")
    draw = ImageDraw.Draw(img)
    title, body, small = (ImageFont.load_default(size=s) for s in (30, 17, 17))
    draw.text((90, 80), "Results of the dose-response study", fill="black", font=title)
    for i in range(5):
        draw.text(
            (90, 150 + 26 * i),
            "The samples were weighed twice and the mean of both readings is given.",
            fill=(30, 30, 30),
            font=body,
        )
    x0, y0, cw, rh = 90, 340, 130, 44
    x1, y1 = x0 + cw * len(COLUMNS), y0 + rh * (len(ROWS) + 1)
    draw.text((x0, y0 - 30), "Table 1. Summary of the measurements per group.", fill="black", font=small)
    draw.rectangle((x0, y0, x1, y1), outline="black", width=2)
    for r in range(1, len(ROWS) + 1):
        draw.line((x0, y0 + r * rh, x1, y0 + r * rh), fill="black", width=2 if r == 1 else 1)
    for c in range(1, len(COLUMNS)):
        draw.line((x0 + c * cw, y0, x0 + c * cw, y1), fill="black", width=1)
    for r, row in enumerate((COLUMNS, *ROWS)):
        for c, cell in enumerate(row):
            draw.text((x0 + c * cw + 14, y0 + r * rh + 12), cell, fill="black", font=body)
    for i in range(8):
        draw.text(
            (90, y1 + 50 + 26 * i),
            "Differences between the groups were tested with a two-sided t-test.",
            fill=(30, 30, 30),
            font=body,
        )
    return img, (x0, y0, x1, y1)


def reference(root: Path, kind: str, checkpoint: Path) -> torch.nn.Module:
    """The official network (CPU, float32, eval) with the checkpoint loaded strictly."""
    import torchvision  # noqa: PLC0415

    resnet18 = getattr(torchvision.models.resnet18, "__wrapped__", torchvision.models.resnet18)

    def no_pretrained(**kw: object) -> torch.nn.Module:
        kw.pop("pretrained", None)
        return resnet18(weights=None, **kw)

    no_pretrained.__wrapped__ = resnet18  # type: ignore[attr-defined]
    # The checkpoint already contains the backbone. Restore torchvision and the search path after construction.
    with (
        patch.object(torchvision.models, "resnet18", no_pretrained),
        patch.object(sys, "path", [str(root / "detr"), *sys.path]),
    ):
        from models import build_model  # noqa: PLC0415

        config = json.loads((root / "src" / f"{kind}_config.json").read_text())
        args = SimpleNamespace(**{**config, "device": "cpu"})
        model, _, _ = build_model(args)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


def preprocessing(ref_fns: dict[str, Any], kind: str) -> Any:  # noqa: ANN401
    """The same Microsoft resize and normalization for the golden and timing calls."""
    from torchvision import transforms  # noqa: PLC0415

    return transforms.Compose(
        [
            ref_fns["MaxResize"](800 if kind == "detection" else 1000),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def main() -> None:
    img, box = page()
    crop = img.crop((box[0] - PAD, box[1] - PAD, box[2] + PAD, box[3] + PAD))
    tmp = tempfile.TemporaryDirectory(prefix="ff-tatr-")
    root = Path(tmp.name)
    reference_files(root)
    ref_fns = inference_functions((root / "src/inference.py").read_text())

    for card, variant in registry.cards("detection").values():
        if card.family != FAMILY or (sys.argv[1:] and variant.id not in sys.argv[1:]):
            continue
        kind = CONFIGS[variant.id]
        source = img if kind == "detection" else crop
        transform = preprocessing(ref_fns, kind)
        (ckpt,) = registry.weights(card, variant)
        model = reference(root, kind, ckpt)
        class_map = ref_fns["get_class_map"](kind)
        idx2name = {v: k for k, v in class_map.items()}
        with torch.inference_mode():
            outputs = model([transform(source)])
        objects = ref_fns["outputs_to_objects"](outputs, source.size, idx2name)
        scores = np.array([o["score"] for o in objects], np.float64)
        s = np.append(np.sort(scores)[::-1], 0.0)  # the last object against nothing
        mid = (s[:-1] + s[1:]) / 2
        i = int(np.argmax(np.where((mid >= GAP_RANGE[0]) & (mid <= GAP_RANGE[1]), s[:-1] - s[1:], -1)))
        threshold = round(float(mid[i]), 3)
        kept = sorted((o for o in objects if o["score"] >= threshold), key=lambda o: -o["score"])
        maps = {
            "input": np.asarray(source),
            "boxes": np.array([o["bbox"] for o in kept]).reshape(-1, 4),
            "scores": np.array([o["score"] for o in kept]),
            "labels": np.array([class_map[o["label"]] for o in kept]),
        }
        ref = f"{variant.id}@{variant.revision}"
        write(
            ref,
            {k: np.asarray(v, np.float32) for k, v in maps.items()},
            family=FAMILY,
            upstream=f"{UPSTREAM}@{COMMIT}",
            patch=None,
            settings=f"CPU float32, official MaxResize + outputs_to_objects ({kind}), "
            f"{'rendered page' if kind == 'detection' else 'table crop of the rendered page'} "
            f"({source.width}x{source.height}), score threshold {threshold}, torch {torch.__version__}",
            task="detection",
        )
        store = goldens.load(FAMILY, "detection")
        store["refs"][ref]["options"] = [["score_threshold", threshold]]  # the test loads with these
        goldens.dump(FAMILY, store, "detection")
        print(f"  {ref}: {len(kept)} kept of {len(scores)}, gap {s[i]:.3f} / {s[i + 1]:.3f}, labels {maps['labels']}")
    tmp.cleanup()


if __name__ == "__main__":
    main()
