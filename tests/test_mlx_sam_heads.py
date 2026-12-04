"""The hand-written MLX prompt encoder, mask decoder and mask postprocessing of the SAM families (and SAM's encoder).

Every prompt kind on the hand arm against the graph / PyTorch-decoder arm (`FASTFORKS_MLX_GRAPH=1`), in float32, at an
odd image size and on a batch of two images, plus the proofs the port rests on: the conversion cache is a replay (a
hit never reads a weight value) and the encoder neck's float32 island (`MlxEncoder` `neck_dtype`).
Needs mlx and the weights: `pytest tests/test_mlx_sam_heads.py --slow` (GPU jobs: under the GPU lock).
"""

from __future__ import annotations

import gc
import importlib.util
from typing import Any

import numpy as np
import pytest

pytestmark = [
    pytest.mark.model,
    pytest.mark.mlx,
    pytest.mark.slow,
    pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="no mlx"),
]

REFS = ["mobile-sam", "sam-vit-b", "sam-hq-vit-b"]
# per ref: the family module, and the name its runner builds the upstream network with (patched in the cache test)
SKELETON = {"mobile-sam": "mobile_sam", "sam-vit-b": "sam", "sam-hq-vit-b": "sam_hq"}
SIZE = (251, 333)
_LABELS = 1e-3  # the share of mask pixels that may differ (a logit within float noise of the threshold)

P1 = [[[100.0, 120.0]]]
PTS = [[[100.0, 120.0], [200.0, 60.0], [30.0, 200.0]]]
BOXES = [[40.0, 30.0, 250.0, 200.0]]
TWO = [[[100.0, 120.0], [250.0, 40.0]], [[20.0, 30.0], [150.0, 200.0]]]  # two prompts of two points each


def _image(seed: int = 0, size: tuple[int, int] = SIZE) -> np.ndarray:
    rng = np.random.default_rng(seed)
    low = rng.random((size[0] // 8 + 1, size[1] // 8 + 1, 3))  # blobs, not noise: masks with structure
    img = np.kron(low, np.ones((8, 8, 1)))[: size[0], : size[1]]
    return (img * 255).astype(np.uint8)


def _cases(prev: np.ndarray) -> dict[str, dict[str, Any]]:
    """Every prompt kind: labelled points, a padding label, boxes, mask inputs, multimask on / off, a prompt batch."""
    return {
        "point": {"input_points": P1, "input_labels": [[1]]},
        "point_single": {"input_points": P1, "input_labels": [[1]], "multimask_output": False},
        "points_labels": {"input_points": PTS, "input_labels": [[1, 0, 1]]},
        "points_padding": {"input_points": PTS, "input_labels": [[1, -1, 0]], "multimask_output": False},
        "negative": {"input_points": P1, "input_labels": [[0]]},
        "box": {"input_boxes": BOXES},
        "box_single": {"input_boxes": BOXES, "multimask_output": False},
        "boxes": {"input_boxes": [[40.0, 30.0, 250.0, 200.0], [10.0, 10.0, 120.0, 90.0]]},
        "box_point": {"input_boxes": BOXES, "input_points": P1, "input_labels": [[1]]},
        "mask": {"input_masks": prev[:1]},
        "mask_point": {"input_masks": prev[:1], "input_points": P1, "input_labels": [[1]], "multimask_output": False},
        "mask_box": {"input_masks": prev[:1], "input_boxes": BOXES},
        "batched_points": {"input_points": TWO, "input_labels": [[1, 1], [1, 0]]},
        "batched_points_single": {"input_points": TWO, "input_labels": [[1, 1], [1, 0]], "multimask_output": False},
        "batched_masks": {"input_masks": prev[:2], "multimask_output": False},
    }


def _load(ref: str, monkeypatch: pytest.MonkeyPatch, *, graph: bool = False, dtype: str = "float32") -> Any:
    from fastforks import promptable_segmentation  # noqa: PLC0415

    monkeypatch.setenv("FASTFORKS_MLX_GRAPH", "1" if graph else "0")
    return promptable_segmentation.load(ref, mode="portable", device="mlx", dtype=dtype)


def _compare(got: Any, want: Any, tol: float, what: str) -> list[str]:
    bad = []
    for k in ("pred_masks", "iou_scores"):
        g, w = getattr(got, k).float().numpy(), getattr(want, k).float().numpy()
        if g.shape != w.shape:
            bad.append(f"{what} {k}: shape {g.shape} vs {w.shape}")
            continue
        rel = float(np.max(np.abs(g.astype(np.float64) - w))) / max(float(np.max(np.abs(w))), 1e-12)
        if not rel <= tol:
            bad.append(f"{what} {k}: max |diff| {rel:.2e} of the largest magnitude (tol {tol:g})")
    g, w = got.masks.numpy(), want.masks.numpy()
    share = float(np.mean(g != w)) if g.shape == w.shape else 1.0
    if not share <= _LABELS:
        bad.append(f"{what} masks: {share:.2e} of the pixels differ (tol {_LABELS:g})")
    return bad


@pytest.mark.parametrize("ref", REFS)
def test_prompt_kinds_match_graph(ref: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every prompt kind, a kept embedding reused for several prompts, and a batch of two images."""
    image, other = _image(0), _image(1)
    hand = _load(ref, monkeypatch)
    graph = _load(ref, monkeypatch, graph=True)
    prev = graph(image, input_points=P1, input_labels=[[1]]).pred_masks[0, :1]  # [1, 256, 256]: a previous mask
    prev2 = graph(image, input_points=TWO, input_labels=[[1, 1], [1, 0]], multimask_output=False).pred_masks
    prev = np.concatenate([prev.numpy()[None], prev2.numpy()[:, :1]])  # [3, 1, 256, 256]
    cases = _cases(prev)
    bad: list[str] = []
    emb_hand, emb_graph = hand.get_image_embeddings(image), graph.get_image_embeddings(image)
    for name, kw in cases.items():
        for style, (a, b) in {"image": (image, image), "embedding": (emb_hand, emb_graph)}.items():
            got, want = hand(a, **kw), graph(b, **kw)
            bad += _compare(got, want, 2e-4, f"{name} ({style}):")
    # a batch of two images (a prompt each)
    got = hand([image, other], input_points=[P1, PTS], input_labels=[[[1]], [[1, 0, 1]]])
    want = graph([image, other], input_points=[P1, PTS], input_labels=[[[1]], [[1, 0, 1]]])
    assert len(got) == len(want) == 2
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        bad += _compare(g, w, 2e-4, f"batch 2 image {i}:")
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("ref", REFS)
def test_odd_sizes(ref: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Portrait, tiny and large-ish images: the resize, the padding and the postprocess crop."""
    hand = _load(ref, monkeypatch)
    graph = _load(ref, monkeypatch, graph=True)
    bad: list[str] = []
    for size in [(333, 251), (97, 53), (1000, 1000), (64, 1500)]:
        img = _image(2, size)
        kw = {"input_points": [[[size[1] / 3, size[0] / 2]]], "input_labels": [[1]]}
        bad += _compare(hand(img, **kw), graph(img, **kw), 2e-4, f"{size}:")
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("ref", REFS)
def test_cache_hit_reads_no_weight_values(ref: str, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A second load replays the conversion cache on a skeleton whose weights are NaN: if any value were read from it
    (a fold, a transpose, a gather outside `derived`), the output would not be finite and bit-equal to the first."""
    import importlib  # noqa: PLC0415

    import torch  # noqa: PLC0415

    mod = importlib.import_module(f"fastforks.promptable_segmentation.models.{SKELETON[ref]}.model")
    monkeypatch.setenv("FASTFORKS_CACHE", str(tmp_path))
    name = "build" if hasattr(mod, "build") else "Sam"  # SAM builds its network with a function
    real = getattr(mod, name)

    def nan(*a: Any, **k: Any) -> Any:
        net = real(*a, **k)
        with torch.no_grad():
            for t in [*net.parameters(), *net.buffers()]:
                if t.is_floating_point():
                    t.fill_(float("nan"))
        return net

    image = _image(0)
    kw = {"input_points": PTS, "input_labels": [[1, 0, 1]]}
    first = _load(ref, monkeypatch)(image, **kw)  # a miss: converts the real weights
    gc.collect()
    monkeypatch.setattr(mod, name, nan)
    second = _load(ref, monkeypatch)(image, **kw)  # a hit: the skeleton is never read
    for k in ("pred_masks", "iou_scores"):
        a, b = getattr(first, k).numpy(), getattr(second, k).numpy()
        assert np.isfinite(b).all(), k
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("ref", [*REFS, "edgetam", "sam2.1-hiera-tiny"])
def test_cache_hit_needs_no_torch_network(ref: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cache hit builds from the stored structure: no network on the meta device (EdgeTAM's needs timm)."""
    from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx
    from fastforks.shared.mlx_skeleton import Node  # noqa: PLC0415

    _load(ref, monkeypatch)  # converts if needed
    gc.collect()
    real = mlx_port._run  # noqa: SLF001
    replayed: list[bool] = []

    def run(tape: Any, make: Any, net: Any) -> Any:
        if tape.replay is not None:
            replayed.append(isinstance(net, Node))
        return real(tape, make, net)

    monkeypatch.setattr(mlx_port, "_run", run)
    _load(ref, monkeypatch)
    assert replayed
    assert all(replayed), replayed


@pytest.mark.parametrize(("side", "length"), [(14, 27), (64, 127), (14, 31), (8, 27), (20, 13), (17, 33)])
def test_rel_table_matches_get_rel_pos(side: int, length: int) -> None:
    """The numpy gather behind SAM's relative-position tables, with and without the interpolation of a table of
    another length (a checkpoint for a different image size), against upstream's `get_rel_pos`."""
    import torch  # noqa: PLC0415

    from fastforks.promptable_segmentation.models.sam.net.image_encoder import get_rel_pos  # noqa: PLC0415
    from fastforks.shared.mlx_sam import _rel_table  # noqa: PLC0415

    param = torch.randn(length, 64, generator=torch.Generator().manual_seed(side * 100 + length))
    np.testing.assert_allclose(
        _rel_table(param, side), get_rel_pos(side, side, param).numpy(), rtol=0, atol=2e-5
    )  # torch interpolates in float32
