"""Hand-written MLX ports against a reference at an odd input size and at batch 2.

A port's goldens run at one size and batch 1, so a shape-specialized `mx.compile`, a size-keyed RoPE or positional
table, a padding path or a batch folded into another axis can pass them and still be wrong elsewhere. Each `SHAPES`
entry runs the hand port in float32 on the task's `bench_inputs` at its odd size and, unless `batch` is off, on a batch
of two (the input and its up-down mirror stacked on the batch axis: a left-right mirror leaves a stereo pair without a
valid disparity). The reference is the family's graph arm
(`FASTFORKS_MLX_GRAPH=1`) where it has one, else the PyTorch portable network on the CPU, both in float32. Every output
must agree within `tol` of the reference output's largest magnitude; an integer output (a label map) may differ in at
most `LABELS` of its elements.

Add a family: one `Shape(ref, (h, w))` line (`batch=False` when the task's call does not take a batch, `tol` for an
iterative network whose float noise grows). Needs mlx and the weights: `pytest tests/test_mlx_hand_shapes.py --slow`
(a GPU job: under the GPU lock).
"""

from __future__ import annotations

import gc
import importlib
import importlib.util
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

pytestmark = [pytest.mark.model, pytest.mark.mlx, pytest.mark.slow]


@dataclass(frozen=True)
class Shape:
    """One family's check: a small ref, an odd `(h, w)` input, whether batch 2 is checked, the relative tolerance.

    `options`: call options on top of the bench inputs (a detector's threshold, so random pixels give detections);
    `load`: options of the model's load (a card option such as a fusion voxel size);
    `mean`: output-name prefixes compared by the mean error instead of the max (a discrete choice, such as a kNN
    neighbour set, flips on float noise for a few elements of an otherwise equal output).
    """

    ref: str
    size: tuple[int, int]
    batch: bool = True
    tol: float = 5e-3
    views: int = 2
    options: tuple[tuple[str, Any], ...] = ()
    load: tuple[tuple[str, Any], ...] = ()
    mean: tuple[str, ...] = ()


LABELS = 1e-3  # integer outputs (label maps): at most this share of elements may differ (ties at a boundary)

SHAPES = [
    Shape("depth-anything-v2-s", (251, 333)),
    Shape("prompt-depth-anything-s", (251, 333)),
    Shape("lingbot-depth", (251, 333)),
    Shape("lingbot-depth-dc", (251, 333)),
    Shape("any2full-s", (251, 333)),
    Shape("omni-dc", (251, 333)),
    Shape("unidepth-v2-vitl14", (251, 333)),
    Shape("pointdit-b-512", (251, 333)),
    Shape("midas-dpt-beit-large-512", (251, 333)),
    Shape("marigold-depth-v1-1", (251, 333)),
    Shape("marigold-normals-lcm-v0-1", (251, 333)),
    Shape("lotus-normal-g-v1-1", (251, 333)),
    Shape("lotus-normal-d-v1-1", (251, 333)),
    Shape("depthfm-v1", (251, 333)),
    Shape("stablenormal-turbo", (251, 333)),
    Shape("zoedepth-nk", (251, 333)),
    Shape("metric3d-vit-large", (251, 333)),
    Shape("video-depth-anything-s", (251, 333), batch=False),  # a video model: a batch is warned about, not a clip
    Shape("dinov2-vits14-reg", (227, 301)),
    Shape("crestereo-eth3d", (243, 325), tol=2e-2),
    Shape("c-fast-foundationstereo", (243, 325), tol=2e-2),
    Shape("fast-foundationstereo", (243, 325), tol=2e-2),
    Shape("las2-s", (243, 325), tol=2e-2),
    Shape("nmrf-sceneflow", (243, 325), tol=2e-2),
    Shape("mocha-v1-sceneflow", (243, 325), tol=2e-2),
    Shape("mocha-v2-sceneflow", (243, 325), tol=2e-2),
    Shape("bridgedepth-sf", (243, 325), tol=2e-2),
    Shape("bridgedepth-rvc-pretrain", (243, 325), tol=2e-2),
    Shape("waft-stereo-s", (243, 325), tol=2e-2),
    Shape("rife-4.25", (247, 331)),
    Shape("ema-vfi-small", (245, 339)),
    Shape("film", (243, 331)),
    Shape("gimm-vfi-r", (245, 339), tol=2e-2),
    Shape("depth-pro", (251, 333)),
    Shape("anycalib-pinhole", (251, 333)),
    Shape("geocalib-pinhole", (251, 333), tol=5e-2),  # the LM fit amplifies the fp16 field differences
    Shape("totalsegmentator-total", (61, 75), batch=False),
    Shape("nnfoundation-cnn", (61, 75), batch=False),  # an encoder of one volume: no batch axis
    Shape("nnfoundation-vit", (61, 75), batch=False),
    Shape("hed", (251, 333)),
    # raw soft edges: safe_step quantises them, so one pixel on a threshold would differ by a whole level
    Shape("teed", (251, 333), load=(("safe_steps", 0),)),
    Shape("pidinet", (251, 333)),
    Shape("mlsd", (251, 333), batch=False),  # the mirrored bench image has no detections: an empty reference
    Shape("lineart-anime", (251, 333)),
    Shape("big-lama", (251, 333)),
    Shape("gfpgan-v1.4", (512, 512)),  # only the aligned 512 crop is accepted: no odd size, batch 2 only
    Shape("codeformer", (512, 512)),  # likewise
    Shape("megaloc", (251, 333)),  # likewise
    Shape("boq-dinov2", (251, 333)),  # resized to the network size first: the image size only changes the resize
    Shape("parseq", (61, 173), batch=False),  # a recogniser of one crop: no batch axis
    Shape("waft-a1", (237, 331), tol=2e-2),
    Shape("flowformer-small-things", (237, 331), tol=2e-2),
    Shape("megaflow", (237, 331), tol=2e-2),
    Shape("grounding-dino-tiny", (251, 333), batch=False, options=(("score_threshold", 0.05),)),
    Shape("romav1", (237, 331), tol=3e-2),  # argmax flips on noise pixels: a few certainty values differ
    Shape("clipseg", (251, 333), batch=False, options=(("text", "a pattern"),)),  # a text prompt call takes one image
    Shape("insid3-vitl16", (251, 333), batch=False),  # in-context: one target image, the references are the options
    Shape("inspyrenet-fast", (251, 333)),
    Shape("matanyone", (251, 333)),  # a one-frame video per image (the mask is a bench input)
    Shape("nninteractive", (61, 75), batch=False),  # a volume [61, 75, 75] and a centre point: one session, no batch
    # no batch axis: the views are the batch (an odd count), resized to 30 x 43 patches
    Shape("pi3", (237, 331), batch=False, views=3),
    # three views at an odd size (resized to 240 x 328 for the stride-2 stages, outputs back to 237 x 331)
    Shape("patchmatchnet", (237, 331), batch=False, views=3),
    Shape("tapir", (251, 333), batch=False, tol=2e-2),  # one video per call; the tracks amplify float noise
    Shape("bootstapir", (251, 333), batch=False, tol=2e-2),
    Shape("vggt-1b", (237, 331), batch=False, views=3),
    Shape("vggt-omega-1b-512", (237, 331), batch=False, views=3),
    Shape("loopmap", (237, 331), batch=False, views=3),
    Shape("mapanything-apache", (237, 331), batch=False, views=3),
    # five views: the head runs on more than one group of four, and a reference view is chosen
    Shape("da3-small-multiview", (237, 331), batch=False, views=5, tol=2e-2),
    Shape("mvsplat-re10k", (237, 331), batch=False, views=3),  # resized to the 16-multiple network size, outputs back
    # scale_frames 2 and window 1: the odd count of 5 views streams (a ring of one frame, evictions)
    Shape("lingbot-map", (237, 331), batch=False, views=5, load=(("scale_frames", 2), ("window", 1))),
    # voxel_size 0: one Gaussian per pixel (the voxel fusion's count can differ by a boundary point between two arms)
    Shape("anysplat", (237, 331), batch=False, views=3, load=(("voxel_size", 0.0),)),
    # four views at an odd size (network size 240 x 336): more than 3 views, so each matches its 2 nearest cameras
    Shape("depthsplat-small-re10k", (237, 331), batch=False, views=4),
    # three views at an odd size (network size 464 x 640 for the 640 long side, outputs back to 237 x 331); the
    # heuristic depth range and a refinement pass (the lazy quantiles) run in both arms. tol 1e-2: the random bench
    # image's sky probabilities are all near 0 (largest 0.026), so the relative scale is tiny (absolute diff 1.6e-4)
    Shape("mvsanywhere", (237, 331), batch=False, views=3, tol=1e-2),
    # two views (one source) at a tiny odd size (the 16-multiple floor of the network size)
    Shape("mvsanywhere", (61, 83), batch=False, views=2, tol=1e-2),
    # five views, long side 160 and two refinement passes (a different count of sources and steps than the bench)
    Shape(
        "mvsanywhere", (200, 301), batch=False, views=5, tol=1e-2, load=(("long_side", 160), ("refinement_steps", 2))
    ),
    # ReSplat: depth and confidence agree to float noise, but the Gaussians go through exact kNN point transformers
    # whose neighbour sets flip on float noise (a 1e-6 perturbation of the points already moves the torch network's
    # largest element by 30 %, its mean by 1e-3): they are compared by the mean error (`mean`), the rest by the max.
    # Four views at an odd size (network size 224 x 320): more than 3 views, so each matches its 2 nearest cameras.
    Shape("resplat-small-dl3dv", (237, 331), batch=False, views=4, tol=2e-2, mean=("gaussians",)),
    # two views at a tiny odd size, no refinement (the initial Gaussians and depth)
    Shape("resplat-small-dl3dv", (61, 83), batch=False, views=2, tol=2e-2, mean=("gaussians",), load=(("iters", 0),)),
    # three views, one refinement iteration; 4 Gaussians per latent pixel, a 1/4 cost volume
    Shape("resplat-base-re10k", (237, 331), batch=False, views=3, tol=2e-2, mean=("gaussians",), load=(("iters", 1),)),
    # five views at long side 448 (an f3 width of 112 > 96: 4 x 4 windows) and two refinement iterations
    Shape(
        "resplat-base-re10k",
        (200, 301),
        batch=False,
        views=5,
        tol=2e-2,
        mean=("gaussians",),
        load=(("long_side", 448),),
    ),
    Shape("locotrack-b", (251, 333), batch=False, tol=2e-2),  # one video per call; the tracks amplify float noise
    Shape("locotrack-s", (251, 333), batch=False, tol=2e-2),
    Shape("tapnext", (251, 333), batch=False, tol=2e-2),  # one video per call; the tracks amplify float noise
    Shape("tapnext-pp", (251, 333), batch=False, tol=2e-2),
    Shape("track-on2", (251, 333), batch=False, tol=2e-2),  # one video per call; the tracks amplify float noise
    Shape("track-on-r", (251, 333), batch=False, tol=2e-2),
    Shape("alltracker", (251, 333), batch=False, tol=2e-2),  # one video per call; the tracks amplify float noise
    Shape("alltracker-tiny", (251, 333), batch=False, tol=2e-2),
    # one video per call; the tracks amplify float noise
    Shape("cotracker3-offline", (251, 333), batch=False, tol=2e-2),
    Shape("cotracker3-online", (251, 333), batch=False, tol=2e-2),
    Shape("mobile-sam", (251, 333), tol=2e-3),  # the bench call: one centre point (other prompts: test_mlx_sam_heads)
    Shape("sam-vit-b", (251, 333), tol=2e-3),
    Shape("sam-hq-vit-b", (251, 333), tol=2e-3),
    Shape("florence-2-base", (251, 333)),  # the generated token ids (a caption of the random bench image)
]


def _flat(tree: Any, prefix: str = "") -> dict[str, np.ndarray]:
    import torch  # noqa: PLC0415

    if isinstance(tree, torch.Tensor):
        tree = (tree.float() if tree.is_floating_point() else tree).detach().cpu().numpy()  # bfloat16: no numpy
    if isinstance(tree, np.ndarray) and tree.dtype != object:
        return {prefix or "out": tree if tree.dtype.kind in "iub" else tree.astype(np.float32)}
    if hasattr(tree, "__dataclass_fields__"):
        tree = {k: getattr(tree, k) for k in tree.__dataclass_fields__}
    if isinstance(tree, (list, tuple)):
        tree = dict(enumerate(tree))
    out: dict[str, np.ndarray] = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            out |= _flat(v, f"{prefix}.{k}" if prefix else str(k))
    return out


def _batch2(x: Any) -> Any:
    """A batch-1 image tensor as the batch of it and its up-down mirror; anything else unchanged."""
    import torch  # noqa: PLC0415

    if isinstance(x, torch.Tensor) and x.ndim >= 3 and x.shape[0] == 1:
        return torch.cat([x, x.flip(-2)])
    return x


def _calls(model: Any, inputs: tuple, *, batch: bool) -> list[dict[str, np.ndarray] | None]:
    """The flattened outputs at batch 1, and at batch 2 when `batch` (else None)."""
    import torch  # noqa: PLC0415

    args, kw = inputs
    with torch.inference_mode():
        one = _flat(model(*args, **kw))
        two = _flat(model(*[_batch2(a) for a in args], **{k: _batch2(v) for k, v in kw.items()})) if batch else None
    return [one, two]


def _check(
    got: dict[str, np.ndarray], want: dict[str, np.ndarray], tol: float, what: str, mean: tuple[str, ...] = ()
) -> list[str]:
    bad = []
    for k, w in want.items():
        g = got.get(k)
        if g is None or g.shape != w.shape:
            bad.append(f"{what} {k}: shape {None if g is None else g.shape} vs {w.shape}")
            continue
        if not w.size:  # nothing compared: an empty output checks nothing (a detector without detections)
            bad.append(f"{what} {k}: empty")
            continue
        if w.dtype.kind in "iub":  # labels or masks: the share of elements that differ
            share = float(np.mean(g != w))
            if not share <= LABELS:
                bad.append(f"{what} {k}: {share:.2e} of the elements differ (tol {LABELS:g})")
            continue
        if k.startswith(mean):
            rel = float(np.mean(np.abs(g.astype(np.float64) - w))) / max(float(np.mean(np.abs(w))), 1e-12)
            if not rel <= tol:
                bad.append(f"{what} {k}: mean |diff| {rel:.2e} of the reference's mean magnitude (tol {tol:g})")
            continue
        rel = float(np.max(np.abs(g.astype(np.float64) - w))) / max(float(np.max(np.abs(w))), 1e-12)
        if not rel <= tol:
            bad.append(f"{what} {k}: max |diff| {rel:.2e} of the reference's largest magnitude (tol {tol:g})")
    return bad


@pytest.mark.filterwarnings("ignore:.*was called without intrinsics")  # the bench input has none; same camera both arms
@pytest.mark.parametrize("case", SHAPES, ids=lambda c: c.ref)
def test_hand_matches_reference_at_odd_size_and_batch_2(case: Shape, monkeypatch: pytest.MonkeyPatch) -> None:
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    from fastforks._core import registry  # noqa: PLC0415
    from fastforks._core.bench import BenchSize, bench_inputs  # noqa: PLC0415

    card, _ = registry.resolve_any(case.ref)
    task = importlib.import_module(f"fastforks.{card.task}")
    graph = "portable_mlx" in getattr(registry.import_model(card), "GRAPH_RUNNERS", {})
    monkeypatch.setenv("FASTFORKS_MLX_GRAPH", "0")
    model = task.load(case.ref, mode="portable", device="mlx", dtype="float32", **dict(case.load))
    args, kw = bench_inputs(model, BenchSize(*case.size, case.views))
    inputs = (args, kw | dict(case.options))
    hand = _calls(model, inputs, batch=case.batch)
    del model
    gc.collect()
    if graph:
        monkeypatch.setenv("FASTFORKS_MLX_GRAPH", "1")
        ref = task.load(case.ref, mode="portable", device="mlx", dtype="float32", **dict(case.load))
    else:
        ref = task.load(case.ref, mode="portable", device="cpu", dtype="float32", **dict(case.load))
    want = _calls(ref, inputs, batch=case.batch)
    name = "graph" if graph else "torch cpu"
    h, w = case.size
    bad = _check(hand[0], want[0] or {}, case.tol, f"vs {name} {h}x{w}:", case.mean)
    if hand[1] is not None:
        bad += _check(hand[1], want[1] or {}, case.tol, f"vs {name} {h}x{w} batch 2:", case.mean)
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize(
    ("ref", "frames"),
    [("cotracker3-offline", 11), ("cotracker3-online", 21), ("cotracker3-online", 33), ("cotracker3-online", 5)],
)
def test_cotracker_windows_match_graph(ref: str, frames: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """The bench video is one window with queries on frame 0: here the online loop runs several windows (the last one
    padded, or a clip shorter than a window) with queries entering on different frames, the offline pass has queries
    on its first, middle and last frame, at an odd size, against the graph arm in float32 (tracks from each query's
    frame on: before it an online track holds nothing meaningful)."""
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    import torch  # noqa: PLC0415

    from fastforks import tracking  # noqa: PLC0415
    from fastforks.tracking._api import synthetic_video  # noqa: PLC0415

    h, w = 251, 333
    video = synthetic_video(frames, h, w, torch.device("cpu"))
    qt = sorted({0, 3, frames // 2, frames - 4, frames - 1} & set(range(frames)) | {0})
    gx = torch.linspace(20, w - 20, 4)
    gy = torch.linspace(20, h - 20, 3)
    xy = torch.stack(torch.meshgrid(gx, gy, indexing="xy"), -1).reshape(-1, 2)
    queries = torch.cat(
        [torch.tensor(qt, dtype=torch.float32).repeat_interleave(len(xy))[:, None], xy.repeat(len(qt), 1)], 1
    )
    results = []
    for graph in ("0", "1"):
        monkeypatch.setenv("FASTFORKS_MLX_GRAPH", graph)
        model = tracking.load(ref, mode="portable", device="mlx", dtype="float32")
        results.append(model(video, queries))
        del model
        gc.collect()
    hand, want = results
    frame = torch.arange(frames)[:, None] >= queries[None, :, 0].long()  # [T, Q]
    for name in ("tracks", "visibility"):
        a, b = np.asarray(getattr(hand, name)), np.asarray(getattr(want, name))
        keep = frame.numpy()
        d = np.abs(a - b)[keep]
        scale = max(float(np.max(np.abs(b[keep]))), 1e-12)
        assert float(np.max(d)) <= 2e-2 * scale, f"{name}: max |diff| {np.max(d) / scale:.2e} of {scale:g}"


@pytest.mark.parametrize("ref", ["dedode-v2-b", "dedode-v2-g"])
def test_dedode_networks_match_graph_at_odd_size(ref: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """DeDoDe's matches are a top-k over a noise-flat score map on the bench inputs (near-ties swap with the last
    float bit), so the hand networks are compared directly: the detector logits and the descriptions at keypoints on an
    image of a size the network was not tuned for, against the graph arm, in float32."""
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    import torch  # noqa: PLC0415

    from fastforks import matching  # noqa: PLC0415
    from fastforks._core.mlx import to_mx, to_torch  # noqa: PLC0415
    from fastforks.matching.models.dedode.model import describe_keypoints  # noqa: PLC0415

    monkeypatch.setenv("FASTFORKS_MLX_GRAPH", "0")
    hand = matching.load(ref, mode="portable", device="mlx", dtype="float32")._runner
    monkeypatch.setenv("FASTFORKS_MLX_GRAPH", "1")
    graph = matching.load(ref, mode="portable", device="mlx", dtype="float32")._runner
    torch.manual_seed(0)
    x = torch.rand(1, 3, 252, 336)
    xm = to_mx(x).transpose(0, 2, 3, 1)
    got, want = to_torch(hand.detector(xm)).float(), graph.net.detector(x).float().reshape(252, 336)
    assert float((got - want).abs().max()) <= 2e-3 * float(want.abs().max())
    kp = torch.rand(64, 2) * 1.8 - 0.9
    got = to_torch(hand.descriptor(xm, to_mx(kp))).float()
    want = describe_keypoints(graph.net.descriptor(x), kp)
    assert float((got - want).abs().max()) <= 2e-2 * float(want.abs().max())


@pytest.mark.parametrize("ref", ["ppocrv5-mobile", "ppocrv5-server"])
def test_ppocrv5_networks_match_torch_at_odd_size_and_batch_2(ref: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The pipeline's boxes and texts are empty on the bench inputs, so the hand networks are compared directly against
    the PyTorch ones on the CPU in float32: the detector map at a size that is not square (batch 2) and the recogniser
    on crops of an odd width (batch 2)."""
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    import torch  # noqa: PLC0415

    from fastforks import ocr  # noqa: PLC0415
    from fastforks._core.mlx import to_mx, to_torch  # noqa: PLC0415

    monkeypatch.setenv("FASTFORKS_MLX_GRAPH", "0")
    hand = ocr.load(ref, mode="portable", device="mlx", dtype="float32")._runner
    ref_runner = ocr.load(ref, mode="portable", device="cpu", dtype="float32")._runner
    torch.manual_seed(0)
    det = torch.randn(2, 3, 224, 352)
    got = to_torch(hand.det(to_mx(det.permute(0, 2, 3, 1).contiguous()))).float()
    with torch.inference_mode():
        want = ref_runner.det(det).float()
    assert got.shape == want.shape
    assert float((got - want).abs().max()) <= 5e-3 * float(want.abs().max())
    rec = torch.randn(2, 3, 48, 173)
    got = to_torch(hand.rec(to_mx(rec.permute(0, 2, 3, 1).contiguous()))).float()
    with torch.inference_mode():
        want = ref_runner.rec(rec).float()
    assert got.shape == want.shape
    assert float((got - want).abs().max()) <= 5e-3 * float(want.abs().max())
