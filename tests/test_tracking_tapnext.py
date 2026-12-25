"""Tracking: the query checks, the video checks and the bench inputs (no weights).

Also the TAPNext kernels per-frame CUDA graphs against the eager runner (GPU, weights).
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from fastforks import tracking
from fastforks._core.checkpoint import load_state_dict
from fastforks._core.errors import InputError, WeightsError
from fastforks.kernels import tapnext_state
from fastforks.tracking._api import TrackingModel, _queries, grid_queries, synthetic_video
from fastforks.tracking.models.tapnext import model
from fastforks.tracking.models.tapnext.net.tapnext import RGLRU


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
def test_queries_on_mps_keep_their_values() -> None:
    """MPS queries reach the CPU unchanged (`.to("cpu", torch.float64)` from MPS gave wrong values in torch 2.14)."""
    q = grid_queries(480, 854, 16, torch.device("mps"))
    np.testing.assert_array_equal(_queries(q, 24)[0], q.cpu().numpy())


def test_queries_shapes_and_frame_indices() -> None:
    q, single = _queries([[0, 1.5, 2.0], [3, 4, 5]], 4)
    assert not single
    assert q.dtype == np.float32
    assert q.shape == (2, 3)
    q, single = _queries(np.array([2, 1.0, 1.0]), 4)
    assert single
    assert q.shape == (1, 3)
    for bad, match in (
        ([[0, 1]], r"\[Q, 3\]"),
        (np.zeros((0, 3)), r"\[Q, 3\]"),
        ([[0.5, 1, 1]], "integers"),
        ([[4, 1, 1]], "integers"),
        ([[-1, 1, 1]], "integers"),
        ([[0, float("nan"), 1]], "non-finite"),
        (torch.ones(1, 3, dtype=torch.complex64), "real"),
        ([["a", 1, 1]], "numeric"),
    ):
        with pytest.raises(InputError, match=match):
            _queries(bad, 4)


def _model() -> TrackingModel:
    """A `TrackingModel` without weights: size checks pass, the runner returns frame 1 (checking its size)."""
    m = object.__new__(TrackingModel)
    m.device = torch.device("cpu")
    m._check_size = lambda _: None
    m._session = lambda **_kwargs: torch.no_grad()
    m._runner = SimpleNamespace()
    return m


def test_video_checks() -> None:
    m = _model()
    for bad, match in (("clip.mp4", "folder of frames"), ([], "no frames"), (3, "sequence")):
        with pytest.raises(InputError, match=match):
            m(bad, [[0, 1, 1]])
    m._runner = lambda frame, *_: frame(1)
    with pytest.raises(InputError, match="one size"):
        m([np.zeros((8, 8, 3), np.uint8), np.zeros((8, 9, 3), np.uint8)], [[0, 1, 1]])
    with pytest.raises(InputError, match="one image per frame"):
        m._frame([np.zeros((2, 8, 8, 3), np.uint8)], 0)


def test_bench_inputs_move_and_grid() -> None:
    v = synthetic_video(3, 16, 20, torch.device("cpu"))
    assert v.shape == (3, 3, 16, 20)
    torch.testing.assert_close(v[1, :, :, :-2], v[0, :, :, 2:])  # moves left by 2 px per frame
    g = grid_queries(16, 20, 4, torch.device("cpu"))
    assert g.shape == (16, 3)
    assert (g[:, 0] == 0).all()
    assert (g[:, 1].min(), g[:, 1].max(), g[:, 2].min(), g[:, 2].max()) == (2.0, 17.0, 1.5, 13.5)


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.parametrize("ref", ["tapnext@1", "tapnext-pp@1"])
@pytest.mark.usefixtures("graph_lifecycle")
def test_tapnext_kernels_frame_graphs_match_eager(ref: str) -> None:
    """The graphed frame steps: bit-equal to eager across videos and query counts; release frees them."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    try:
        graphed = tracking.load(ref, mode="kernels", device="cuda")
        eager = tracking.load(ref, mode="kernels", device="cuda", cuda_graphs=False)
    except WeightsError as e:
        pytest.skip(f"tapnext weights not available: {e}")
    assert eager._runner.steps is None
    gen = torch.Generator("cuda").manual_seed(0)
    a, b = (torch.rand(5, 3, 120, 160, device="cuda", generator=gen) for _ in range(2))
    few = grid_queries(120, 160, 2, torch.device("cuda"))
    many = torch.cat([few, few + torch.tensor([1.0, 3.0, 2.0], device="cuda")])
    for video, queries in ((a, few), (a, few), (b, few), (a, many), (b, many), (b, few)):
        got, want = graphed(video, queries), eager(video, queries)
        torch.testing.assert_close(got.tracks, want.tracks, rtol=0, atol=0)
        torch.testing.assert_close(got.visibility, want.visibility, rtol=0, atol=0)
    steps = graphed._runner.steps
    assert steps is not None
    assert len(steps.graphs) == 2, f"want one recurrent graph per query count (failed: {list(steps._failed)})"
    graphed.release_graphs()
    assert not steps.graphs


@pytest.mark.gpu
def test_tapnext_half_history_preserves_float_convolution() -> None:
    """Eager and ring histories retain the original Float32 convolution across ring rotations."""
    gen = torch.Generator("cuda").manual_seed(19)
    history = torch.randn(3, 13, 64, device="cuda", dtype=torch.float16, generator=gen)
    weights = torch.randn(4, 64, device="cuda", generator=gen)
    bias = torch.randn(64, device="cuda", generator=gen)
    ring = history.clone()
    chronological = history
    for step in range(6):
        x = torch.randn(1, 13, 64, device="cuda", dtype=torch.float16, generator=gen)
        order = torch.tensor([(step + j) % 3 for j in range(3)], device="cuda")
        frames = torch.cat((chronological, x))
        want = bias + sum(weights[j] * frames[j : j + 1].float() for j in range(4))
        value, chronological = tapnext_state.history_eager(x, weights, bias, chronological)
        rotated = tapnext_state.history_update(x, weights, bias, order, ring)
        torch.testing.assert_close(value, want, rtol=0, atol=0)
        torch.testing.assert_close(rotated, want, rtol=0, atol=0)
        torch.testing.assert_close(chronological, frames[1:], rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [0, 1, 13, 130])
@pytest.mark.parametrize("start", ["none", "first", "later"])
def test_tapnext_state_step_matches_the_module(rows: int, start: str) -> None:
    """The kernel's step, both gates included, against `RGLRU` in float32."""
    torch.manual_seed(rows)
    cell = RGLRU(192, 3).cuda()
    for p in cell.parameters():
        torch.nn.init.normal_(p, std=0.3)
    y, x = torch.randn(2, 1, rows, 192, device="cuda").half()
    h = None if start == "none" else torch.randn(rows, 192, device="cuda") * (start == "later")
    first = None if start == "none" else torch.tensor([start == "first"], device="cuda")
    pair = cell.input_gate, cell.a_gate
    gates = torch.cat([g.w for g in pair], 2).mT.half().contiguous(), torch.cat([g.b for g in pair], 1)
    with torch.inference_mode():
        ys, want = cell(x.float(), h, first)
        for inplace in (False, True):
            args = y, x.float(), gates, torch.nn.functional.softplus(cell.a_param), first, h
            out, state = tapnext_state.recurrent_update(*args, inplace=inplace)
            assert (state is h) == (inplace and h is not None)
            torch.testing.assert_close(state, want, rtol=0, atol=2e-3)
            torch.testing.assert_close(out.float(), ys * y.float(), rtol=0, atol=4e-3)


def test_bootstapnext_hash_named_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "cached"
    ctx = SimpleNamespace(
        variant=SimpleNamespace(ref="tapnext@1", weights=[SimpleNamespace(name="bootstapnext_ckpt.npz")]),
        device=torch.device("cuda"),
        user_weights=None,
        user_state=None,
        weights=lambda: [path],
        state_dict=lambda **kw: load_state_dict(path, **kw),
    )
    table = torch.ones(1, 4, 2)
    with path.open("wb") as file:
        np.savez(file, kernel=np.eye(2, dtype=np.float32))
    monkeypatch.setattr(model, "from_jax", lambda state: {"lin_proj.weight": state["kernel"].clone()})
    original = model.load_weights(ctx)  # ty: ignore[invalid-argument-type]
    assert torch.equal(original["lin_proj.weight"], torch.eye(2))
    save_file({"lin_proj.weight": torch.eye(2).half()}, path)
    converted = model.load_weights(ctx, query_table=table)  # ty: ignore[invalid-argument-type]
    assert converted["query_pos_embed"] is table
    assert converted["lin_proj.weight"].dtype == torch.float16
    assert torch.equal(converted["lin_proj.weight"], original["lin_proj.weight"])
