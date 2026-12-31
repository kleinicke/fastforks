"""`flash_hacc.Flash64`, the attention of every family with 64-wide heads: fp16 overflow falls back to fp32 scores.

CPU: the guard logic on a fake kernel (`Flash64._run` patched): a single launch, and a model call (`kernels.checked`,
the kernels runners' entry points) that reruns after a non-finite launch. GPU: q k^T beyond the fp16 range, where fp16
scores give NaN and `Flash64()` returns the fp32 result; every family with a `Flash64`, through its public call with
the fp16 scores forced to overflow. Source: no family launches the kernels itself.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from fastforks._core import kernels, registry
from fastforks._core.errors import WeightsError
from fastforks._core.model import _kernels_entry_points
from fastforks._core.runner import Runner
from fastforks.kernels import flash_hacc
from fastforks.kernels.flash_hacc import Flash64
from test_golden import API, SMALLEST, TASK, _check, forward, golden, gpu_errors, options, outputs

SRC = Path(__file__).parents[1] / "src" / "fastforks"
FP16, FP32 = "fp16", "fp32"


@pytest.fixture
def fake(monkeypatch):
    """`_run` returns NaN for the scores in `fake.bad`, else 1 with fp16 scores and 2 with fp32; records the runs."""

    class Fake:
        bad: set[str] = set()  # noqa: RUF012 - set per test
        runs: list[str] = []  # noqa: RUF012

    def run(q, k, v, scale, *, fp16_scores):
        Fake.runs.append(scores := FP16 if fp16_scores else FP32)
        return torch.full_like(q, float("nan") if scores in Fake.bad else int(scores == FP32) + 1)

    monkeypatch.setattr(Flash64, "_run", staticmethod(run))
    monkeypatch.setattr(flash_hacc, "half_rate_fp32_acc", lambda _device: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return Fake


def _call(attn):
    q = torch.zeros(1, 4, 2, 64)
    return attn(q, q, q, 0.125)


def _scores(attn):
    return FP16 if attn.fp16_scores else FP32


def test_finite_output_runs_once(fake):
    attn = Flash64(probe=2)
    assert _call(attn).eq(1).all()
    assert fake.runs == [FP16]
    assert attn.fp16_scores
    assert attn.probe == 1


def test_overflow_falls_back_and_pins(fake):
    fake.bad = {FP16}
    attn = Flash64()
    assert _call(attn).eq(2).all()
    assert not attn.fp16_scores
    fake.runs.clear()
    _call(attn)
    assert fake.runs == [FP32]  # pinned: no retry of the overflowing scores


def test_nan_inputs_keep_the_scores(fake):
    fake.bad = {FP16, FP32}
    attn = Flash64()
    assert _call(attn).isnan().all()
    assert fake.runs == [FP16, FP32]
    assert attn.fp16_scores


def test_a_check_that_raises_on_the_overflow_does_not_stop_the_rerun(fake):
    """LoopMap validates its poses inside the call: the error counts only if no launcher has a wider variant left."""

    def call(attn):
        if not (out := _call(attn)).isfinite().all():
            msg = "invalid poses"
            raise ValueError(msg)
        return out

    fake.bad = {FP16}
    assert kernels.checked(call, attn := Flash64()).eq(2).all()
    assert not attn.fp16_scores
    fake.bad = {FP16, FP32}
    with pytest.raises(ValueError, match="invalid poses"):
        kernels.checked(call, attn := Flash64())
    assert attn.fp16_scores


def test_no_checks_after_probe_or_during_capture(fake, monkeypatch):
    fake.bad = {FP16}
    attn = Flash64(probe=0)
    assert _call(attn).isnan().all()  # unchecked: no sync, no extra launch
    assert fake.runs == [FP16]
    attn = Flash64()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    fake.runs.clear()
    _call(attn)
    assert fake.runs == [FP16]
    assert attn.probe == flash_hacc.FLASH_PROBE


def test_fp32_scores_are_never_checked(fake, monkeypatch):
    """Asked for, or on a GPU whose fp32 products run at the full rate: one launch, no sync, NaN passes through."""
    fake.bad = {FP16, FP32}
    assert _call(Flash64(fp16_scores=False)).isnan().all()
    monkeypatch.setattr(flash_hacc, "half_rate_fp32_acc", lambda _device: False)
    attn = Flash64()
    assert _call(attn).isnan().all()
    assert fake.runs == [FP32, FP32]
    assert attn.probe == flash_hacc.FLASH_PROBE


class _TwoAttentions(Runner):
    """A model call with two `Flash64` launchers, the second fed by the first (its NaN propagates)."""

    def __init__(self) -> None:
        super().__init__(None)  # no card needed
        self.a, self.b, self.calls = Flash64(), Flash64(), 0

    def __call__(self, q: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        o = self.a(q, q, q, 0.125)
        return self.b(o, o, o, 0.125) + o


def test_model_call_reruns_after_the_first_bad_launch(fake, monkeypatch):
    """One sync per run; only the first non-finite launcher widens (the second saw its NaN); the call reruns."""

    def run(q, k, v, scale, *, fp16_scores):  # overflows on the first launcher's input (zeros); NaN propagates
        return torch.full_like(q, float("nan")) if q.isnan().any() or (fp16_scores and q.eq(0).all()) else q + 1

    monkeypatch.setattr(Flash64, "_run", staticmethod(run))
    syncs = []  # launches read per sync
    finite = kernels._Checks.finite
    monkeypatch.setattr(kernels._Checks, "finite", lambda self: syncs.append(len(self.launches)) or finite(self))
    model = _TwoAttentions()
    _kernels_entry_points(model)
    q = torch.zeros(1, 4, 2, 64)
    assert model(q).eq(3).all()
    assert (_scores(model.a), _scores(model.b), model.calls, syncs) == (FP32, FP16, 2, [2, 2])
    assert model.a.probe == flash_hacc.FLASH_PROBE - 1  # a new probe window for the fp32 scores
    assert model(q).eq(3).all()
    assert (model.calls, syncs) == (3, [2, 2, 2])
    assert not kernels.checking()


def test_model_call_with_nan_inputs_keeps_the_scores(fake):
    fake.bad = {FP16, FP32}
    run = _TwoAttentions()
    _kernels_entry_points(run)
    assert run(torch.zeros(1, 4, 2, 64)).isnan().all()
    assert (_scores(run.a), _scores(run.b), run.calls) == (FP16, FP16, 2)  # both non-finite
    assert run.a.probe == run.b.probe == flash_hacc.FLASH_PROBE - 1  # one run's launch counts, no new window


def test_overflow_cannot_break_downstream_indexing_before_retry(fake, monkeypatch):
    """A provisional NaN must not become an invalid index before the deferred check runs."""
    fake.bad = {FP16}
    attn = Flash64()

    def model():
        values = _call(attn)
        indices = values.to(torch.long)
        return torch.arange(3)[indices]

    result = kernels.checked(model)
    assert result.eq(2).all()
    assert fake.runs == [FP16, FP32]
    assert not attn.fp16_scores


class _Launchers(Runner):
    """A model call with `n` `Flash64` launchers, each launched `repeat` times."""

    def __init__(self, n: int, repeat: int) -> None:
        super().__init__(None)  # no card needed
        self.attns, self.repeat = [Flash64() for _ in range(n)], repeat

    def __call__(self, q: torch.Tensor) -> torch.Tensor:
        for a in self.attns:
            for _ in range(self.repeat):
                q = a(q, q, q, 0.125)
        return q


@pytest.mark.parametrize("slots", [kernels._SLOTS, 7])  # 7: the checks span several buffers
def test_reruns_do_not_use_up_the_other_launchers_probes(fake, monkeypatch, slots):
    """3 launchers x 40 launches, fp16 scores overflow: 3 reruns, yet each is checked until it has fp32 scores."""
    monkeypatch.setattr(kernels, "_SLOTS", slots)
    fake.bad = {FP16}
    run = _Launchers(3, 40)
    _kernels_entry_points(run)
    assert run(torch.zeros(1, 4, 2, 64)).isfinite().all()
    assert [(_scores(a), a.probe) for a in run.attns] == [(FP32, flash_hacc.FLASH_PROBE - 40)] * 3


def test_wide_blocks_where_they_halve_the_blocks_per_sm(monkeypatch):
    """The faster kernel of measured shapes: (SMs, fp32 products at half rate) of an RTX 5060 Ti and an L4."""
    for gpu, heads, nq, scores, wide in (
        ((36, True), 16, 1370, FP16, True),
        ((36, True), 12, 197, FP16, True),
        ((36, True), 12, 197, FP32, False),  # one wide block per SM
        ((36, True), 24, 197, FP16, False),  # 3 blocks against 2
        ((36, True), 512, 64, FP16, False),  # half-empty wide blocks: 1.4 times the time
        ((58, False), 12, 1024, FP32, True),
        ((58, False), 6, 197, FP32, False),
    ):
        monkeypatch.setattr(flash_hacc, "_gpu", lambda _, gpu=gpu: (gpu[0], False))
        monkeypatch.setattr(flash_hacc, "half_rate_fp32_acc", lambda _, gpu=gpu: gpu[1])
        assert flash_hacc._is_wide(torch.device("cuda"), heads, nq, fp16_scores=scores == FP16) == wide


@pytest.mark.gpu
@pytest.mark.usefixtures("desktop")
@pytest.mark.parametrize("fp16_scores", [True, False])
def test_both_block_sizes_are_as_accurate(fp16_scores, monkeypatch):
    """64 and 128 queries per block, on views of a packed qkv and query counts off both."""
    launched = []
    launch = flash_hacc._launch
    monkeypatch.setattr(flash_hacc, "_launch", lambda name, *a, **k: launched.append(name) or launch(name, *a, **k))
    monkeypatch.setattr(flash_hacc, "newer_tensor_cores", lambda _: False)
    gen = torch.Generator(device="cuda").manual_seed(7)
    q, k, v = torch.randn(2, 1153, 3, 6, 64, generator=gen, device="cuda", dtype=torch.float16).unbind(2)
    out = []
    for wide in (False, True):
        monkeypatch.setattr(flash_hacc, "_is_wide", lambda *_, wide=wide, **__: wide)
        out.append(Flash64._run(q, k, v, 0.125, fp16_scores=fp16_scores))
    s = "" if fp16_scores else "s"
    assert launched == [f"64{s}", f"64w{s}"]
    ref = F.scaled_dot_product_attention(*(t.double().transpose(1, 2) for t in (q, k, v))).transpose(1, 2)
    narrow, wide = (float((o.double() - ref).pow(2).mean().sqrt()) for o in out)
    assert narrow < 1e-4  # an fp16 step of the largest outputs is 1.2e-4
    assert abs(wide / narrow - 1) < 0.05


def test_no_family_launches_flash64_directly():
    """Every caller gets the guard: the kernel names appear in `kernels/flash_hacc` only."""
    own = SRC / "kernels" / "flash_hacc" / "__init__.py"
    bad = [
        str(p.relative_to(SRC))
        for p in SRC.rglob("*.py")
        if p != own and re.search(r"[\"']flash64", p.read_text(encoding="utf-8"))
    ]
    assert not bad, f"flash64 launched outside flash_hacc: {bad}"


@pytest.mark.usefixtures("desktop")
@pytest.mark.gpu
@pytest.mark.parametrize("wide", [True, False])
def test_overflowing_logits_give_the_fp32_result(wide, monkeypatch):
    """|q . k| ~ 1.6e5 (2.5x the fp16 range) from one outlier channel, as DINOv3 ViT-S / B."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    monkeypatch.setattr(flash_hacc, "_is_wide", lambda *_, **__: wide)
    monkeypatch.setattr(flash_hacc, "newer_tensor_cores", lambda _: False)
    monkeypatch.setattr(flash_hacc, "half_rate_fp32_acc", lambda _: True)
    g = torch.Generator().manual_seed(0)
    b, n, h, d = 1, 300, 2, 64
    q, k, v = (torch.randn(b, n, h, d, generator=g) for _ in range(3))
    q[..., 0], k[..., 0] = 400.0, 400.0
    q, k, v = (t.cuda().half() for t in (q, k, v))
    scale = d**-0.5
    raw = Flash64._run(q, k, v, scale, fp16_scores=True)
    assert not torch.isfinite(raw).all(), "the test input must overflow the fp16 scores"
    attn = Flash64()
    out = attn(q, k, v, scale)
    assert not attn.fp16_scores
    ref = F.scaled_dot_product_attention(*(t.float().transpose(1, 2) for t in (q, k, v)), scale=scale).transpose(1, 2)
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2 * ref.abs().max().item())


# errors of the rerun (`_check` allows 1.1 x these): one focal length 0.08 % off, the depth is closer than without it
_RERUN = {"depth-pro@1": {"intrinsics": (0.00055, 0.0025)}}


def _on_flash(ref: str) -> bool:
    card = API[TASK[ref]].model_card(ref)
    return "kernels" in card.modes and "flash_hacc" in card.kernel_libs


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.parametrize("ref", [r for r in SMALLEST if _on_flash(r)])
def test_forced_overflow_reruns_the_model_call(ref, monkeypatch):
    """Every family with a `Flash64`, public call: fp16-score outputs set to inf, so each ends at fp32 scores; the rerun
    call and the next one (pinned; a graph capture where the family has one) are within the golden's tolerances, the
    wider one of portable and kernels: a kernels limit may be measured on the fp16 scores alone."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    want = golden(ref)
    real, call = Flash64._run, Flash64.__call__
    attns: set[Flash64] = set()

    def run(q, k, v, scale, *, fp16_scores):
        o = real(q, k, v, scale, fp16_scores=fp16_scores)
        return o.fill_(float("inf")) if fp16_scores else o

    def spy(self, *a):
        attns.add(self)
        return call(self, *a)

    card, variant = registry.resolve(TASK[ref], ref)
    try:
        registry.weights(card, variant, allow_download=False)
    except WeightsError as e:
        pytest.skip(f"weights of {ref} not available locally: {e}")
    model = API[TASK[ref]].load(ref, mode="kernels", device="cuda", **(options(ref, want) or {}))
    monkeypatch.setattr(flash_hacc, "half_rate_fp32_acc", lambda _: True)
    monkeypatch.setattr(Flash64, "_run", staticmethod(run))
    monkeypatch.setattr(Flash64, "__call__", spy)
    outs = outputs(ref, want)
    for i in (1, 2):
        got, _ = forward(model, ref, want)
        if not attns:
            pytest.skip(f"{ref}: no flash64 attention on this input")
        assert not any(a.fp16_scores for a in attns)
        portable = {k: (r[2] / 1.1, r[3] / 1.1) for k, r in gpu_errors(ref, "portable", outs, got)["rows"].items()}
        _check(ref, "kernels", outs, got, f"call {i}: ", portable | _RERUN.get(ref, {}))
