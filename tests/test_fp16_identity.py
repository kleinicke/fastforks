"""A card's float16 weights copy changes nothing: the float16 network built from it equals the one built from float32.

For every `fp16` copy a card serves, on CUDA and in each mode of the card: load the model once with the float32 file
only (cast on load, as always; the run of `test_golden.test_gpu` if that test runs first in the same process), then with
only the float16 copies available. For bundles also test each conversion on its own with the remaining originals.
Compare the digest of every tensor the runner holds (`tools/fp16_identity.py`, which also finds what a float32-only
tensor, a folded norm or a repacked kernel weight would change), then the golden call's outputs bit for bit. A model for
which this fails must not carry `fp16` (reconvert with `--keep`).
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import os
import shutil
import tomllib
import types
import urllib.request
import weakref
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch

import loaded_checks
import test_golden as tg
from convert_fp16 import convert, read, sha256
from fastforks._core import registry
from fastforks._core.errors import WeightsDownloadError
from fastforks._core.files import locate
from fastforks._core.registry import WEIGHTS_PATH_ENV as ENV
from fp16_identity import compare, compare_digests, final_tensors, materialize, original_weights

if TYPE_CHECKING:
    from fastforks._core.cards import FileSpec

REPOS = tomllib.loads((Path(__file__).parents[1] / "tools" / "fp16_repos.toml").read_text(encoding="utf-8"))
WIRED = sorted(
    (v.ref, card.family, task)
    for task in registry.TASKS
    for card, v in registry.cards(task).values()
    if any(s.fp16 for s in v.weights)
)


def test_the_loader_serves_the_float16_copy_only_to_float16_cuda_networks():
    """`Context.weights` asks for the copy when the dtype is float16 on CUDA, and never otherwise."""
    import inspect  # noqa: PLC0415

    from fastforks._core.runner import Context  # noqa: PLC0415

    src = inspect.getsource(Context.weights)
    assert 'half = self.dtype == "float16" and self.device.type == "cuda"' in src
    assert "half=half" in src


def test_some_card_is_wired():
    assert WIRED, "no card carries an fp16 copy: this file's GPU tests would pass without testing anything"


@pytest.fixture(scope="module")
def copies(tmp_path_factory):
    """`ref -> folder` for its float16 copies: both modes use them, the next model removes them (GBs)."""
    kept: dict[str, Path] = {}

    def folder(ref: str) -> Path:
        if ref not in kept:
            clear()
            kept[ref] = tmp_path_factory.mktemp("copies")
        return kept[ref]

    def clear() -> None:
        while kept:
            shutil.rmtree(kept.popitem()[1], ignore_errors=True)

    yield folder
    clear()


def _float16_file(spec: FileSpec, family: str, tmp: Path) -> Path:
    """The published float16 copy of `spec`: its header from the Hub and the tensors converted here, or a download.

    Made once in `tmp`.

    The SHA-256 of the card proves that this is the published file. A download of every copy is 80 GB per mode.
    """
    half = spec.fp16
    assert half is not None
    assert half.url is not None
    local = tmp / half.sha256
    if local.exists():
        return local
    with contextlib.suppress(WeightsDownloadError):
        return locate(half, group=family, env_var=ENV, allow_download=False)
    recipe = REPOS.get(half.url.split("/")[4], {})
    if "folded" not in recipe and spec.name.endswith(".safetensors"):
        source, made, draft = locate(spec, group=family, env_var=ENV), tmp / "converted", tmp / "draft"
        tables = recipe.get("cast_token_embeddings", False)
        convert(source, made, tuple(recipe.get("keep", ())), cast_token_embeddings=tables)
        with urllib.request.urlopen(half.url) as r:  # noqa: S310 - the card's https URL; closed after the header
            raw = r.read(8)
            raw += r.read(int.from_bytes(raw, "little"))
        ours, data = read(made)
        layout = {k: v["data_offsets"] for k, v in json.loads(raw[8:]).items() if k != "__metadata__"}
        with draft.open("wb") as f:
            f.write(raw)
            for k in sorted(layout, key=layout.__getitem__):
                f.write(data[slice(*ours[k]["data_offsets"])] if k in ours else b"")
        made.unlink()
        if sha256(draft) == half.sha256:
            return draft.rename(local)
    os.link(locate(half, group=family, env_var=ENV).resolve(), local)  # the download is in this test's own cache
    return local


def _loaded(ref: str, mode: str, want: dict) -> tuple[dict[str, tuple], dict[str, torch.Tensor]]:
    """The digests of the runner's tensors and the golden call's output maps of `ref` (CPU copies)."""
    m = tg.API[tg.TASK[ref]].load(ref, mode=mode, device="cuda", **tg.options(ref, want))
    try:
        calls, _ = tg.calls_of(m, ref, want, built=tg.gpu_built(ref, mode))
        materialize(m)
        return final_tensors(m, digest=True), loaded_checks.output_maps(calls)
    finally:
        del m
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["portable", "kernels"])
@pytest.mark.parametrize(("ref", "family", "task"), WIRED)
def test_float16_copy_is_bit_identical(ref, family, task, mode, tmp_path, monkeypatch, request, copies):  # noqa: PLR0913, PLR0917
    request.addfinalizer(lambda: shutil.rmtree(tmp_path, ignore_errors=True))  # copies + cache are up to GBs per case
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    card = tg.API[tg.TASK[ref]].model_card(ref)
    if mode not in card.modes:
        pytest.skip(f"{ref} has no {mode}")
    want = tg.golden(ref)
    original = loaded_checks.FirstRun.KEPT.pop((ref, mode), None)
    if original is None:
        with original_weights():
            original = _loaded(ref, mode, want)
    variant = next(v for _, v in registry.cards(task).values() if v.ref == ref)
    pins = [i for i, spec in enumerate(variant.weights) if spec.fp16 is not None]
    assert pins, f"{ref}: no converted checkpoint"
    # A user can have just the detector or just the recognizer in the local cache.
    groups = [pins]
    if len(pins) > 1:
        groups.extend([i] for i in pins)
    for j, indices in enumerate(groups):
        folder = tmp_path / str(j)
        folder.mkdir()
        expected = []
        for i, spec in enumerate(variant.weights):
            half = i in indices
            if half:
                assert not spec.name.endswith((".json", ".txt", ".yml", ".yaml")), spec.name
                assert spec.fp16 is not None
            dest = folder / (spec.fp16 if half else spec).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            source = _float16_file(spec, family, copies(ref)) if half else locate(spec, group=family, env_var=ENV)
            dest.symlink_to(source.resolve())
            expected.append(dest.name)
        with monkeypatch.context() as mp:
            mp.setenv(ENV, str(folder))
            mp.setenv("FASTFORKS_CACHE", str(folder / "empty-cache"))
            mp.delenv("FASTFORKS_READ_CACHES", raising=False)
            mp.setenv("HF_HUB_CACHE", str(folder / "empty-hub"))
            mp.setenv("TORCH_HOME", str(folder / "empty-torch"))
            mp.setenv("FASTFORKS_OFFLINE", "1")
            served = [p.name for p in registry.weights(card, variant, half=True, allow_download=False)]
            assert served == expected, f"{ref}: expected {expected}, served {served}"
            actual = _loaded(ref, mode, want)
        _assert_identical(ref, mode, original, actual)
        del actual


def _assert_identical(ref, mode, original, converted):
    a_tensors, a_out = original
    b_tensors, b_out = converted
    differ = compare_digests(a_tensors, b_tensors)
    assert not differ, f"{ref} {mode}: {len(differ)} tensors differ, e.g. {differ[:6]}"
    assert a_out.keys() == b_out.keys()
    for k, x in a_out.items():
        y = b_out[k]
        assert x.dtype == y.dtype
        assert x.shape == y.shape
        assert torch.equal(x.reshape(-1).view(torch.uint8), y.reshape(-1).view(torch.uint8)), (
            f"{ref} {mode}: output {k}"
        )


def test_tensor_digest_matches_contiguous_bytes():
    from types import SimpleNamespace  # noqa: PLC0415

    values = [torch.empty(0), torch.tensor(-0.0), torch.arange(24, dtype=torch.bfloat16).reshape(4, 6).T]
    for tensor in values:
        model = SimpleNamespace(_runner=SimpleNamespace(table=tensor))
        digest = final_tensors(model, digest=True)["runner.table"]
        raw = tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        assert digest == (str(tensor.dtype), tuple(tensor.shape), hashlib.sha256(raw).hexdigest())


def test_packed_weights_captured_by_wrapped_forwards():
    """Detect a changed projection even after the runner has discarded the original layer."""
    from functools import partial  # noqa: PLC0415
    from types import SimpleNamespace  # noqa: PLC0415

    def make_model(value):
        packed = torch.tensor([value])
        runner = SimpleNamespace()

        @torch.no_grad()
        def forward(x, bias, scale, *, offset):
            return runner, (x * packed + bias) * scale + offset

        runner.forward = partial(forward, bias=torch.zeros(1), scale=torch.ones(1), offset=torch.zeros(1))
        return SimpleNamespace(_runner=runner)

    before, after = (final_tensors(make_model(v), digest=True) for v in (1.0, 1.5))
    assert len(before) == 4
    assert [k.split(".")[-1] for k in before if before[k] != after[k]] == ["packed"]


def test_forward_defaults_and_empty_closure_cells():
    from types import SimpleNamespace  # noqa: PLC0415

    weight, bias = torch.ones(3), torch.zeros(3)
    unused = None

    def forward(x, w=weight, *, b=bias):
        return x * w + b if x is not None else unused

    (cell,) = forward.__closure__ or ()
    del cell.cell_contents
    model = SimpleNamespace(_runner=SimpleNamespace(forward=forward))
    tensors = final_tensors(model)
    assert len(tensors) == 2
    assert sorted(t.sum().item() for t in tensors.values()) == [0, 3]


def test_tensors_cached_per_module_have_the_same_names_in_two_loads():
    """A `WeakKeyDictionary` repr holds memory addresses: LingBot-Map's layer scales never matched."""

    def model() -> types.SimpleNamespace:
        layer = torch.nn.Identity()
        cache = weakref.WeakKeyDictionary({layer: torch.ones(2)})
        return types.SimpleNamespace(_runner=types.SimpleNamespace(layer=layer, cache=cache), checkpoint=None)

    a, b = model(), model()  # both alive: different addresses
    assert compare(final_tensors(a), final_tensors(b))["identical"]


def test_materialize_builds_lazy_runner_state_before_tensors_are_collected():
    """Autokeep / identity measure the tensors after `materialize`: state a runner builds on first use is included."""

    class Runner:
        def __init__(self):
            self.w = torch.ones(2)
            self.built = None

        def _tracker(self):
            self.built = torch.zeros(3)

    class Model:
        _runner = Runner()

    assert "runner.built" not in final_tensors(Model)
    materialize(Model)
    assert "runner.built" in final_tensors(Model)


def test_samurai_coarse_neck_is_checked_even_on_an_image_load():
    """The default SAM 2 Small runner rounds these tensors before the optional SAMURAI path is enabled."""
    from types import SimpleNamespace  # noqa: PLC0415

    from fp16_autokeep import map_path  # noqa: PLC0415

    state = {
        f"image_encoder.neck.convs.{i}.conv.{field}": torch.tensor([1.0001])
        for i in (0, 1)
        for field in ("weight", "bias")
    }

    class Context:
        variant = SimpleNamespace(ref="sam2.1-hiera-small@1")
        mode = "portable"

        def state_dict(self, *, key):
            return {"model": state}[key]

    model = SimpleNamespace(_runner=SimpleNamespace(ctx=Context()))
    before = final_tensors(model, digest=True)
    name = "image_encoder.neck.convs.0.conv.weight"
    state[name] = state[name].half().float()
    after = final_tensors(model, digest=True)
    changed = [key for key, value in before.items() if after[key] != value]
    assert changed == [f"checkpoint[{name!r}]"]
    assert map_path(changed[0], list(state)) == [name]


def test_cellpose_scores_do_not_depend_on_the_order_of_atomic_adds():
    """The per-instance mean probability is a fixed-order sum: two runs (and the float16 copy) give the same bits."""
    from fastforks.detection.models.cellpose_sam.model import instances  # noqa: PLC0415

    g = torch.Generator().manual_seed(0)
    m = torch.randint(0, 6, (64, 64), generator=g)
    prob = torch.randn(64, 64, generator=g)
    out = instances(m, prob, 0.0)
    for k in range(1, 6):
        sel = m == k
        want = torch.sigmoid(prob[sel].double()).mean().float()
        i = int(out["label_map"][sel].unique()) - 1
        assert torch.equal(out["scores"][i], want)


def test_identity_captures_outputs_before_and_after_plan_build(monkeypatch):
    from types import SimpleNamespace  # noqa: PLC0415

    ref = "identity-test"
    model = SimpleNamespace(_runner=SimpleNamespace())
    api = SimpleNamespace(load=lambda *_args, **_kwargs: model)
    calls = [{"scores": torch.tensor([value])} for value in (0.25, 0.75)]
    monkeypatch.setitem(tg.TASK, ref, ref)
    monkeypatch.setitem(tg.API, ref, api)
    monkeypatch.setattr(tg, "options", lambda *_: {})
    monkeypatch.setattr(tg, "gpu_built", lambda *_: True)
    monkeypatch.setattr(tg, "calls_of", lambda *_args, built: (calls if built else calls[:1], None))
    _, outputs = _loaded(ref, "kernels", {})
    assert set(outputs) == {"0.scores", "1.scores"}
    for i, call in enumerate(calls):
        assert torch.equal(outputs[f"{i}.scores"], call["scores"])
