"""The MLX conversion cache (`fastforks._core.mlx.convert_cached`, `fastforks._core.mlx_cache`): no weights, no GPU."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest

from fastforks._core import cli, mlx_cache

SHA = "ab" * 32


def _ctx(user_weights: object = None) -> types.SimpleNamespace:
    spec = types.SimpleNamespace(name="toy.pth", sha256=SHA)
    return types.SimpleNamespace(
        variant=types.SimpleNamespace(id="toy-a", ref="toy-a@1", revision=1, weights=[spec]),
        card=types.SimpleNamespace(task="classification", family="toy"),
        user_weights=user_weights,
    )


def _models(revision: int = 1, sha: str = SHA) -> dict:
    card = types.SimpleNamespace(task="classification", family="toy")
    variant = types.SimpleNamespace(revision=revision, weights=[types.SimpleNamespace(sha256=sha)])
    return {"toy-a": (card, variant)}


@pytest.fixture
def cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("FASTFORKS_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv(mlx_cache.KEEP_ENV, raising=False)
    monkeypatch.delenv("FASTFORKS_MLX_CACHE_SRC", raising=False)
    monkeypatch.setenv("FASTFORKS_MLX_CACHE_SYNC", "1")  # the file is on disk when the load returns
    return tmp_path / "cache" / "mlx"


def _build(mx: types.ModuleType, calls: list[int]):
    def build() -> tuple[dict, dict]:
        calls.append(1)
        return {"w": mx.array(np.arange(6, dtype=np.float32).reshape(2, 3)), "rope": mx.ones((4,))}, {"depth": 2}

    return build


@pytest.mark.mlx
def test_file_name_and_metadata(cache: Path) -> None:
    mx = pytest.importorskip("mlx.core")
    from fastforks._core.mlx import convert_cached  # noqa: PLC0415 - needs MLX

    calls: list[int] = []
    got = convert_cached(_ctx(), "toy-v1", _build(mx, calls), dtype="float16", fp32=("rope",))
    assert not got.hit
    assert got.arrays["w"].dtype == mx.float16
    assert got.arrays["rope"].dtype == mx.float32  # the island
    [path] = list(cache.rglob("*.safetensors"))
    assert path.relative_to(cache).as_posix() == f"classification/toy/toy-a-r1-{SHA[:12]}-toy-v1-f16.safetensors"
    meta = mlx_cache.read_header(path)
    assert meta is not None
    assert set(mlx_cache.META_KEYS) <= set(meta)
    assert meta["format"] == mlx_cache.FORMAT
    assert (meta["variant"], meta["revision"], meta["weights_sha256"], meta["dtype"]) == ("toy-a", "1", SHA, "float16")
    assert json.loads(meta["fp32"]) == ["rope"]
    assert json.loads(meta["config"]) == {"depth": 2}
    again = convert_cached(_ctx(), "toy-v1", _build(mx, calls), dtype="float16", fp32=("rope",))
    assert again.hit
    assert len(calls) == 1
    assert again.config == {"depth": 2}
    assert np.array_equal(np.array(again.arrays["w"]), np.array(got.arrays["w"]))
    # another dtype is another file; a source file joins the tag by hash
    convert_cached(_ctx(), "toy-v1", _build(mx, calls), dtype="float32")
    src = cache.parent / "src.py"
    src.write_text("x = 1\n")
    convert_cached(_ctx(), "toy-v1", _build(mx, calls), sources=(src,))
    names = sorted(p.name for p in cache.rglob("*.safetensors"))
    assert len(names) == 2  # the f32 file of the new sources replaced the f32 file without them
    assert any(n.endswith("-f32.safetensors") and "-toy-v1-" in n and "toy-v1-f32" not in n for n in names)


@pytest.mark.mlx
def test_background_writer_survives_the_caller_popping_its_arrays(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """DA3 and CLIP pop their arrays out of `Converted.arrays`; the writer thread must still write all of them."""
    mx = pytest.importorskip("mlx.core")
    import threading  # noqa: PLC0415 - only this test

    from fastforks._core import mlx as core  # noqa: PLC0415 - needs MLX

    monkeypatch.delenv("FASTFORKS_MLX_CACHE_SYNC")  # the background writer
    release = threading.Event()
    real = core._write_cache

    def held(*args: object) -> bool:
        release.wait(10)  # the writer starts iterating only after the caller emptied its dict
        return real(*args)

    monkeypatch.setattr(core, "_write_cache", held)
    names = [f"w{i}" for i in range(8)]
    want = {n: np.full((3, 2), i, np.float32) for i, n in enumerate(names)}

    def build() -> tuple[dict, dict]:
        return {n: mx.array(a) for n, a in want.items()}, {}

    got = core.convert_cached(_ctx(), "toy-v1", build, dtype="float32")
    assert not got.hit
    for n in names:
        got.arrays.pop(n)
    release.set()
    core.wait_cache_writes()
    [path] = list(cache.rglob("*.safetensors"))
    saved = mx.load(str(path))
    assert sorted(saved) == names
    assert all(np.array_equal(np.array(saved[n]), want[n]) for n in names)


@pytest.mark.mlx
@pytest.mark.parametrize("damage", ["truncated", "empty", "header"])
def test_a_damaged_file_is_converted_again(cache: Path, damage: str, caplog: pytest.LogCaptureFixture) -> None:
    mx = pytest.importorskip("mlx.core")
    from fastforks._core.mlx import convert_cached  # noqa: PLC0415 - needs MLX

    calls: list[int] = []
    convert_cached(_ctx(), "toy-v1", _build(mx, calls))
    [path] = list(cache.rglob("*.safetensors"))
    good = path.read_bytes()
    path.write_bytes({"truncated": good[:-8], "empty": b"", "header": b"garbage!" * 4}[damage])
    again = convert_cached(_ctx(), "toy-v1", _build(mx, calls))
    assert not again.hit
    assert len(calls) == 2
    assert "damaged MLX cache file" in caplog.text
    assert convert_cached(_ctx(), "toy-v1", _build(mx, calls)).hit  # replaced by a good file


@pytest.mark.mlx
def test_user_weights_are_never_cached(cache: Path) -> None:
    mx = pytest.importorskip("mlx.core")
    from fastforks._core.mlx import convert_cached  # noqa: PLC0415 - needs MLX

    calls: list[int] = []
    for _ in range(2):
        got = convert_cached(_ctx(user_weights="mine.pth"), "toy-v1", _build(mx, calls), dtype="float16")
        assert not got.hit
    assert len(calls) == 2
    assert not cache.exists() or not list(cache.rglob("*"))


@pytest.mark.mlx
def test_float16_overflow_is_an_error(cache: Path) -> None:
    mx = pytest.importorskip("mlx.core")
    from fastforks._core.mlx import convert_cached  # noqa: PLC0415 - needs MLX

    def build() -> tuple[dict, dict]:
        return {"w": mx.array([1e6], dtype=mx.float32)}, {}

    with pytest.raises(ValueError, match="beyond float16"):
        convert_cached(_ctx(), "toy-v1", build, dtype="float16")
    assert not list(cache.rglob("*.safetensors")) if cache.exists() else True


@pytest.mark.mlx
def test_hit_needs_neither_torch_nor_the_checkpoint(cache: Path) -> None:
    mx = pytest.importorskip("mlx.core")
    from fastforks._core.mlx import convert_cached  # noqa: PLC0415 - needs MLX

    convert_cached(_ctx(), "toy-v1", _build(mx, []), dtype="float16")
    code = textwrap.dedent(
        f"""
        import sys, types
        from fastforks._core.mlx import convert_cached
        spec = types.SimpleNamespace(name="toy.pth", sha256={SHA!r})
        ctx = types.SimpleNamespace(
            variant=types.SimpleNamespace(id="toy-a", revision=1, weights=[spec]),
            card=types.SimpleNamespace(task="classification", family="toy"),
            user_weights=None,
        )
        def build():
            raise AssertionError("a hit must not convert")
        got = convert_cached(ctx, "toy-v1", build, dtype="float16")
        assert got.hit and got.config == {{"depth": 2}}, got
        assert "torch" not in sys.modules, "a hit imported torch"
        print("ok")
        """
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"


@pytest.mark.mlx
@pytest.mark.parametrize("error", [OSError, RuntimeError])  # RuntimeError: what MLX raises
def test_a_failed_write_leaves_no_file_and_the_load_goes_on(
    cache: Path, error: type[Exception], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    mx = pytest.importorskip("mlx.core")
    from fastforks._core import mlx as core_mlx  # noqa: PLC0415 - needs MLX

    real = core_mlx.mx.save_safetensors

    def broken(path: str, arrays: dict, metadata: dict) -> None:
        Path(path).write_bytes(b"partial")  # a write that dies half-way
        msg = "disk full"
        raise error(msg)

    monkeypatch.setattr(core_mlx.mx, "save_safetensors", broken)
    got = core_mlx.convert_cached(_ctx(), "toy-v1", _build(mx, []), dtype="float16")
    assert got.path is None
    assert set(got.arrays) == {"w", "rope"}
    assert "could not write the MLX cache file" in caplog.text
    assert not [p for p in cache.rglob("*") if p.is_file()]  # neither the file nor the temporary one
    monkeypatch.setattr(core_mlx.mx, "save_safetensors", real)
    core_mlx.convert_cached(_ctx(), "toy-v1", _build(mx, []), dtype="float16")
    assert [p.name.startswith(".") for p in cache.rglob("*") if p.is_file()] == [False]


@pytest.mark.mlx
def test_a_miss_writes_the_file_in_the_background(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mx = pytest.importorskip("mlx.core")
    from fastforks._core import mlx as core_mlx  # noqa: PLC0415 - needs MLX

    monkeypatch.delenv("FASTFORKS_MLX_CACHE_SYNC")
    calls: list[int] = []
    first = core_mlx.convert_cached(_ctx(), "toy-v1", _build(mx, calls), dtype="float16")
    assert not first.hit
    assert first.path is not None
    assert set(first.arrays) == {"w", "rope"}
    again = core_mlx.convert_cached(_ctx(), "toy-v1", _build(mx, calls), dtype="float16")  # waits for the writer
    assert again.hit
    assert calls == [1]
    core_mlx.wait_cache_writes()
    assert [p.name.startswith(".") for p in cache.rglob("*") if p.is_file()] == [False]


def _write(path: Path, meta: dict[str, str] | None) -> Path:
    """A minimal safetensors file (one float32 scalar) with `meta` as its header metadata."""
    header: dict = {"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    if meta is not None:
        header["__metadata__"] = meta
    raw = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + b"\0\0\0\0")
    return path


def _meta(**over: str) -> dict[str, str]:
    meta = {
        "format": mlx_cache.FORMAT,
        "variant": "toy-a",
        "task": "classification",
        "family": "toy",
        "revision": "1",
        "weights_sha256": SHA,
        "dtype": "float16",
        "layout": "toy-v1",
        "layout_name": "toy-v1",
        "created": "2026-01-01T00:00:00+00:00",
    }
    return meta | over


def test_prune_removes_only_stale_files_under_the_mlx_dir(cache: Path, tmp_path: Path) -> None:
    d = cache / "classification" / "toy"
    current = _write(d / "current.safetensors", _meta())
    legacy = _write(d / "legacy.safetensors", None)
    other_rev = _write(d / "rev0.safetensors", _meta(revision="0"))
    gone = _write(d / "gone.safetensors", _meta(variant="toy-gone"))
    old = _write(d / "old.safetensors", _meta(layout="net-v2-00000000", layout_name="net-v2"))
    new = _write(d / "new.safetensors", _meta(layout="net-v2-11111111", layout_name="net-v2", created="2026-02-01"))
    in_flight = _write(d / ".123.456.x.safetensors", None)
    outside = _write(tmp_path / "cache" / "blobs" / "keep.safetensors", None)  # cache, but not its mlx dir

    dry = mlx_cache.prune(_models(), dry_run=True)
    assert {e.path for e, _ in dry} == {legacy, other_rev, gone, old}
    assert all(p.exists() for p in (legacy, other_rev, gone, old))
    removed = mlx_cache.prune(_models())
    assert {e.path for e, _ in removed} == {legacy, other_rev, gone, old}
    assert current.exists()
    assert new.exists()
    assert in_flight.exists()
    assert outside.exists()
    assert not any(p.exists() for p in (legacy, other_rev, gone, old))


def test_prune_refuses_a_symlink(cache: Path, tmp_path: Path) -> None:
    victim = _write(tmp_path / "elsewhere" / "victim.safetensors", None)
    link = cache / "classification" / "toy" / "link.safetensors"
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(victim)
    except OSError:
        pytest.skip("no symlink right (Windows without Developer Mode)")
    with pytest.raises(ValueError, match="refusing"):
        mlx_cache.prune(_models())
    assert victim.exists()


def test_cli_lists_and_prunes(cache: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    d = cache / "classification" / "toy"
    _write(d / "current.safetensors", _meta())
    legacy = _write(d / "legacy.safetensors", None)
    monkeypatch.setattr(cli, "_all_cards", _models)
    assert cli.main(["cache", "mlx"]) == 0
    out = capsys.readouterr().out
    assert "legacy.safetensors" in out
    assert "stale: no provenance" in out
    assert "2 files" in out
    assert cli.main(["cache", "mlx", "--prune", "--dry-run"]) == 0
    assert legacy.exists()
    assert "would remove" in capsys.readouterr().out
    assert cli.main(["cache", "mlx", "--dry-run"]) == 2
    assert cli.main(["cache", "mlx", "--prune"]) == 0
    assert not legacy.exists()
    assert (d / "current.safetensors").exists()


@pytest.mark.mlx
def test_cache_src_off_drops_the_sources_hash(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mx = pytest.importorskip("mlx.core")
    from fastforks._core.mlx import convert_cached  # noqa: PLC0415 - needs MLX

    src = cache.parent / "src.py"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_text("x = 1\n")
    calls: list[int] = []
    monkeypatch.setenv("FASTFORKS_MLX_CACHE_SRC", "0")
    convert_cached(_ctx(), "toy-v1", _build(mx, calls), sources=(src,))
    src.write_text("x = 2\n")  # an edited converter: still the same file in development mode
    assert convert_cached(_ctx(), "toy-v1", _build(mx, calls), sources=(src,)).hit
    [path] = list(cache.rglob("*.safetensors"))
    assert path.name.endswith("-toy-v1-f32.safetensors")
    monkeypatch.delenv("FASTFORKS_MLX_CACHE_SRC")
    assert not convert_cached(_ctx(), "toy-v1", _build(mx, calls), sources=(src,)).hit
    assert len(calls) == 2


def test_prune_keeps_the_newest_beside_a_development_file(cache: Path) -> None:
    d = cache / "classification" / "toy"
    dev = _write(d / "dev.safetensors", _meta(layout="toy-v2", layout_name="toy-v2"))  # FASTFORKS_MLX_CACHE_SRC=0
    new = _write(d / "new.safetensors", _meta(layout="toy-v2-11111111", layout_name="toy-v2", created="2026-02-01"))
    f32 = _write(d / "f32.safetensors", _meta(layout="toy-v2", layout_name="toy-v2", dtype="float32"))
    assert {e.path for e, _ in mlx_cache.prune(_models(), dry_run=True)} == {dev}
    assert all(p.exists() for p in (dev, new, f32))


def test_prune_tool_is_a_dry_run_by_default(
    cache: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import mlx_cache_prune  # noqa: PLC0415 - a tool script

    d = cache / "classification" / "toy"
    keep = _write(d / "current.safetensors", _meta())
    legacy = _write(d / "legacy.safetensors", None)
    monkeypatch.setattr(cli, "_all_cards", _models)
    assert mlx_cache_prune.main([]) == 0
    out = capsys.readouterr().out
    assert "would remove  classification/toy/legacy.safetensors" in out
    assert "1 stale files" in out
    assert "reclaimable (dry run)" in out
    assert legacy.exists()
    assert mlx_cache_prune.main(["--family", "other"]) == 0
    assert "0 stale files" in capsys.readouterr().out
    assert mlx_cache_prune.main(["--apply"]) == 0
    assert not legacy.exists()
    assert keep.exists()


@pytest.mark.parametrize(
    ("old", "gone"),
    [
        ({"layout": "toy-v2-00000000"}, True),  # older port code
        ({"layout": "toy-v1", "layout_name": "toy-v1"}, True),  # a lower layout version
        ({"revision": "0"}, True),
        ({"weights_sha256": "cd" * 32}, True),  # a weight file the variant no longer has
        ({"weights_sha256": "ef" * 32}, False),  # another component of the variant
        ({"layout": "toy-v3", "layout_name": "toy-v3"}, False),  # a newer environment's
        ({"revision": "3"}, False),
        ({"dtype": "float32"}, False),
        ({"variant": "toy-a-r2"}, False),
        ({"layout": "toy-dino-v1", "layout_name": "toy-dino-v1"}, False),  # another layout
        ({"format": "other"}, False),
    ],
)
def test_replaces(old: dict[str, str], *, gone: bool) -> None:
    new = _meta(revision="2", layout="toy-v2-11111111", layout_name="toy-v2")
    other = new | {"layout": "toy-v2-00000000"} | old
    assert mlx_cache.replaces(new, other, {SHA, "ef" * 32}) is gone


@pytest.mark.parametrize(
    ("older", "newer"), [("v1", "v2"), ("flex-mlx-9", "flex-mlx-10"), ("a-mlx-v2-detector", "a-mlx-v3-detector")]
)
def test_replaces_reads_the_version_of_every_layout_style(older: str, newer: str) -> None:
    a, b = _meta(layout=older, layout_name=older), _meta(layout=newer, layout_name=newer)
    assert mlx_cache.replaces(b, a, {SHA})
    assert not mlx_cache.replaces(a, b, {SHA})


@pytest.mark.mlx
def test_writing_a_file_removes_the_ones_it_replaces(cache: Path) -> None:
    mx = pytest.importorskip("mlx.core")
    from fastforks._core.mlx import convert_cached  # noqa: PLC0415 - needs MLX

    d = cache / "classification" / "toy"
    old = _write(d / "toy-a-r1-x-toy-v1-f32.safetensors", _meta(dtype="float32"))
    f16 = _write(d / "toy-a-r1-x-toy-v1-f16.safetensors", _meta())
    v3 = _meta(layout="toy-v3", layout_name="toy-v3", dtype="float32")
    newer = _write(d / "toy-a-r1-x-toy-v3-f32.safetensors", v3)
    legacy = _write(d / "toy-a-r1-x-legacy-f32.safetensors", None)  # left to `prune`
    got = convert_cached(_ctx(), "toy-v2", _build(mx, []))
    assert got.path is not None
    assert got.path.exists()
    assert not old.exists()
    assert all(p.exists() for p in (f16, newer, legacy))
    assert {e.path for e, _ in mlx_cache.prune(_models(), dry_run=True)} == {legacy, got.path}  # v3 is there


@pytest.mark.mlx
@pytest.mark.parametrize("env", [mlx_cache.KEEP_ENV, "FASTFORKS_MLX_CACHE_SRC"])
def test_replaced_files_stay_when_asked_to(cache: Path, env: str, monkeypatch: pytest.MonkeyPatch) -> None:
    mx = pytest.importorskip("mlx.core")
    from fastforks._core.mlx import convert_cached  # noqa: PLC0415 - needs MLX

    old = _write(cache / "classification" / "toy" / "toy-a-r1-x-toy-v1-f32.safetensors", _meta(dtype="float32"))
    monkeypatch.setenv(env, "1" if env == mlx_cache.KEEP_ENV else "0")
    convert_cached(_ctx(), "toy-v2", _build(mx, []))
    assert old.exists()


def test_prune_marks_lower_layout_versions(cache: Path) -> None:
    d = cache / "classification" / "toy"
    old = _write(d / "old.safetensors", _meta(created="2026-03-01"))
    new = _write(d / "new.safetensors", _meta(layout="toy-v2", layout_name="toy-v2"))
    [(entry, why)] = mlx_cache.prune(_models(), dry_run=True)
    assert (entry.path, why) == (old, f"superseded by {new.name}")


class _Toy:
    def __init__(self, mx: types.ModuleType) -> None:
        self.p = {"w": mx.zeros((1024, 1024), mx.float16), "big": mx.zeros((512, 1024), mx.float32)}
        small = mx.zeros((4,), mx.float32)
        self.run = lambda x: x + small  # held in a closure
        self.tables = [mx.zeros((600, 1024), mx.float32)]
        self.cycle = self


@pytest.mark.mlx
def test_dtype_audit_lists_float32_arrays(capsys: pytest.CaptureFixture) -> None:
    mx = pytest.importorskip("mlx.core")
    from fastforks._core.mlx import _arrays_of, dtype_audit  # noqa: PLC0415 - needs MLX

    toy = _Toy(mx)
    assert len(_arrays_of(toy)) == 4
    big = dtype_audit(toy, "toy")
    assert [p for p, _ in big] == [".tables[0]", ".p['big']"]  # largest first
    err = capsys.readouterr().err
    assert "[dtype audit] toy: 4 arrays" in err
    assert "2 over 1 MB" in err
