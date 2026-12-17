"""The float16 weights copy (`FileSpec.fp16`): which file `locate(half=...)` serves, and the card's `fp16` table."""

from __future__ import annotations

import dataclasses
import hashlib
import http.server
import io
import threading
import zipfile

import pytest

from fastforks._core import cards, files
from fastforks._core.files import FileSpec, locate

ENV = "FF_TEST_PATH"
F32, F16 = b"float32 bytes" * 4, b"float16 bytes"
REV = "0123456789abcdef0123456789abcdef01234567"


class _Hub(http.server.BaseHTTPRequestHandler):
    routes: dict[str, bytes] = {}  # noqa: RUF012 - set by the fixture
    hits: list[str] = []  # noqa: RUF012

    def do_GET(self):
        self.hits.append(self.path)
        body = self.routes.get(self.path)
        self.send_response(200 if body is not None else 404)
        body = body if body is not None else b"no"
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - http.server API
        pass


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A local host serving `/w32` (float32) and `/w16` (float16); `hub.hits` lists the requests."""
    _Hub.routes, _Hub.hits = {"/w32": F32, "/w16": F16}, []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv(ENV, str(empty))
    monkeypatch.delenv("FASTFORKS_OFFLINE", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("FASTFORKS_CACHE", str(tmp_path / "cache"))
    spec16 = FileSpec("w-fp16.bin", hashlib.sha256(F16).hexdigest(), len(F16), f"{base}/w16")
    spec = FileSpec("w.bin", hashlib.sha256(F32).hexdigest(), len(F32), f"{base}/w32", fp16=spec16)
    yield spec, empty
    server.shutdown()
    server.server_close()


def served(spec: FileSpec, **kw: object) -> bytes:
    return locate(spec, group="fam", env_var=ENV, **kw).read_bytes()  # type: ignore[arg-type]


def test_nothing_local_half_downloads_the_float16_copy(hub):
    spec, _ = hub
    assert served(spec, half=True) == F16
    assert _Hub.hits == ["/w16"]  # the float32 file is not touched


def test_nothing_local_not_half_downloads_float32(hub):
    spec, _ = hub
    assert served(spec, half=False) == F32
    assert _Hub.hits == ["/w32"]


def test_local_float32_is_used_and_nothing_is_downloaded(hub):
    spec, search = hub
    (search / "w.bin").write_bytes(F32)
    assert served(spec, half=True) == F32
    assert _Hub.hits == []


def test_both_local_half_uses_float16_and_not_half_float32(hub):
    spec, search = hub
    (search / "w.bin").write_bytes(F32)
    (search / "w-fp16.bin").write_bytes(F16)
    assert served(spec, half=True) == F16
    assert served(spec, half=False) == F32
    assert _Hub.hits == []


def test_local_float16_only_serves_half_and_float32_is_downloaded_otherwise(hub):
    spec, search = hub
    (search / "w-fp16.bin").write_bytes(F16)
    assert served(spec, half=True) == F16
    assert _Hub.hits == []
    assert served(spec, half=False) == F32
    assert _Hub.hits == ["/w32"]


def test_float16_download_failure_falls_back_to_float32(hub):
    spec, _ = hub
    _Hub.routes["/w16"] = b"corrupt"  # wrong hash
    assert served(spec, half=True) == F32
    _Hub.routes.pop("/w16")  # 404
    assert served(spec, half=True) == F32


def test_offline_never_downloads_float16(hub, monkeypatch):
    spec, search = hub
    monkeypatch.setenv("FASTFORKS_OFFLINE", "1")
    with pytest.raises(files.WeightsDownloadError):
        served(spec, half=True)
    assert _Hub.hits == []
    (search / "w.bin").write_bytes(F32)
    assert served(spec, half=True) == F32


def test_no_download_allowed_raises_for_float32(hub):
    spec, _ = hub
    with pytest.raises(files.WeightsDownloadError):
        served(spec, half=True, allow_download=False)
    assert _Hub.hits == []


def test_a_spec_without_float16_ignores_half(hub):
    spec, _ = hub
    assert served(dataclasses.replace(spec, fp16=None), half=True) == F32
    assert _Hub.hits == ["/w32"]


# card parsing -----------------------------------------------------------------------------------------------------

URL = f"https://huggingface.co/fastforks/m-fp16/resolve/{REV}/m-fp16.safetensors"
SHA = "a" * 64


def parse(extra: dict | None = None, **over: object) -> FileSpec:
    fp16 = {"name": "m-fp16.safetensors", "size": 10, "sha256": SHA, "url": URL} | over
    t = {"name": "m.safetensors", "size": 20, "sha256": "b" * 64, "url": "https://example.org/m", "fp16": fp16}
    return cards._file_spec(t | (extra or {}), "card.toml", "fam")


def test_card_float16_table_parses():
    spec = parse()
    assert spec.fp16 is not None
    assert (spec.fp16.name, spec.fp16.size, spec.fp16.url) == ("m-fp16.safetensors", 10, URL)


@pytest.mark.parametrize(
    "bad",
    [
        {"url": URL.replace(REV, "main")},  # not pinned to a revision
        {"url": "https://huggingface.co/other/m-fp16/resolve/" + REV + "/m-fp16.safetensors"},  # not our repo
        {"name": "m.safetensors"},  # same file name as the float32 file
        {"sha256": "xyz"},
    ],
)
def test_card_float16_table_is_checked(bad):
    with pytest.raises(cards.CardError):
        parse(**bad)


def test_card_archive_member_can_offer_a_plain_copy():
    spec = parse({"member": "train_log/flownet.pkl", "archive": {"size": 80, "sha256": "c" * 64}})
    assert spec.member == "train_log/flownet.pkl"
    assert spec.fp16 is not None
    assert spec.fp16.member is None
    assert spec.fp16.archive_sha256 is None
    with pytest.raises(cards.CardError):
        parse(member="nested.pkl")  # the copy itself still cannot be an archive


@pytest.mark.parametrize("valid", [True, False])
def test_plain_copy_of_archived_checkpoint_still_checks_both_hashes(hub, valid):
    spec, _ = hub
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("train_log/flownet.pkl", F32)
    raw = archive.getvalue()
    _Hub.routes["/w32"] = raw
    if not valid:
        _Hub.routes["/w16"] = b"wrong"
    source = dataclasses.replace(
        spec, member="train_log/flownet.pkl", archive_sha256=hashlib.sha256(raw).hexdigest(), archive_size=len(raw)
    )
    assert served(source, half=True) == (F16 if valid else F32)
    assert _Hub.hits == (["/w16"] if valid else ["/w16", "/w32"])
    assert served(source, half=False) == F32
    assert _Hub.hits == ["/w16", "/w32"]
