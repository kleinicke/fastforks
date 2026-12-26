"""MatAnyone: the chunked memory readout (`_read`) equals upstream's one-pass `MemoryManager.read`; fp16 aux masks."""

import inspect
import types

import pytest
import torch
import torch.nn.functional as F

from fastforks.matting.models.matanyone import model as mat
from fastforks.matting.models.matanyone.model import CONFIG, READ_TOKENS, _config, _read, _upsample_block
from fastforks.matting.models.matanyone.net.inference.memory_manager import MemoryManager
from fastforks.matting.models.matanyone.net.inference.object_manager import ObjectManager
from fastforks.matting.models.matanyone.net.model.modules import MaskUpsampleBlock
from fastforks.matting.models.matanyone.net.model.transformer.object_transformer import QueryTransformer


class _Net:
    """The three network calls of `read`, as pass-throughs."""

    @staticmethod
    def pred_uncertainty(*_args: torch.Tensor) -> None:
        return None

    @staticmethod
    def pixel_fusion(pix_feat: torch.Tensor, pixel: torch.Tensor, sensory: torch.Tensor, mask: torch.Tensor) -> tuple:
        return pix_feat, pixel, sensory, mask

    @staticmethod
    def readout_query(pixel_readout: tuple, obj_memory: torch.Tensor) -> tuple:
        return pixel_readout[1] + pixel_readout[0][:, None] + obj_memory.sum() * 0, None


def test_chunked_read_matches_one_pass() -> None:
    torch.manual_seed(0)
    h, w, ck, cv = 7, (2 * READ_TOKENS + 11) // 7 + 1, 64, 256
    objects = ObjectManager()
    objects.add_new_objects([1])
    mem = MemoryManager(_config(CONFIG), objects)
    for _ in range(3):  # three memory frames
        key, shrink = torch.randn(1, ck, h, w), torch.rand(1, 1, h, w) + 1
        mem.add_memory(key, shrink, torch.randn(1, 1, cv, h, w), torch.randn(1, 1, 16, 257), [1], as_permanent="no")
    mem.initialize_sensory_if_needed(key, [1])
    pix_feat, qk, qe = torch.randn(1, cv, h, w), torch.randn(1, ck, h, w), torch.rand(1, ck, h, w)
    last_mask, last_msk_value = torch.rand(1, 1, h, w), torch.randn(1, 1, cv, h, w)
    args = (pix_feat, qk, qe, last_mask, _Net(), None)
    kw = {"last_msk_value": last_msk_value, "ti": 3, "last_pix_feat": pix_feat, "last_pred_mask": last_mask}
    ref = MemoryManager.read(mem, *args, **kw)
    out = _read(mem, *args, **kw)
    assert out.keys() == ref.keys() == {1}
    torch.testing.assert_close(out[1], ref[1], atol=1e-5, rtol=1e-5)
    first = last_msk_value, pix_feat, last_mask, _Net()
    ref, out = MemoryManager.read_first_frame(mem, *first), mat._read_first_frame(mem, *first)
    assert out.keys() == ref.keys() == {1}
    assert torch.equal(out[1], ref[1])


@pytest.mark.gpu
@torch.inference_mode()
def test_uncertainty_in_float16_matches_its_module() -> None:
    torch.manual_seed(0)
    m = mat.UncertPred(_config(CONFIG).model).eval().cuda()
    m.bn1, m.bn2 = torch.nn.Identity(), torch.nn.Identity()  # folded in `Kernels`
    mat.cudnn_hacc.load(torch.device("cuda"))
    x = torch.randn(3, 1, 256, 18, 32, device="cuda")
    maps = {"last_frame_feat": x[0], "cur_frame_feat": x[1], "mem_val_diff": x[2]}
    maps["last_mask"] = torch.rand(1, 1, 288, 512, device="cuda")
    want = m(**maps)
    with torch.autocast("cuda", dtype=torch.float16):
        got = mat._uncertainty(m.half(), **maps)
    assert (got.float() - want).abs().max() < 2e-3 * want.abs().max()


@pytest.mark.parametrize("n", [1, 2, 3, 7])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_track_returns_every_frame_in_pageable_memory(n: int, device: str) -> None:
    """A long video's alpha is not page-locked: on CUDA it goes through two pinned frames."""
    alphas = torch.rand(n, 40, 30, device=device)
    runner = types.SimpleNamespace(
        ctx=types.SimpleNamespace(device=torch.device(device)), _alphas=lambda _f, _n, _m: iter(alphas)
    )
    out = inspect.unwrap(mat.Portable.track)(runner, lambda _t: None, n, (40, 30), alphas[0])["alpha"]
    assert not out.is_pinned()
    assert torch.equal(out, alphas.cpu())


@pytest.mark.gpu
@pytest.mark.parametrize("objects", [1, 3])
def test_fused_group_upsample_preserves_frame_skips(objects: int) -> None:
    """Each object's upsampled features add the skip of its own batch frame."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    torch.manual_seed(9)
    b, c, h, w = 2, 8, 7, 11
    block = MaskUpsampleBlock(c, c).eval().to(device="cuda", dtype=torch.float16)
    low = torch.randn(b * objects, c, h, w, device="cuda", dtype=torch.float16)
    low = low.contiguous(memory_format=torch.channels_last)
    skip = torch.randn(b, c, 2 * h, 2 * w, device="cuda", dtype=torch.float16) * 4
    skip = skip.contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        up = F.interpolate(low, scale_factor=2, mode="bilinear", align_corners=False).view(b, objects, c, 2 * h, 2 * w)
        expected = block.out_conv(up + skip[:, None], consume_input=True)
        actual = _upsample_block(block, low.view(b, objects, c, h, w), skip)
    assert torch.equal(actual, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("objects", [1, 3])
@torch.inference_mode()
def test_shortcut_on_the_small_map_matches_the_block(objects: int) -> None:
    """`down(up(x) + proj(f)) = up(down(x)) + (down proj)(f)`: the block with the composed shortcut, against float32."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    torch.manual_seed(9)
    b, c, h, w = 2, 64, 24, 40
    block, proj = MaskUpsampleBlock(c, 16).eval().cuda(), torch.nn.Conv2d(3, c, 1).cuda()
    short = mat._shortcut(block, proj)
    low = torch.randn(b, objects, c, h, w, device="cuda")
    features = torch.randn(b, 3, 2 * h, 2 * w, device="cuda")
    want = block(low, proj(features))
    skip = tuple(m.half()(features.half()).contiguous(memory_format=torch.channels_last) for m in (proj, short))
    got = _upsample_block(block.half(), low.half(), skip)
    assert got.shape == want.shape
    torch.testing.assert_close(got.float(), want, rtol=0, atol=2e-2)


DECODE_CASES = (
    {},
    {"seg_pass": True},
    {"last_mask": True, "sigmoid_residual": True},
    {"last_mask": True},
    {"update_sensory": False},
)


def _decoder_inputs() -> tuple:
    torch.manual_seed(7)
    dec = mat.MaskDecoder(_config(CONFIG).model).eval().to("cuda", memory_format=torch.channels_last)
    mat.override(dec.sensory_update, mat._sensory_update)
    dec.sensory_update.transform.half()  # as `Kernels`
    h, w = 288, 512
    dims = CONFIG["model"]["pixel_encoder"]["ms_dims"]
    feats = [torch.randn(1, d, h >> s, w >> s, device="cuda") for d, s in zip(dims, (4, 3, 2, 1, 0), strict=True)]
    readout = torch.randn(1, 1, 256, h // 16, w // 16, device="cuda")
    return dec, feats, readout, torch.randn_like(readout), torch.rand(1, 1, h, w, device="cuda")


@pytest.mark.gpu
@torch.inference_mode()
def test_pool_before_join_preserves_decoder_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Match the full-resolution join for both prediction heads and the recurrent state (PyTorch logit head)."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    monkeypatch.setattr(mat, "_head_kernel_fits", lambda *_: False)
    dec, feats, readout, sensory, last = _decoder_inputs()
    with torch.autocast("cuda", dtype=torch.float16):
        for case in DECODE_CASES:
            kwargs = {**case, "last_mask": last} if "last_mask" in case else case
            expected = dec(feats, readout, sensory, **kwargs)
            actual = mat._decode_one(dec, feats, readout, sensory, **kwargs)
            for a, b in zip(actual, expected, strict=True):
                assert torch.equal(a, b)


@pytest.mark.gpu
@torch.inference_mode()
def test_head_kernel_matches_float32_head(monkeypatch: pytest.MonkeyPatch) -> None:
    """`head_conv` logits (relu + conv + residual epilogue) = the float32 PyTorch head without TF32 (fp32 rounding)."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    dec, feats, readout, sensory, last = _decoder_inputs()
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    fits, used = mat._head_kernel_fits, []

    def recorded(*args: object) -> bool:
        used.append(fits(*args))
        return used[-1]

    with torch.autocast("cuda", dtype=torch.float16):
        for case in DECODE_CASES:
            kwargs = {**case, "update_sensory": False} | ({"last_mask": last} if "last_mask" in case else {})
            used.clear()
            monkeypatch.setattr(mat, "_head_kernel_fits", recorded)
            actual = mat._decode_one(dec, feats, readout, sensory, **kwargs)[1]
            assert used == [True]
            monkeypatch.setattr(mat, "_head_kernel_fits", lambda *_: False)
            expected = mat._decode_one(dec, feats, readout, sensory, **kwargs)[1]
            assert actual.dtype == expected.dtype == torch.float32
            err = (actual - expected).abs()
            assert bool((err <= 1e-5 * (1 + expected.abs())).all()), err.max().item()


@pytest.mark.gpu
def test_packed_pool_matches_float_accumulation() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    x = torch.randn(1, 16, 288, 512, device="cuda", dtype=torch.float16).contiguous(memory_format=torch.channels_last)
    assert torch.equal(mat._area(x[:, None], 16), F.avg_pool2d(x.float(), 16).half()[:, None])


def test_aux_mask_of_float16_logits_matches_float32() -> None:
    """Logits near 0 keep their sign: a float16 sigmoid would round both to 0.5 and call both foreground."""
    qt = types.SimpleNamespace(num_heads=1, num_queries=2)
    logits = torch.tensor([1e-4, -1e-4, 3.0, -3.0]).view(1, 1, 2, 2)
    want = QueryTransformer._get_aux_mask(qt, logits.double(), None)
    assert torch.equal(QueryTransformer._get_aux_mask(qt, logits.half(), None), want)
    assert want[0, 0].tolist() == [False, True, False, True]  # query 0 (foreground) attends to the positive logits
