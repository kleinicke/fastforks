"""PP-OCRv6: card, `inference.yml` dictionary parser, SAME-padded convolution and pooling, 1x1 convolution matmuls."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F

from fastforks._core import registry
from fastforks.ocr.models.ppocrv6 import net
from fastforks.ocr.models.ppocrv6.model import dictionary

if TYPE_CHECKING:
    from pathlib import Path


def test_card() -> None:
    cards = {v.id: (c, v) for c, v in registry.cards("ocr").values() if c.family == "ppocrv6"}
    assert sorted(cards) == ["ppocrv6-medium", "ppocrv6-small", "ppocrv6-tiny"]
    for card, variant in cards.values():
        assert card.licence.code == "Apache-2.0"
        assert card.options["box_threshold"] == 0.6
        assert len(variant.weights) == 5  # det json + params, rec json + params, rec yml
        assert all(w.sha256 and "/resolve/" in w.url for w in variant.weights)


def test_dictionary_plain_quoted_and_unicode_separators(tmp_path: Path) -> None:
    yml = tmp_path / "inference.yml"
    seps = [chr(0x2028), chr(0x85)]  # not line breaks for the dictionary parser
    lines = ["PostProcess:", "  character_dict:", "  - a", "  - 中", "  - ''''", "  - '#'", *[f"  - {c}" for c in seps]]
    yml.write_text("\n".join([*lines, "  - ' '", "Other: 1", ""]), encoding="utf-8")
    assert dictionary(yml) == ["a", "中", "'", "#", *seps, " "]


def test_same_conv_pads_the_larger_half_after() -> None:
    x, w = torch.randn(1, 2, 7, 8), torch.randn(3, 2, 3, 3)
    kw = {"strides": [2, 2], "paddings": [0, 0], "dilations": [1, 1], "groups": 1, "padding_algorithm": "SAME"}
    y = net._conv(x, w, **kw)
    assert y.shape == (1, 3, 4, 4)  # ceil(n / stride)
    # height 7: total pad 2 (1, 1); width 8: total pad 1 (0 before, 1 after)
    ref = F.conv2d(F.pad(x, (0, 1, 1, 1)), w, stride=2)
    torch.testing.assert_close(y, ref)


def test_same_max_pool_ignores_padding() -> None:
    x = -torch.ones(1, 1, 5, 5)
    kw = {"strides": [2, 2], "paddings": [0, 0], "pooling_type": "max", "padding_algorithm": "SAME"}
    y = net._pool(x, [3, 3], global_pooling=False, adaptive=False, ceil_mode=False, **kw)
    assert y.shape == (1, 1, 3, 3)
    assert bool((y == -1).all())  # zero padding would give 0


def test_pointwise_matmul_matches_conv() -> None:
    x, w, b = torch.randn(2, 8, 3, 5), torch.randn(4, 8, 1, 1), torch.randn(1, 4, 1, 1)
    kw = {"strides": [1, 1], "paddings": [0, 0], "dilations": [1, 1], "groups": 1, "padding_algorithm": "EXPLICIT"}
    torch.testing.assert_close(net._OPS["pointwise"](x, w, b, **kw), net._conv(x, w, b, **kw))


@pytest.mark.parametrize("act", ["none", "relu", "gelu", "residual"])
def test_pointwise_channels_last_matches_conv(act: str) -> None:
    """The channels-last 1x1 matmul path (`Program.channels_last`) equals conv + activation, channels-last out."""
    x, w, b = torch.randn(2, 8, 3, 5), torch.randn(4, 8, 1, 1), torch.randn(1, 4, 1, 1)
    res = torch.randn(2, 4, 3, 5).contiguous(memory_format=torch.channels_last)
    kw = {"strides": [1, 1], "paddings": [0, 0], "dilations": [1, 1], "groups": 1, "padding_algorithm": "EXPLICIT"}
    ref = net._conv(x, w, b, **kw)
    ref = {"none": ref, "relu": ref.relu(), "gelu": F.gelu(ref), "residual": ref + res}[act]
    y = net._OPS["pointwise_act"](x.contiguous(memory_format=torch.channels_last), w, b, res, act=act)
    assert y.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(y, ref)


@pytest.mark.gpu
@pytest.mark.parametrize("act", ["none", "relu", "gelu", "residual"])
def test_fvm_ops_match_the_program_ops(act: str) -> None:
    """`Program.fvm_convs`' fvm_conv ops equal the cuDNN / cuBLAS ones (fp16, channels-last)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA")
    cl, g = torch.channels_last, torch.Generator().manual_seed(0)

    def rnd(*s: int, scale: float = 1.0) -> torch.Tensor:
        return (torch.randn(*s, generator=g) * scale).cuda().half()

    x, res = rnd(2, 16, 6, 21).contiguous(memory_format=cl), rnd(2, 32, 6, 21).contiguous(memory_format=cl)
    w, b = rnd(32, 16, 1, 1, scale=0.25), rnd(1, 32, 1, 1)
    tol = {"rtol": 2e-2, "atol": 2e-2}
    r = res if act == "residual" else None
    torch.testing.assert_close(net._fvm_pointwise(x, w, b, r, act=act), net._pointwise_act(x, w, b, r, act=act), **tol)
    kw = {"paddings": [1, 1], "dilations": [1, 1], "padding_algorithm": "EXPLICIT"}
    wd, bd = rnd(16, 1, 3, 3, scale=0.3), rnd(1, 16, 1, 1)
    ref = net._conv(x, wd, bd, strides=[2, 1], groups=16, **kw)
    y = net._fvm_depthwise(x, wd[:, 0].permute(1, 2, 0).contiguous(), bd, strides=[2, 1], padding=[1, 1], act=0)
    torch.testing.assert_close(y, ref, **tol)
    wc = rnd(32, 16, 3, 3, scale=0.1).contiguous(memory_format=cl)
    ref = net._conv(x, wc, b, strides=[2, 2], groups=1, **kw)
    torch.testing.assert_close(net._fvm_conv(x, wc, b, strides=[2, 2], padding=[1, 1], act=0), ref, **tol)
    for size in [(12, 42), (24, 168)]:  # the channels-last nearest copy (power-of-two factors)
        ref = F.interpolate(x.contiguous(), size=size, mode="nearest")
        torch.testing.assert_close(net._nearest(x, scale=[], out_h=size[0], out_w=size[1]), ref, rtol=0, atol=0)


@pytest.mark.gpu
def test_fvm_convs_keep_the_detector_head_and_stem() -> None:
    """`Program.fvm_convs` on a SAME 2x2 conv + relu, a SAME max pool and a conv transpose + bias + relu head."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA")
    g = torch.Generator().manual_seed(0)

    def rnd(*s: int, scale: float = 1.0) -> torch.Tensor:
        return (torch.randn(*s, generator=g) * scale).cuda().half()

    p = net.Program.__new__(net.Program)
    torch.nn.Module.__init__(p)
    weights = {
        2: rnd(32, 16, 2, 2, scale=0.2),
        3: rnd(1, 32, 1, 1),
        4: rnd(32, 16, 2, 2, scale=0.2),
        5: rnd(1, 16, 1, 1),
    }
    weights[6] = rnd(16, 1, 2, 2, scale=0.2)
    p.bufs, p.consts, p.input_id, p.output_id = {}, {9: [2, 2]}, 1, 17
    for i, t in weights.items():
        p.register_buffer(f"p{i}", t)
        p.bufs[i] = f"p{i}"
    conv = {"strides": [1, 1], "paddings": [0, 0], "dilations": [1, 1], "groups": 1, "padding_algorithm": "SAME"}
    pool = {"strides": [1, 1], "paddings": [0, 0], "pooling_type": "max", "padding_algorithm": "SAME"}
    pool |= {"global_pooling": False, "adaptive": False, "ceil_mode": False}
    convt = {"strides": [2, 2], "paddings": [0, 0], "dilations": [1, 1], "groups": 1}
    p.steps = [
        ("conv2d", [1, 2, 3], conv, [10]),
        ("relu", [10], {}, [11]),
        ("pool2d", [11, 9], pool, [12]),
        ("conv2d_transpose", [12, 4], convt, [13]),
        ("add", [13, 5], {}, [14]),
        ("relu", [14], {}, [15]),
        ("conv2d_transpose", [15, 6], convt, [17]),
    ]
    x = rnd(2, 16, 10, 14)
    ref = p(x).float()
    p.channels_last()
    assert p.fvm_convs() == 2  # the conv (relu folded in) and the head
    assert [s[0] for s in p.steps] == ["fvm_conv", "fvm_maxpool", "fvm_convt", "conv2d_transpose"]
    torch.testing.assert_close(p(x).float(), ref, rtol=2e-2, atol=2e-2)


@pytest.mark.gpu
def test_stem_concat_conv_writes_in_place() -> None:
    """`Program.nhwc_concats` lets the stem's last concat source (a conv) write into the concat buffer: bit-equal."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA")
    g = torch.Generator().manual_seed(0)

    def rnd(*s: int) -> torch.Tensor:
        return (torch.randn(*s, generator=g) * 0.2).cuda().half()

    p = net.Program.__new__(net.Program)
    torch.nn.Module.__init__(p)
    weights = {2: rnd(16, 16, 3, 3), 3: rnd(16), 4: rnd(24, 16, 3, 3), 5: rnd(24)}
    p.bufs, p.consts, p.input_id, p.output_id = {}, {8: 1, 9: [2, 2]}, 1, 15
    for i, t in weights.items():
        p.register_buffer(f"p{i}", t)
        p.bufs[i] = f"p{i}"
    conv = {"strides": [1, 1], "paddings": [1, 1], "dilations": [1, 1], "groups": 1, "padding_algorithm": "EXPLICIT"}
    pool = {"strides": [1, 1], "paddings": [0, 0], "pooling_type": "max", "padding_algorithm": "SAME"}
    pool |= {"global_pooling": False, "adaptive": False, "ceil_mode": False}
    p.steps = [
        ("conv2d", [1, 2, 3], conv, [10]),
        ("pool2d", [10, 9], pool, [11]),
        ("conv2d", [10, 4, 5], conv, [12]),
        ("combine", [11, 12], {}, [13]),
        ("concat", [13, 8], {}, [15]),
    ]
    x = rnd(2, 16, 10, 14) * 5
    p.channels_last()
    p.fvm_convs()
    ref = p(x)
    assert p.nhwc_concats() == 2
    assert [s[0] for s in p.steps] == ["fvm_conv", "cat_nhwc", "fvm_conv_into"]
    assert torch.equal(p(x), ref)


@pytest.mark.gpu
def test_fvm_convs_fold_batch_norm_and_gelu() -> None:
    """`Program.fvm_convs` folds the tiny recogniser stem (conv 3 -> 24, batch norm, exact gelu) into one conv_small."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA")
    g = torch.Generator().manual_seed(0)

    def rnd(*s: int, scale: float = 1.0, shift: float = 0.0) -> torch.Tensor:
        return (torch.randn(*s, generator=g) * scale + shift).cuda().half()

    p = net.Program.__new__(net.Program)
    torch.nn.Module.__init__(p)
    weights = {2: rnd(24, 3, 3, 3, scale=0.3), 3: rnd(24), 4: rnd(24, scale=0.2, shift=1).abs(), 5: rnd(24), 6: rnd(24)}
    p.bufs, p.consts, p.input_id, p.output_id = {}, {}, 1, 12
    for i, t in weights.items():
        p.register_buffer(f"p{i}", t)
        p.bufs[i] = f"p{i}"
    conv = {"strides": [2, 2], "paddings": [1, 1], "dilations": [1, 1], "groups": 1, "padding_algorithm": "EXPLICIT"}
    p.steps = [
        ("conv2d", [1, 2], conv, [10]),
        ("batch_norm_", [10, 3, 4, 5, 6], {"epsilon": 1e-5}, [11, 20, 21]),
        ("gelu", [11], {"approximate": False}, [12]),
    ]
    x = rnd(2, 3, 13, 22)
    ref = p(x).float()
    p.channels_last()
    p.fvm_convs()
    assert [(s[0], s[2]["act"]) for s in p.steps] == [("conv_small", 5)]
    torch.testing.assert_close(p(x).float(), ref, rtol=2e-2, atol=2e-2)


@pytest.mark.gpu
def test_fvm_convs_merge_parallel_convs() -> None:
    """`Program.fvm_convs` merges an IntraCL group (k x k + k x 1 + 1 x k of one input, two adds) into one conv."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA")
    g = torch.Generator().manual_seed(0)

    def rnd(*s: int) -> torch.Tensor:
        return (torch.randn(*s, generator=g) * 0.2).cuda().half()

    p = net.Program.__new__(net.Program)
    torch.nn.Module.__init__(p)
    weights = {2: rnd(16, 16, 5, 5), 3: rnd(16), 4: rnd(16, 16, 5, 1), 5: rnd(16), 6: rnd(16, 16, 1, 5), 7: rnd(16)}
    p.bufs, p.consts, p.input_id, p.output_id = {}, {}, 1, 14
    for i, t in weights.items():
        p.register_buffer(f"p{i}", t)
        p.bufs[i] = f"p{i}"

    def conv(*pads: int) -> dict:
        return {"strides": [1, 1], "paddings": list(pads), "dilations": [1, 1], "groups": 1} | {
            "padding_algorithm": "EXPLICIT"
        }

    p.steps = [
        ("conv2d", [1, 2, 3], conv(2, 2), [10]),
        ("conv2d", [1, 4, 5], conv(2, 0), [11]),
        ("conv2d", [1, 6, 7], conv(0, 2), [12]),
        ("add", [10, 11], {}, [13]),
        ("add", [13, 12], {}, [14]),
    ]
    x = rnd(2, 16, 13, 22) * 5
    ref = p(x).float()
    p.channels_last()
    p.fvm_convs()
    assert [s[0] for s in p.steps] == ["fvm_conv"]
    torch.testing.assert_close(p(x).float(), ref, rtol=2e-2, atol=2e-2)
