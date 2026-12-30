"""CPU tests of `fastforks._optimize.optimize`: mode validation, family detection, portable on CPU, max refusals."""

from __future__ import annotations

import copy
import gc
import inspect
import operator
import platform
import re
import weakref

import pytest
import torch
import torch.nn.functional as F
from torch import fx, nn

from fastforks._core.deferred_init import deferred_init
from fastforks._core.errors import BackendUnavailableError, OptionsError
from fastforks._core.model import Backend, Model
from fastforks._optimize import COVERED, FastModel, _family, calls, cnn, conv_ops, fold, graph, ops, optimize, patch


class _Tiny(nn.Module):
    """Conv + BN + ReLU + pooled linear head (an unknown architecture)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(8)
        self.act = nn.ReLU()
        self.fc = nn.Linear(8, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.act(self.bn(self.conv(x))).mean((2, 3)))


class _TinyHF(_Tiny):
    """HF-style signature: the image batch is the `pixel_values` keyword."""

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return super().forward(pixel_values)


def _tiny(cls: type[_Tiny] = _Tiny) -> _Tiny:
    torch.manual_seed(0)
    m = cls().eval()
    with torch.no_grad():  # non-trivial running stats, so folding changes the weights
        m.bn.running_mean = torch.linspace(-0.5, 0.5, 8)
        m.bn.running_var = torch.linspace(0.5, 2.0, 8)
        m.bn.weight.uniform_(0.5, 1.5)
        m.bn.bias.uniform_(-0.2, 0.2)
    return m


def test_shared_module_lookups_follow_replacements_and_preserve_parameter_paths():
    model = nn.Module()
    model.blocks = nn.Sequential(nn.Sequential(nn.Linear(4, 4)))
    nodes = fx.Graph()
    value = nodes.placeholder("x")
    for _ in range(2):
        weight = nodes.get_attr("blocks.0.0.weight")
        bias = nodes.get_attr("blocks.0.0.bias")
        value = nodes.call_function(F.linear, (value, weight, bias))
    nodes.output(value)
    gm = fx.GraphModule(model, nodes)
    before = tuple(gm.state_dict())
    graph.share_module_lookups(gm)
    graph.finish(gm)
    assert tuple(gm.state_dict()) == before
    owners = [n for n in gm.graph.nodes if n.op == "get_attr" and n.target == "blocks.0.0"]
    assert len(owners) == 2  # two independent spans, separated by the first linear call
    for layer in (model.get_submodule("blocks.0.0"), nn.Linear(4, 4)):
        gm.set_submodule("blocks.0.0", layer)
        x = torch.randn(2, 4)
        torch.testing.assert_close(gm(x), layer(layer(x)), rtol=0, atol=0)
        for owner in owners:
            weight, bias = owner.users
            assert graph.attr(gm, weight) is layer.weight
            assert graph.attr(gm, bias) is layer.bias


def test_shared_module_lookups_keep_efficientvit_sam_wide_projections():
    from fastforks.promptable_segmentation.models.efficientvit_sam.fast import wide_points  # noqa: PLC0415

    model = nn.Sequential(nn.Sequential(nn.Conv2d(16, 8, 1)))
    nodes = fx.Graph()
    x = nodes.placeholder("x")
    weight = nodes.get_attr("0.0.weight")
    bias = nodes.get_attr("0.0.bias")
    nodes.output(nodes.call_function(ops.conv_fused, (x, weight, bias, None, [0, 0], [1, 1], 0)))
    gm = fx.GraphModule(model, nodes)
    graph.share_module_lookups(gm)
    assert weight.target is getattr
    assert wide_points(gm, wide=16) == 1
    assert [node.kwargs for node in gm.graph.nodes if node.target is ops.conv_fused] == [{"exact": True}]
    assert graph.attr(gm, weight) is model.get_submodule("0.0").weight


def test_mode_validated():
    with pytest.raises(OptionsError, match="mode"):
        optimize(_tiny(), mode="fast")


def test_portable_cpu_folds_bn_and_matches():
    m = _tiny()
    ref = copy.deepcopy(m)
    x = torch.randn(2, 3, 16, 16)
    fast = optimize(m, mode="portable")
    assert isinstance(fast, FastModel)
    assert fast.report["family"] == "generic"
    assert fast.report["bn_folded"] == 1
    assert fast.report["fp16"] is False
    with torch.no_grad():
        torch.testing.assert_close(fast(x), ref(x), rtol=1e-4, atol=1e-5)
    assert not any(isinstance(mod, nn.BatchNorm2d) for mod in fast.net.modules())


def test_registry_classifier_releases_the_pre_trace_module():
    m = _tiny()
    x = torch.randn(2, 3, 16, 16)
    expected = m(x).detach()
    source = weakref.ref(m)
    fast = optimize(m, mode="portable", retain_original=False)
    assert isinstance(fast.net, fx.GraphModule)
    del m
    gc.collect()
    assert source() is None
    with torch.no_grad():
        torch.testing.assert_close(fast(x), expected, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(fast.traceable()(x), fast(x), rtol=0, atol=0)


def test_pixel_values_keyword_and_attribute_fallback():
    m = _tiny(_TinyHF)
    m.config = {"name": "tiny"}  # HF-style attribute on the user's model
    fast = optimize(m, mode="portable")
    x = torch.randn(1, 3, 8, 8)
    with torch.no_grad():
        torch.testing.assert_close(fast(pixel_values=x), fast(x))
    assert fast.config == {"name": "tiny"}
    assert fast.original is m


def test_kernels_needs_cuda():
    with pytest.raises(BackendUnavailableError, match="CUDA"):
        optimize(_tiny(), mode="kernels", device="cpu")


def test_refused_max_leaves_the_model_alone():
    m = _tiny().train()
    with pytest.raises(BackendUnavailableError, match="CUDA"):
        optimize(m, mode="kernels", device="cpu")
    assert m.training


def test_forward_without_input():
    fast = optimize(_tiny(), mode="portable", device="cpu")
    with pytest.raises(TypeError, match="image batch"):
        fast()


def test_cudnn_hacc_geometry():
    from fastforks.kernels import cudnn_hacc  # noqa: PLC0415

    x, w = torch.zeros(2, 8, 13, 17), torch.zeros(16, 8, 3, 3)
    for pad, stride, dil in (((1, 1), (1, 1), (1, 1)), ((2, 4), (1, 2), (2, 4)), ((0, 0), (2, 1), (3, 2))):
        want = torch.nn.functional.conv2d(x, w, None, stride, pad, dil).shape
        assert cudnn_hacc._out_shape(x, w, cudnn_hacc._Geometry(pad, stride, dil)) == list(want)
    with pytest.raises(TypeError, match="fp16 only"):
        cudnn_hacc._check_inputs(x, w.half())


@pytest.mark.gpu
def test_kernels_rejects_unknown_architecture():
    if not torch.cuda.is_available():
        pytest.skip("the architecture check runs after the device check")
    with pytest.raises(BackendUnavailableError, match="does not cover"):
        optimize(_tiny(), mode="kernels", device="cuda")


@pytest.mark.parametrize(
    ("name", "family"),
    [
        ("ResNet", "cnn"),
        ("ConvNeXtBlock", "convnext"),
        ("SwinTransformerStage", "swin"),
        ("EvaBlock", "vit"),
        ("SiglipEncoderLayer", "vit"),
        ("Block", None),  # the class name alone says nothing
        ("Linear", None),
    ],
)
def test_family(name, family):
    assert _family(nn.Sequential(type(name, (nn.Module,), {})())) == family


@pytest.mark.parametrize(("name", "vit"), [("vit_tiny_patch16_224", True), ("visformer_tiny", False)])
def test_family_of_networks_with_a_block_class(name, vit):
    timm = pytest.importorskip("timm")
    with torch.device("meta"):
        net = timm.create_model(name)
    assert "Block" in {type(m).__name__ for m in net.modules()}
    assert (_family(net) == "vit") is vit


def test_copied_network_keeps_its_input_format():
    gm = fx.symbolic_trace(nn.ReLU())
    cnn._flag(gm, "pad8", 1)
    assert copy.deepcopy(gm).pad8 == 1


def test_covered_lists_every_family():
    assert set(COVERED) == {"cnn", "convnext", "swin", "vit"}


def test_torchvision_resnet_portable_cpu():
    tv = pytest.importorskip("torchvision")
    m = tv.models.resnet18(weights=None, num_classes=10).eval()
    ref = copy.deepcopy(m)
    x = torch.randn(1, 3, 64, 64)
    fast = optimize(m, mode="portable")
    assert fast.report["family"] == "cnn"
    assert fast.report["bn_folded"] == 20  # every BN of ResNet-18 follows a conv
    assert fast.report["fx"] == 1
    with torch.no_grad():
        torch.testing.assert_close(fast(x), ref(x), rtol=1e-3, atol=1e-4)


def test_timm_vit_portable_cpu():
    timm = pytest.importorskip("timm")
    m = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=10, img_size=32).eval()
    ref = copy.deepcopy(m)
    x = torch.randn(2, 3, 32, 32)
    fast = optimize(m, mode="portable")
    assert fast.report["family"] == "vit"
    assert fast.report["vit_blocks"] == len(m.blocks)
    with torch.no_grad():
        torch.testing.assert_close(fast(x), ref(x), rtol=1e-3, atol=1e-4)


@pytest.mark.slow  # ~1.5 s (timm build + fx trace)
def test_timm_repvit_fused_inside_deferred_init():
    timm = pytest.importorskip("timm")

    def build() -> torch.nn.Module:
        return timm.models.repvit.RepVit(embed_dim=(8, 16), depth=(1, 1), num_classes=10).eval()

    ref = build()
    for m in ref.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.weight.data.uniform_(0.5, 2)  # timm starts some at 0; trained ones are not
            m.running_mean.normal_()
            m.running_var.uniform_(0.5, 2)
    with deferred_init():  # as `load` builds a network; timm's `fuse()` writes the fused weights through `.data`
        net = build()
        net.load_state_dict(ref.state_dict())
        fast = optimize(net, mode="portable")
    assert fast.report["family"] == "cnn"
    assert fast.report["reparam"] == 1
    assert not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in fast.modules())
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        torch.testing.assert_close(fast(x), ref(x), rtol=1e-3, atol=1e-4)


def test_patch_public_and_auto_falls_back_to_portable(caplog: pytest.LogCaptureFixture):
    import fastforks  # noqa: PLC0415

    m = _tiny()
    ref = copy.deepcopy(m)
    with caplog.at_level("INFO", logger="fastforks"):
        fast = fastforks.patch(m, device="cpu")
    assert fastforks.patch is patch
    assert isinstance(fast, fastforks.FastModel)
    assert fast.mode == fast.backend.mode == "portable"
    assert fast.backend.device == "cpu"
    assert fast.backend.dtype == "float32"
    assert fast.backend.kernels == ()
    assert "using portable" in caplog.text
    x = torch.randn(2, 3, 16, 16)
    with torch.no_grad():
        torch.testing.assert_close(fast(x), ref(x), rtol=1e-4, atol=1e-5)


def test_patch_explicit_max_raises_and_options_validated():
    with pytest.raises(BackendUnavailableError, match="CUDA"):
        patch(_tiny(), mode="kernels", device="cpu")
    with pytest.raises(OptionsError, match="dtype must be None or 'float32'"):
        patch(_tiny(), dtype="float16")
    with pytest.raises(OptionsError, match="mode"):
        patch(_tiny(), mode="fast")
    with pytest.raises(OptionsError, match="dtype must be None"):
        patch(_tiny(), mode="kernels", dtype="float32")
    fast = patch(_tiny(), mode="portable", device="cpu", dtype="float32")
    assert fast.backend.mode == "portable"


def test_a_patched_model_has_what_the_borrowed_call_routine_uses():
    """`Calls` runs `Model._session`: a name only `Model` has failed every patched model on AMD GPUs (2026-12-29)."""
    borrowed = [k for k, v in vars(calls.Calls).items() if v is not None and v is vars(Model).get(k)]
    assert {"_session", "_graph_admission", "_scratch"} <= set(borrowed)
    used = {n for k in borrowed for n in re.findall(r"\bself\.(\w+)", inspect.getsource(getattr(Model, k)))}
    c = calls.Calls(Backend("kernels", "cpu", "float16"), (), {})
    assert not [n for n in used if not hasattr(c, n)]


@pytest.mark.gpu
def test_patch_auto_cuda():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    tv = pytest.importorskip("torchvision")
    fast = patch(_tiny(), device="cuda")  # not covered: kernels after a comparison with float32
    assert fast.backend.mode == "kernels"
    assert "passed" in fast.report["kernels_check"]
    assert fast.backend.dtype == "float16"
    m = tv.models.resnet18(weights=None, num_classes=10).eval()
    ref = copy.deepcopy(m).cuda()
    fast = patch(m, device="cuda")
    assert fast.backend.mode == "kernels"
    assert fast.backend.kernels  # the kernel libraries it loaded
    x = torch.randn(2, 3, 64, 64, device="cuda")
    with torch.no_grad():
        torch.testing.assert_close(fast(x).float(), ref(x), rtol=2e-2, atol=2e-2)


@pytest.mark.gpu
@pytest.mark.parametrize("act", ["gelu", "gelu_tanh"])
@pytest.mark.parametrize("arch", ["convnext", "swin"])
def test_kernels_cover_timm_blocks_with_either_gelu(arch, act):
    """ConvNeXt / Swin blocks with exact or tanh GELU (WD ConvNeXt tagger) take the kernel path and match fp32."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    timm = pytest.importorskip("timm")
    torch.manual_seed(0)
    if arch == "convnext":
        m = timm.models.convnext.ConvNeXt(depths=(1, 1, 1, 1), dims=(32, 64, 96, 128), num_classes=10, act_layer=act)
    else:
        m = timm.models.swin_transformer.SwinTransformer(
            img_size=64, patch_size=4, window_size=4, embed_dim=32, depths=(2, 2), num_heads=(2, 4), num_classes=10
        )
        for blk in m.modules():  # timm's Swin builds its MLP with exact GELU only
            if isinstance(blk, timm.layers.Mlp) and act == "gelu_tanh":
                blk.act = timm.layers.activations.GELUTanh()
    m = m.eval()
    ref = copy.deepcopy(m).cuda()
    fast = optimize(m, mode="kernels", device="cuda")
    assert fast.backend.mode == "kernels"
    x = torch.randn(2, 3, 64, 64, device="cuda")
    with torch.no_grad():
        torch.testing.assert_close(fast(x).float(), ref(x), rtol=3e-2, atol=3e-2)


def test_cpu_conv_net_runs_channels_last_with_identical_output():
    """CPU: a convolution net gets channels_last weights once at load (oneDNN is faster); outputs match NCHW."""
    m = _tiny()
    x = torch.randn(2, 3, 16, 16)
    with torch.no_grad():
        want = copy.deepcopy(m)(x)
        fast = optimize(m, mode="portable", device="cpu")
        got = fast(x)
    expected = platform.machine().lower() in {"x86_64", "amd64"}
    assert fast.report["channels_last"] is expected
    convs = [c for c in fast.net.modules() if isinstance(c, nn.Conv2d)]
    assert convs
    assert all(c.weight.is_contiguous(memory_format=torch.channels_last) is expected for c in convs)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def test_cpu_net_without_batchnorm_keeps_contiguous_weights():
    """A net without the conv-like family (no BatchNorm2d) is not converted."""
    m = nn.Sequential(nn.Flatten(), nn.Linear(12, 4)).eval()
    fast = optimize(m, mode="portable", device="cpu")
    assert fast.report["channels_last"] is False


def test_cpu_dense_output_is_contiguous_nchw():
    """A conv net with a 4-D output (segmentation style) returns a plain NCHW tensor, so `.view(-1)` works."""
    torch.manual_seed(0)
    m = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.Conv2d(4, 2, 1)).eval()
    fast = optimize(m, mode="portable", device="cpu")
    y = fast(torch.randn(1, 3, 8, 8))
    assert y.is_contiguous()
    assert y.view(-1).numel() == 2 * 8 * 8


def test_bn_without_running_stats_is_not_folded():
    m = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4, track_running_stats=False)).eval()
    ref = copy.deepcopy(m)
    x = torch.randn(2, 3, 8, 8)
    fast = patch(m, mode="portable")
    with torch.no_grad():
        torch.testing.assert_close(fast(x), ref(x))


def test_patch_of_a_fast_model_is_itself_or_refused():
    """R2-7: a `FastModel` is returned as it is when the settings agree, never wrapped twice."""
    fast = patch(_tiny(), device="cpu")
    assert patch(fast) is fast
    assert patch(fast, mode="portable", device="cpu", dtype="float32") is fast
    with pytest.raises(OptionsError, match="already patched"):
        patch(fast, mode="kernels")
    with pytest.raises(OptionsError, match="already patched"):
        patch(fast, dtype="float32", device="meta")


def test_patch_device_resolved_like_load(monkeypatch: pytest.MonkeyPatch):
    """R2-8: `device=` goes through `resolve_device`: unusable or invalid devices are an `OptionsError`."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(OptionsError, match="no usable CUDA GPU"):
        patch(_tiny(), device="cuda")
    with pytest.raises(OptionsError, match="invalid device"):
        patch(_tiny(), device="gpu0")
    with pytest.raises(OptionsError, match=r"patch uses a PyTorch device.*fastforks\.load.*device='mlx'"):
        patch(_tiny(), device="MLX")


# --- MIRA-R3-01: no fold into a conv that has a second use --------------------------------------------------------


class _Tied(nn.Module):
    """conv -> bn -> relu, plus `skip`: the same conv module (shared) or a copy of it, or its weight read directly."""

    def __init__(self, kind: str) -> None:
        super().__init__()
        self.kind = kind
        self.conv = nn.Conv2d(3, 4, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(4)
        self.skip = self.conv if kind == "shared" else copy.deepcopy(self.conv)
        self.fc = nn.Linear(4, 3)
        with torch.no_grad():
            self.bn.running_mean.fill_(0.7)
            self.bn.running_var.fill_(1.8)
            self.bn.weight.fill_(1.3)

    def forward(self, x):
        if self.kind == "siamese":  # the same conv -> bn twice: one fold per call would fold twice
            return self.fc((self.bn(self.conv(x)) + self.bn(self.conv(x.flip(3)))).mean((2, 3)))
        s = F.conv2d(x, self.conv.weight, padding=1) if self.kind == "weight_read" else self.skip(x)
        return self.fc((self.bn(self.conv(x)).relu() + s).mean((2, 3)))


@pytest.mark.parametrize("kind", ["untied", "shared", "siamese", "weight_read"])
def test_bn_not_fused_into_a_conv_with_a_second_use(kind):
    torch.manual_seed(309)
    m = _Tied(kind).eval()
    x = torch.randn(2, 3, 16, 16)
    with torch.inference_mode():
        ref = m(x)
        fast = patch(copy.deepcopy(m), mode="portable", device="cpu")
        assert (fast(x) - ref).abs().max() < 1e-5
        gm = fold._fuse(fx.symbolic_trace(copy.deepcopy(m)))  # the fx step alone: fuses exactly the single-use pair
        assert any(isinstance(b, nn.BatchNorm2d) for b in gm.modules()) == (kind != "untied")
        assert (gm(x) - ref).abs().max() < 1e-5


class _ScaledConv(nn.Module):
    """conv * gamma (LayerScale) [+ a direct read of the conv weight]."""

    def __init__(self, *, second_use: bool) -> None:
        super().__init__()
        self.read = second_use
        self.conv = nn.Conv2d(8, 8, 3, padding=1)
        self.gamma = nn.Parameter(torch.rand(8, 1, 1) + 0.5)

    def forward(self, x):
        h = self.conv(x) * self.gamma
        return h + F.conv2d(x, self.conv.weight, padding=1) if self.read else h


class _ConvPair(nn.Module):
    """1x1 conv (4 channels out) -> relu -> conv: a second conv module, or the same one again."""

    def __init__(self, *, second_use: bool) -> None:
        super().__init__()
        self.a = nn.Conv2d(4, 4, 1)
        self.b = self.a if second_use else nn.Conv2d(4, 4, 1)

    def forward(self, x):
        return self.b(self.a(x).relu())


class _Stem(nn.Module):
    """3-channel stem conv, run a second time on 3 channels of its own output when shared."""

    def __init__(self, *, second_use: bool) -> None:
        super().__init__()
        self.shared = second_use
        self.stem = nn.Conv2d(3, 8, 3, padding=1).half()

    def forward(self, x):
        h = self.stem(x)
        return h + self.stem(h[:, :3]) if self.shared else h


@pytest.mark.parametrize("second_use", [False, True])
def test_kernel_passes_leave_a_conv_with_a_second_use_alone(second_use):
    torch.manual_seed(0)
    x = torch.randn(1, 8, 8, 8)
    for mk, run in (
        (_ScaledConv, cnn.fold_layer_scale),
        (_ConvPair, cnn.pad_conv_pairs),
    ):
        m = mk(second_use=second_use).eval()
        gm = fx.symbolic_trace(copy.deepcopy(m))
        with torch.inference_mode():
            assert run(gm) == int(not second_use)
            gm.recompile()
            xi = x[:, : 8 if mk is _ScaledConv else 4]
            assert (gm(xi) - m(xi)).abs().max() < 1e-5
    gm = fx.symbolic_trace(_Stem(second_use=second_use))
    assert cnn.pad_stem(gm) is not second_use
    assert gm.stem.weight.shape[1] == (3 if second_use else 8)


class _ScaledBn(nn.Module):
    """timm's ConvNorm + LayerScale2d: the gamma reaches the multiply through a `reshape`."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(4, 6, 1)
        self.bn = nn.BatchNorm2d(6)
        self.gamma = nn.Parameter(torch.randn(6) + 2)

    def forward(self, x):
        return self.gamma.reshape(1, -1, 1, 1) * self.bn(self.conv(x))


class _AffineBlock(nn.Module):
    """HGNetV2's aggregation: every layer's output, scaled and shifted by learned numbers, joined for a 1x1 conv."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(8, 16, 3, padding=1)
        self.dense = nn.Conv2d(16, 24, 3, padding=1)
        self.light = nn.Conv2d(24, 24, 5, padding=2, groups=24)
        self.join = nn.Conv2d(64, 8, 1)
        self.s, self.t = (nn.Parameter(torch.tensor([v])) for v in (-0.75, 0.375))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.stem(x)
        b = self.s * F.relu(self.dense(a)) + self.t
        c = F.relu(self.light(b)) * self.s + self.t
        return self.join(torch.cat([a, b, c], 1))


@pytest.mark.gpu
def test_affine_blocks_and_concats_go_into_the_convs():
    torch.manual_seed(5)
    net, x = _AffineBlock().cuda().eval(), torch.randn(2, 8, 13, 17, device="cuda")
    with torch.inference_mode():
        want = net(x)
        gm = fx.symbolic_trace(net.half().to(memory_format=torch.channels_last))
        for p in (cnn.fuse_graph, cnn.fuse_dw, cnn.cat_into):
            p(gm)
        graph.finish(gm)
        got = gm(x.half().to(memory_format=torch.channels_last))
    left = {n.target for n in gm.graph.nodes if n.op == "call_function"}
    assert left == {ops.conv_fused, ops.dwconv, cnn.cat_buffer, operator.getitem}
    torch.testing.assert_close(got.float(), want, rtol=2e-3, atol=4e-3)


class _PadBlock(nn.Module):
    """TensorFlow's SAME padding of convs with stride 2: a pad at the bottom and on the right before them."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, 2)
        self.a, self.b = (nn.Conv2d(32, 32, 3, 2, groups=32) for _ in range(2))
        self.pad = nn.ZeroPad2d((2, 0, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.stem(F.pad(x, (0, 1, 0, 1))))
        a = F.relu(self.a(F.pad(x, (0, 1, 0, 1), "constant", 0)))
        return torch.cat([a, self.b(self.pad(x))[..., : a.shape[-2], : a.shape[-1]]], 1) + F.pad(x, (1, 1)).mean()


@pytest.mark.gpu
def test_padding_goes_into_the_stem_and_the_depthwise_convs():
    torch.manual_seed(5)
    net, x = _PadBlock().cuda().eval(), torch.randn(2, 3, 26, 35, device="cuda")
    with torch.inference_mode():
        want = net(x)
        gm = fx.symbolic_trace(net.half().to(memory_format=torch.channels_last))
        for p in (cnn.fuse_graph, cnn.fuse_dw, cnn.cat_into):
            p(gm)
        graph.finish(gm)
        got = gm(x)
    convs = [n for n in gm.graph.nodes if n.target in {ops.stem_direct, ops.dwconv}]
    assert len(convs) == 3
    assert all(n.args[0].target is not F.pad for n in convs)
    torch.testing.assert_close(got.float(), want, rtol=2e-3, atol=4e-3)


class _TailBlock(nn.Module):
    """Shortcuts of depthwise convs, products of convs, a gate, leaky relus and a pooling mixer."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(8, 16, 3, padding=1)
        self.a, self.b, self.gate, self.out = (nn.Conv2d(16, 16, 1) for _ in range(4))
        self.near, self.wide = (nn.Conv2d(16, 16, k, padding=k // 2, groups=16) for k in (3, 7))
        self.leaky, self.hard = nn.LeakyReLU(0.1), nn.Hardsigmoid()
        self.gamma = nn.Parameter(torch.linspace(-0.5, 0.5, 16)[:, None, None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.leaky(self.stem(x))
        x = x + self.near(x)
        x = F.gelu(self.a(x)) * self.b(x)
        x = F.leaky_relu(self.wide(x) + x, 0.3)
        x = x * self.hard(self.gate(x.mean((2, 3), keepdim=True)))
        x = x + (F.avg_pool2d(x, 3, 1, 1) - x) * self.gamma
        return torch.tanh(self.out(x))


@pytest.mark.gpu
def test_shortcuts_products_and_activations_go_into_the_convs():
    torch.manual_seed(5)
    net, x = _TailBlock().cuda().eval(), torch.randn(2, 8, 13, 17, device="cuda")
    with torch.inference_mode():
        want = net(x)
        gm = fx.symbolic_trace(net.half().to(memory_format=torch.channels_last))
        for p in (cnn.fuse_graph, cnn.fuse_dw, cnn.fuse_products, cnn.fuse_blends):
            p(gm)
        graph.finish(gm)
        got = gm(x.half().to(memory_format=torch.channels_last))
    left = [n.target for n in gm.graph.nodes if n.op.startswith("call")]
    assert left.count(ops.conv_fused) == 5
    assert set(left) == {ops.conv_fused, cnn.dw_add, conv_ops.epilogue, F.avg_pool2d, "mean", operator.mul}  # the gate
    torch.testing.assert_close(got.float(), want, rtol=4e-3, atol=8e-3)


class _Odd(nn.Module):
    """Patterns the passes meet next to those they are for; 16 channels of 12 x 16 pixels, or of one."""

    def __init__(self, forward: str) -> None:
        super().__init__()
        self.stem, self.out = nn.Conv2d(8, 16, 3, padding=1), nn.Conv2d(16, 8, 1)
        self.a, self.b = (nn.Conv2d(16, 16, 3, padding=1) for _ in range(2))
        self.join, self.fc = nn.Conv2d(48, 16, 1), nn.Linear(16, 16)
        self.narrow, self.near = nn.Conv2d(16, 12, 1), nn.Conv2d(12, 12, 3, padding=1, groups=12)
        self.wide = nn.Conv2d(12, 16, 1)
        self.row = nn.Parameter(torch.linspace(-1, 1, 16))
        self.kind = forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(getattr(self, self.kind)(F.relu(self.stem(x))))

    def product_of_a_sum(self, x: torch.Tensor) -> torch.Tensor:
        return (self.a(x) + x.mean((2, 3), keepdim=True)) * self.b(x).tanh()

    def map_joined_twice(self, x: torch.Tensor) -> torch.Tensor:
        a = F.relu(self.a(x))
        return self.join(torch.cat([a, torch.cat([a, self.b(x)], 1)], 1))

    def shortcut_of_one_pixel(self, x: torch.Tensor) -> torch.Tensor:
        x = self.narrow(x.mean((2, 3), keepdim=True))
        return self.wide(F.relu(self.near(x) + x))

    def hard_gate(self, x: torch.Tensor) -> torch.Tensor:
        return x * F.hardsigmoid(self.fc(x.mean((2, 3))))[:, :, None, None]

    def token_gate(self, x: torch.Tensor) -> torch.Tensor:
        y = x.mean((2, 3))
        return x * (y * torch.sigmoid(self.fc(y)))[:, :, None, None]

    def squared_gate(self, x: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.a(x))
        return gate * gate

    def blend_with_one(self, x: torch.Tensor) -> torch.Tensor:
        return x + (1 - x) * self.row[:, None, None]

    def factors_of_a_row(self, x: torch.Tensor) -> torch.Tensor:
        return self.a(x) * self.row.exp()


@pytest.mark.gpu
@pytest.mark.parametrize("kind", [k for k in vars(_Odd) if k not in {"__init__", "forward"} and k[0] != "_"])
def test_patterns_next_to_the_fused_ones(kind):
    torch.manual_seed(5)
    net, x = _Odd(kind).cuda().eval(), torch.randn(2, 8, 12, 16, device="cuda")
    with torch.inference_mode():
        want = net(x)
        torch.testing.assert_close(optimize(net, mode="kernels", family="cnn")(x), want, rtol=4e-3, atol=8e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("copied", [False, True])
def test_learned_affines_follow_a_load(copied):
    x, nets, wants = torch.randn(2, 8, 13, 17, device="cuda"), [], []
    for seed in range(2):
        torch.manual_seed(seed)
        net = _AffineBlock().cuda().eval()
        net.s.data += seed
        with torch.no_grad():
            wants.append(net(x))
        nets.append(optimize(net, mode="kernels", family="cnn"))
    fast = copy.deepcopy(nets[0]) if copied else nets[0]
    fast.load_state_dict(nets[1].state_dict())
    with torch.no_grad():
        torch.testing.assert_close(fast(x), wants[1], rtol=4e-3, atol=8e-3)


class _TokenBlock(nn.Module):
    """A shortcut around two linear layers with a layer scale, and one that broadcasts."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(8, 16, 1)
        self.fc1, self.fc2, self.head = nn.Linear(16, 32), nn.Linear(32, 16), nn.Linear(16, 24)
        self.gamma, self.token = nn.Parameter(torch.linspace(-1, 1, 16)), nn.Parameter(torch.randn(1, 24))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x).flatten(2).transpose(1, 2)
        x = x + self.gamma * self.fc2(F.gelu(self.fc1(x)))
        return F.relu(self.head(x) + self.token)


@pytest.mark.gpu
def test_shortcuts_and_activations_go_into_the_linear_layers():
    torch.manual_seed(5)
    net, x = _TokenBlock().cuda().eval(), torch.randn(2, 8, 13, 17, device="cuda")
    with torch.inference_mode():
        want = net(x)
        gm = fx.symbolic_trace(net)
        cnn.fold_layer_scale(gm)
        gm.half()
        assert cnn.fuse_fc(gm) == 3
        graph.finish(gm)
        got = gm(x.half())
    assert {n.target for n in gm.graph.nodes if n.op == "call_function"} == {conv_ops.linear}
    torch.testing.assert_close(got.float(), want, rtol=4e-3, atol=8e-3)


def test_fold_layer_scale_into_a_batchnorm() -> None:
    torch.manual_seed(0)
    m = _ScaledBn().eval()
    m.bn.running_mean.normal_()
    m.bn.running_var.uniform_(0.5, 2)
    gm = fx.symbolic_trace(copy.deepcopy(m))
    x = torch.randn(2, 4, 5, 5)
    with torch.inference_mode():
        assert cnn.fold_layer_scale(gm) == 1
        assert not any(n.target in {operator.mul, torch.mul} for n in gm.graph.nodes)
        assert (gm(x) - m(x)).abs().max() < 1e-5


@pytest.mark.slow
def test_dropout_removal_recompiles_without_layer_scale() -> None:
    """A changed FX graph must remain traceable even when no LayerScale was folded."""
    model = nn.Sequential(nn.Conv2d(3, 4, 1), nn.Dropout(), nn.ReLU()).eval()
    graph = fx.symbolic_trace(model)
    x = torch.randn(1, 3, 8, 8)
    assert cnn.fold_layer_scale(graph) == 0
    torch.testing.assert_close(graph(x), model(x))
    assert torch._dynamo.explain(graph)(x).graph_break_count == 0


class _DeviceCache(nn.Module):
    """Conv + BN whose forward caches a derived tensor per device, as timm's attention bias tables do."""

    def __init__(self) -> None:
        super().__init__()
        self.conv, self.bn = nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4)
        self.bias = nn.Parameter(torch.randn(4, 1, 1))
        self.cache: dict[str, torch.Tensor] = {}

    def forward(self, x):
        key = str(x.device)
        if key not in self.cache:
            self.cache[key] = self.bias * 2
        return self.bn(self.conv(x)) + self.cache[key]


@pytest.mark.parametrize(("hip", "enabled"), [(None, True), ("7.17.0", False)])
def test_bn_fold_check_runs_exact_convs(monkeypatch, hip, enabled):
    """The check compares float32 outputs: not through MIOpen on AMD, whose Winograd rounding undid correct folds."""
    seen = []
    net = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4)).eval()
    net.register_forward_pre_hook(lambda *_: seen.append((cudnn.enabled, cudnn.allow_tf32)))
    cudnn = torch.backends.cudnn
    monkeypatch.setattr(torch.version, "hip", hip)
    before = cudnn.enabled, cudnn.allow_tf32
    fold.fold_bn(net)
    assert set(seen) == {(enabled, False)}
    assert (cudnn.enabled, cudnn.allow_tf32) == before


def test_fold_leaves_no_proxy_in_a_forward_cache():
    """Each fold pass traces the model; a Proxy cached by one trace must not reach the next one (EfficientFormer)."""
    torch.manual_seed(0)
    m = _DeviceCache().eval()
    x = torch.randn(1, 3, 4, 4)
    with torch.inference_mode():
        want = copy.deepcopy(m)(x)
        net, _ = fold.fold_bn(m)
        assert (net(x) - want).abs().max() < 1e-5
    assert not any(isinstance(v, fx.Proxy) for mod in m.modules() for v in getattr(mod, "cache", {}).values())


def test_convnext_layer_scale_fold_adds_no_weight_copy():
    """The layer scale is folded into fc2 itself: the folded `_w2` shares the parameter's storage, outputs unchanged."""
    timm = pytest.importorskip("timm")
    torch.manual_seed(0)
    m = timm.models.convnext.ConvNeXt(depths=(1, 1, 1, 1), dims=(32, 64, 96, 128), num_classes=10, ls_init_value=0.5)
    m = m.eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        want = copy.deepcopy(m)(x)
        fast = optimize(m, mode="portable", device="cpu")
        got = fast(x)
    assert fast.report["convnext_blocks"] == 4
    seen: dict[int, int] = {}
    for t in [*fast.net.parameters(), *fast.net.buffers()]:
        seen[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
    own = sum(
        p.untyped_storage().nbytes()
        for p in {p.untyped_storage().data_ptr(): p for p in fast.net.parameters()}.values()
    )
    assert sum(seen.values()) == own  # no buffer owns storage a parameter does not
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


class _ConvDropout(nn.Module):
    """Conv + Dropout (eval: identity) + no LayerScale: the fold pass changes the graph but folds nothing."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.drop = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.conv(x)) + 1


def test_fold_layer_scale_recompiles_after_dropping_dropouts():
    """Without a fold the dropped Dropout still left `gm.code` / `_lineno_map` stale: dynamo indexed the node metas
    by the old line map (torch 2.14: IndexError in `_maybe_preserve_original_meta`; ShViT, EfficientFormer, ...)."""
    gm = fx.symbolic_trace(_ConvDropout().eval())
    assert cnn.fold_layer_scale(gm) == 0
    assert "drop" not in gm.code
    assert max(i for i in gm._lineno_map.values() if i is not None) < len(gm.graph.nodes)
    x = torch.randn(1, 3, 8, 8)
    assert torch._dynamo.explain(gm)(x).graph_break_count == 0


def test_float32_block_survives_both_fx_passes_and_half_conversion():
    """Keep activations finite and preserve the ordinary rounding of the compact checkpoint."""
    up = nn.Conv2d(1, 1, 1, bias=False)
    down = nn.Conv2d(1, 1, 1, bias=False)
    with torch.no_grad():
        up.weight.fill_(1000.125)
        down.weight.fill_(0.001)
    bn = nn.BatchNorm2d(1)
    bn.running_mean.fill_(0.000123456)
    wide = fold.Float32Block(nn.Sequential(up, bn, down))
    net = nn.Sequential(nn.Conv2d(1, 1, 1), wide).eval()
    expected = {k: v.half().float() if v.is_floating_point() else v.clone() for k, v in wide.state_dict().items()}
    gm, _ = fold.fold_bn(net)
    assert isinstance(gm, fx.GraphModule)
    fold.widen_blocks(gm.half())
    assert gm.get_submodule("0").weight.dtype == torch.float16
    block = gm.get_submodule("1")
    assert isinstance(block, fold.Float32Block)
    for k, v in block.state_dict().items():
        torch.testing.assert_close(v, expected[k], rtol=0, atol=0)
    x = torch.full((1, 1, 2, 2), 100.0, dtype=torch.float16)
    torch.testing.assert_close(block(x), x, rtol=0.001, atol=0)


def test_relpos_mlp_bias_is_cached_and_equal():
    """timm `RelPosMlp` (CoAtNet rmlp): the cached bias equals the recomputed one and survives the FX trace."""
    timm = pytest.importorskip("timm")
    from fastforks._optimize import blocks  # noqa: PLC0415

    net = timm.create_model("coatnet_rmlp_nano_rw_224", pretrained=False, num_classes=3).eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        ref = net(x)
        before = [m.get_bias() for m in net.modules() if type(m).__name__ == "RelPosMlp"]
        n = blocks.cache_relpos_bias(net)
        after = [m.get_bias() for m in net.modules() if type(m).__name__ == "RelPosMlp"]
        assert n == len(before) > 0
        assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))
        assert torch.equal(net(x), ref)
        blocks.uncache_relpos_bias(net)
        assert not any("rel_bias_cached" in m._buffers for m in net.modules())
        assert torch.equal(net(x), ref)


@pytest.mark.parametrize("head_first", [True, False])
@pytest.mark.parametrize("biased", [True, False])
def test_map_attention_reads_the_map_in_place(head_first, biased):
    """timm `Attention2d` (CoAtNet): equal to upstream, traced between its two convs, without a copy of q, k and v."""
    timm = pytest.importorskip("timm")
    from functools import partial  # noqa: PLC0415

    from fastforks._optimize import blocks  # noqa: PLC0415

    maxxvit = timm.models.maxxvit
    rel_pos = partial(maxxvit.RelPosBias, window_size=(6, 5)) if biased else None
    # expand_first with a wider output: q, k and v of another width than the input
    attn = maxxvit.Attention2d(48, 64, dim_head=16, expand_first=True, head_first=head_first, rel_pos_cls=rel_pos)
    net = nn.Sequential(attn).eval().to(memory_format=torch.channels_last)
    if biased:
        nn.init.normal_(attn.rel_pos.relative_position_bias_table)
    x = torch.randn(2, 48, 6, 5).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        ref = net(x)
        assert blocks.patch_map_attention(net) == 1
        gm = fx.symbolic_trace(net)
        calls = [n.target for n in gm.graph.nodes if n.op == "call_function"]
        assert blocks.map_attention in calls
        for f in (net, gm):
            y = f(x)
            torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-5)
            assert y.is_contiguous(memory_format=torch.channels_last)


def test_pad_split_convs_keeps_the_output():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Conv2d(8, 13, 1)

        def forward(self, x):
            a, b, c = torch.split(self.f(x), [4, 8, 1], 1)
            return a.sum() + b.sum() * 2 + c.sum() * 3

    m = M().eval()
    x = torch.randn(2, 8, 5, 5)
    ref = m(x)
    gm = torch.fx.symbolic_trace(m)
    assert cnn.pad_split_convs(gm) == 1
    gm.recompile()
    assert gm.f.out_channels == 16
    torch.testing.assert_close(gm(x), ref)


def test_replace_mean_is_exact():
    """Spatial means become 1 x 1 adaptive pools; other axes, dtypes and 5-D maps stay means."""

    class Net(nn.Module):
        def forward(self, x):
            a = x * x.mean((2, 3), keepdim=True) + torch.mean(x, dim=[2, 3], keepdim=True)
            return a, x.mean((2, 3)), x.mean(1), x.mean((2, 3), dtype=torch.float64)

    net = fx.symbolic_trace(Net())
    assert cnn.replace_mean(net) == 3
    net.recompile()
    for x in (torch.randn(2, 5, 7, 9), torch.randn(2, 5, 7, 9, 3)):
        for got, want in zip(net(x), Net()(x), strict=True):
            torch.testing.assert_close(got, want)


def test_replace_upsample_is_exact():
    """nn.Upsample(bilinear) becomes a channels_last interpolate with identical values."""

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.up = nn.Upsample(scale_factor=2, mode="bilinear")

        def forward(self, x):
            return self.up(x) + 1

    net = fx.symbolic_trace(Net())
    x = torch.randn(2, 5, 7, 7)
    want = net(x)
    assert cnn.replace_upsample(net) == 1
    net.recompile()
    got = net(x)
    assert torch.equal(got, want)
    assert got.is_contiguous(memory_format=torch.channels_last)


@pytest.mark.parametrize("cl", [False, True])
@pytest.mark.parametrize("s", [2, 4])
def test_fuse_upsample_add_is_exact(s, cl):
    """add(a, nn.Upsample(nearest)(b)) becomes one broadcast add: bit-identical values, the layout of `a` kept."""

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.up = nn.Upsample(scale_factor=s, mode="nearest")

        def forward(self, a, b):
            return a + self.up(b)

    net = fx.symbolic_trace(Net())
    fmt = torch.channels_last if cl else torch.contiguous_format
    a = torch.randn(2, 5, 8, 12).contiguous(memory_format=fmt)
    b = torch.randn(2, 5, 8 // s, 12 // s).contiguous(memory_format=fmt)
    want = net(a, b)
    assert cnn.fuse_upsample_add(net) == 1
    net.recompile()
    got = net(a, b)
    assert torch.equal(got, want)
    assert got.is_contiguous(memory_format=fmt)


def test_fuse_add_chains_is_exact():
    """HRNet-style fuse sums (an upsample-add + ReLU; a plain add + upsample-add + ReLU) become add_chain nodes with
    the same values; an upsample-add whose result is used twice stays."""

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.up2, self.up4 = nn.Upsample(scale_factor=2), nn.Upsample(scale_factor=4)

        def forward(self, a, b, c):
            s = a + self.up2(b)
            y = F.relu(s + self.up4(c))
            return F.relu(a + y + self.up2(b)), s * 2

    net = fx.symbolic_trace(Net())
    a, b, c = torch.randn(2, 8, 8, 12), torch.randn(2, 8, 4, 6), torch.randn(2, 8, 2, 3)
    want = net(a, b, c)
    assert cnn.fuse_upsample_add(net) == 3
    assert cnn.fuse_add_chains(net) == 2
    targets = [n.target for n in net.graph.nodes if n.op == "call_function"]
    assert targets.count(cnn.add_chain) == 2
    assert targets.count(cnn.add_upsampled) == 1
    assert F.relu not in targets
    got = net(a, b, c)
    assert all(torch.equal(g, w) for g, w in zip(got, want, strict=True))


def test_replace_maxpool_functional():
    """F.max_pool2d with constant geometry becomes ops.maxpool; dilation / indices stay untouched."""
    import torch.nn.functional as F  # noqa: PLC0415
    from torch import fx  # noqa: PLC0415

    from fastforks._optimize import cnn, conv_ops  # noqa: PLC0415

    class Net(torch.nn.Module):
        def forward(self, x):
            a = F.max_pool2d(x, 3, 2, 1)
            b = F.max_pool2d(x, 2, 1, 0, ceil_mode=True)
            c = F.max_pool2d(x, 3, 1, 1, 2)  # dilation 2: kept
            return a.sum() + b.sum() + c.sum()

    net = Net()
    gm = fx.symbolic_trace(net)
    assert cnn.replace_maxpool(gm) == 2
    targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
    assert targets.count(conv_ops.maxpool) == 2
    x = torch.randn(1, 8, 9, 9)
    assert torch.equal(gm(x), net(x))


@pytest.mark.parametrize(
    ("channels", "groups", "left"), [(104, 8, 1), (72, 3, 1), (96, 12, 6), (128, 32, 8), (64, 4, 4), (100, 4, 4)]
)
def test_widen_groups(channels: int, groups: int, left: int) -> None:
    """Groups of a width off the multiples of 16 are joined with zero weights between them: the same result."""
    conv = nn.Conv2d(channels, channels, 3, padding=1, groups=groups).half()
    gm = fx.symbolic_trace(nn.Sequential(conv))
    x = torch.randn(2, channels, 7, 9, dtype=torch.float64)
    want = copy.deepcopy(gm).double()(x)
    assert cnn.widen_groups(gm) == (left != groups)
    assert gm.get_submodule("0").groups == left
    torch.testing.assert_close(gm.double()(x), want)


def test_join_relu_joins_only_its_own_pairs() -> None:
    """1x1 convs whose only reader is a relu; the traced-from model and the training path keep their results."""

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a, self.b, self.c = (nn.Conv2d(8, 8, k, padding=k // 2) for k in (1, 3, 1))
            self.d = nn.Conv2d(8, 8, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = F.relu(self.b(torch.relu(self.a(x))))
            y = self.c(x)  # read twice
            return F.relu(y) + y + self.d(x).relu()

    net, x = Net().eval(), torch.randn(2, 8, 9, 7)
    want = net(x)
    gm = fx.symbolic_trace(net)
    assert cnn.join_relu(gm) == 2
    assert torch.equal(gm(x), want)
    assert torch.equal(net(x), want)
    gm(x.requires_grad_()).sum().backward()
    assert x.grad is not None


def test_join_relu_does_without_cudnn_on_amd(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ROCm tensor is `is_cuda` too, but that PyTorch has no `cudnn_convolution_relu`."""

    class OnGpu(torch.Tensor):
        is_cuda = property(lambda _self: True)  # type: ignore[assignment]

    def no_cudnn(*_args: object) -> torch.Tensor:
        msg = "cudnn_convolution_relu: ATen not compiled with cuDNN support"
        raise RuntimeError(msg)

    monkeypatch.setattr(torch, "cudnn_convolution_relu", no_cudnn)
    conv = nn.Conv2d(4, 6, 1)
    x = torch.randn(2, 4, 5, 5)
    with torch.no_grad():
        monkeypatch.setattr(torch.version, "hip", None)
        with pytest.raises(RuntimeError, match="cuDNN"):
            cnn._conv_relu(conv, x.as_subclass(OnGpu))
        monkeypatch.setattr(torch.version, "hip", "7.17")
        assert torch.equal(cnn._conv_relu(conv, x.as_subclass(OnGpu)).as_subclass(torch.Tensor), F.relu(conv(x)))


@pytest.mark.gpu
def test_join_relu_on_cuda_matches_two_calls() -> None:
    conv = nn.Conv2d(40, 24, 1, stride=2).cuda().half().to(memory_format=torch.channels_last)
    x = torch.randn(3, 40, 21, 18, device="cuda", dtype=torch.float16).to(memory_format=torch.channels_last)
    gm = fx.symbolic_trace(nn.Sequential(conv, nn.ReLU()))
    with torch.inference_mode():
        want = F.relu(conv(x))
        assert cnn.join_relu(gm) == 1
        got = gm(x)
    assert got.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(got, want, rtol=0, atol=0.01)
