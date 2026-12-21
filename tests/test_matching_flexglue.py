"""FlexGlue: the card, the entmax window readout, the mutual NN, the checkpoint split and the net's shapes."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fastforks import matching
from fastforks._core import registry
from fastforks.matching.models.flexglue.model import HEAD, split_checkpoint
from fastforks.matching.models.flexglue.net.flexglue import (
    FlexGlueNet,
    cell_centers,
    entmax15_window_readout,
    mutual_nn,
    sq_dist_gemm,
)


def test_card() -> None:
    cards = {v.id: (c, v) for c, v in registry.cards("matching").values() if c.family == "flexglue"}
    assert sorted(cards) == ["aliked-flexglue"]
    card, variant = cards["aliked-flexglue"]
    assert dict(card.options) == {"max_keypoints": 2048, "long_side": 1024, "size": 512, "cuda_graphs": False}
    assert dict(card.params) == {"threshold": 0.1, "max_distance_px": 3.0}  # upstream default_conf
    assert set(card.outputs) == {"keypoints1", "keypoints2", "pairs", "scores"}
    assert [w.name for w in variant.weights] == ["flexglue.pth", "aliked-n16.pth"]
    assert "aliked-flexglue" in matching.list_models()


def test_entmax_window_readout() -> None:
    """A dominant cell: its centre with mass 1; two equal neighbours: their midpoint, the mass split evenly."""
    h, w = 4, 5
    grid = cell_centers(h, w, scale=(w, h), device=torch.device("cpu"))
    logits = torch.full((1, 2, h * w), -10.0)
    logits[0, 0, 7] = 10.0  # (y, x) = (1, 2)
    logits[0, 1, 12] = logits[0, 1, 13] = 10.0  # (2, 2) and (2, 3)
    for k in (4, 512):  # the top-k and the full-sort branch
        pos, mass = entmax15_window_readout(logits, grid, (h, w), k=k)
        torch.testing.assert_close(pos[0, 0], grid[7])
        torch.testing.assert_close(pos[0, 1], (grid[12] + grid[13]) / 2)
        torch.testing.assert_close(mass, torch.ones(1, 2))


def test_entmax_window_readout_scale() -> None:
    """The scale after the top-k gives the bits of the readout of the scaled scores (both branches)."""
    h, w = 8, 9
    grid = cell_centers(h, w, scale=(w, h), device=torch.device("cpu"))
    scores = torch.randn(1, 5, h * w, generator=torch.Generator().manual_seed(0))
    t = torch.tensor(10.3)
    for k in (16, 512):
        for got, want in zip(
            entmax15_window_readout(scores, grid, (h, w), k=k, scale=t),
            entmax15_window_readout(scores * t, grid, (h, w), k=k),
            strict=True,
        ):
            assert torch.equal(got, want)


def test_mutual_nn() -> None:
    """GEMM squared distances match cdist; non-mutual nearest neighbours are -1."""
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(1, 6, 4, generator=g), torch.randn(1, 9, 4, generator=g)
    torch.testing.assert_close(sq_dist_gemm(x, y), torch.cdist(x, y).square(), atol=1e-4, rtol=1e-4)
    d = torch.tensor([[[0.0, 5.0], [1.0, 6.0], [9.0, 2.0]]])  # rows 0 and 1 both nearest col 0
    m0, m1 = mutual_nn(d)
    assert m0.tolist() == [[0, -1, 1]]
    assert m1.tolist() == [[0, 2]]


def test_split_checkpoint_and_shapes() -> None:
    """Upstream's layout loads strictly (last head as `head.`, unused heads skipped); the head gives points in j."""
    net = FlexGlueNet(input_dim=16, dim=32, search_dim=8, n_layers=2, heads=2)
    sd = {f"matcher.{HEAD.removeprefix('matcher.')}{k[5:]}" if k.startswith("head.") else f"matcher.{k}": v
          for k, v in net.state_dict().items()}  # fmt: skip
    sd["matcher.heads.0.to_search.weight"] = torch.zeros(1)
    sd[f"{HEAD}disambiguate.weight"] = torch.zeros(1)
    sd["extractor.backbone.stages.0.0.gamma"] = torch.zeros(1)
    sd["extractor.descriptor_head.weight"] = torch.zeros(1)
    parts = split_checkpoint(sd)
    assert list(parts["descriptor"]) == ["backbone.stages.0.0.gamma"]
    assert set(parts["matcher"]) == set(net.state_dict())
    net.load_state_dict(parts["matcher"], strict=True)
    g = torch.Generator().manual_seed(0)
    f0, f1 = torch.randn(1, 16, 3, 4, generator=g), torch.randn(1, 16, 5, 2, generator=g)
    cf0, cf1 = net.decode(f0, f1, None)
    assert cf0.shape == (1, 32, 3, 4)
    assert cf1.shape == (1, 32, 5, 2)
    p2d, conf = net.head(torch.rand(1, 7, 2, generator=g) * 2 - 1, cf0, cf1)
    assert p2d.shape == (1, 7, 2)
    assert conf.shape == (1, 7)
    assert ((conf >= 0) & (conf <= 1)).all()


def _randomize(net: torch.nn.Module, seed: int) -> None:
    """Random weights (norm scales near 1, the layer scales and every bias too) so every path matters."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in net.named_parameters():
            noise = torch.randn(p.shape, generator=g)
            scale = name.endswith(("weight", "gamma")) and p.ndim == 1
            p.copy_(1 + 0.2 * noise if scale else (0.1 if p.ndim > 1 else 0.2) * noise)
    net.requires_grad_(requires_grad=False)


def _small_descriptor() -> torch.nn.Module:
    from fastforks.matching.models.flexglue.net.descriptor import ConvNeXt, Descriptor, LinearConvHead  # noqa: PLC0415 - imports mlx

    net = Descriptor()
    net.backbone = ConvNeXt((1, 1, 2, 1), (16, 32, 64, 128))
    net.head = LinearConvHead((16, 32, 64, 128), 64, 32)
    _randomize(net, 0)
    return net.eval()


@pytest.mark.mlx
@pytest.mark.parametrize(("dtype", "tol"), [("float32", 2e-3), ("float16", 5e-2)])
def test_mlx_descriptor_matches_module(dtype: str, tol: float) -> None:
    """The NHWC ConvNeXt + head (normalisation, pixel-unshuffle and layer scale folded) equals the torch module."""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("no Metal device")
    from fastforks.matching.models.flexglue.mlx_net import MlxDescriptor  # noqa: PLC0415 - imports mlx

    net = _small_descriptor()
    x = torch.rand(1, 3, 96, 128, generator=torch.Generator().manual_seed(1))
    want = net(x)
    got = MlxDescriptor(net.state_dict(), getattr(mx, dtype))(mx.array(x.permute(0, 2, 3, 1).numpy()))
    got = torch.from_numpy(np.array(got.astype(mx.float32))).permute(0, 3, 1, 2)
    assert got.shape == want.shape
    assert (got - want).abs().max() <= tol * want.abs().max()


def _small_matcher() -> tuple[FlexGlueNet, dict[str, dict[str, torch.Tensor]]]:
    net = FlexGlueNet(input_dim=32, dim=64, search_dim=16, n_layers=3, heads=8)
    _randomize(net, 2)
    with torch.no_grad():
        net.head.temperature.fill_(10.0)
    sd = {"matcher": dict(net.state_dict()), "descriptor": {}}
    return net.eval(), sd


@pytest.mark.mlx
@pytest.mark.parametrize(("hw0", "hw1"), [((8, 10), (6, 9)), ((24, 24), (23, 26))])  # <= and > the 512-cell top-k
def test_mlx_decode_and_match_match_module(hw0: tuple[int, int], hw1: tuple[int, int]) -> None:
    """Rotary transformer, entmax readout, offsets and mutual-NN matching equal the torch modules (float32)."""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("no Metal device")
    from fastforks.matching.models.flexglue.mlx_net import MlxFlexGlue  # noqa: PLC0415 - imports mlx
    from fastforks.matching.models.flexglue.model import STRIDE, Matcher, Params  # noqa: PLC0415 - imports mlx

    net, sd = _small_matcher()
    sd["descriptor"] = {"backbone.stages.0.0.gamma": torch.zeros(1)}
    glue = object.__new__(MlxFlexGlue)  # the descriptor is covered above: build the matcher half only
    from fastforks.matching.models.flexglue import mlx_net  # noqa: PLC0415 - imports mlx

    m = sd["matcher"]
    f32 = mx.float32
    glue.proj = mlx_net._Linear(m, "input_proj", f32)
    glue.wr = mx.array(m["posenc.Wr.weight"].numpy())
    glue.layers = [mlx_net._Layer(m, f"transformers.{i}", f32) for i in range(3)]
    glue.head = mlx_net._Head(m, f32)
    g = torch.Generator().manual_seed(3)
    f0, f1 = torch.randn(1, 32, *hw0, generator=g), torch.randn(1, 32, *hw1, generator=g)
    cf = net.decode(f0, f1, None)
    got = glue.decode(*(mx.array(f.permute(0, 2, 3, 1).numpy()) for f in (f0, f1)))
    for ref, have in zip(cf, got, strict=True):
        want = ref[0].flatten(1).T
        assert (torch.from_numpy(np.array(have)) - want).abs().max() <= 2e-3 * want.abs().max()

    params = Params(threshold=0.0, max_distance_px=1e4, max_keypoints=8, long_side=0, size=64, cuda_graphs=False)
    ref = Matcher(params)
    ref.matcher = net
    sizes = [(STRIDE * w * 3 // 2, STRIDE * h * 3 // 2) for h, w in (hw0, hw1)]  # input pixels
    ks = [torch.rand(300, 2, generator=g) * torch.tensor(s, dtype=torch.float32) for s in sizes]
    images = [torch.zeros(1, 3, s[1], s[0]) for s in sizes]
    want = ref.match(images[0], images[1], (ks[0], f0), (ks[1], f1))
    pairs, scores = glue.match(
        got, (hw0, hw1), [k.numpy() for k in ks], [np.array(s, np.float32) for s in sizes], 0.0, 1e4, STRIDE
    )
    assert len(want["pairs"]) > 10
    assert {tuple(p) for p in pairs.tolist()} == {tuple(p) for p in want["pairs"].tolist()}
    np.testing.assert_allclose(scores, want["scores"].numpy(), rtol=2e-3, atol=2e-4)


@pytest.mark.parametrize(("n", "m"), [(0, 0), (0, 5), (3, 0)])
def test_match_without_keypoints(n: int, m: int) -> None:
    """One empty descriptor set must not discard the other image's keypoints."""
    from fastforks.matching.models.flexglue.model import Matcher  # noqa: PLC0415
    from fastforks.matching.models.flexglue.params import Params  # noqa: PLC0415

    params = Params(threshold=0.1, max_distance_px=3.0, max_keypoints=8, long_side=0, size=64, cuda_graphs=False)
    matcher = Matcher(params, dense=False)
    image = torch.zeros(1, 3, 64, 64)
    a, b = torch.rand(n, 2), torch.rand(m, 2)
    result = matcher.match(image, image, (a, image), (b, image))
    torch.testing.assert_close(result["keypoints1"], a - 0.5)
    torch.testing.assert_close(result["keypoints2"], b - 0.5)
    assert result["pairs"].shape == (0, 2)
    assert result["pairs"].dtype == torch.long
    assert result["scores"].shape == (0,)
