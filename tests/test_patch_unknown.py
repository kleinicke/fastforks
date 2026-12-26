"""`patch()` of networks whose classes no pass knows: which of them get a graph, and what happens to wrong outputs."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F
from torch import fx, nn

from fastforks._core.errors import BackendUnavailableError
from fastforks._optimize import calls, cnn, fold, graph, patch
from fastforks.shared.cuda_graphs import graph_request


class _Net(nn.Module):
    """conv -> BatchNorm -> `tail` -> linear."""

    def __init__(self, tail) -> None:
        super().__init__()
        self.conv, self.bn, self.other = nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.Conv2d(16, 16, 1)
        self.up, self.relu = nn.ConvTranspose2d(16, 16, 2, 2), nn.ReLU(inplace=True)
        self.fc = nn.Linear(16, 5)
        self.calls, self.tail = 0, tail

    def forward(self, x):
        return self.fc(self.tail(self, self.bn(self.conv(x))).mean((2, 3)))


class _Masked(_Net):
    def forward(self, x, mask=None):
        y = self.bn(self.conv(x))
        return self.fc((y if mask is None else y * mask).mean((2, 3)))


class _Pair(_Net):
    def forward(self, a, b):
        fa, fb = (F.gelu(self.bn(self.conv(x))) for x in (a, b))
        return {"flow": self.other(fa * fb), "code": self.fc((fa - fb).mean((2, 3)))}


def _count(net, y):
    net.calls = net.calls + 1
    return y * net.calls


def _sum_into_the_input(net, y):  # `other` has read `y` before it changes
    z = net.other(y)
    y += 1
    return F.relu(z + y)


def _read_after_a_write(net, y):
    z = net.relu(y)
    return net.other(y) + z


def _write_into_a_part(net, y):
    z, part = net.other(y), y[:, :8]
    part.mul_(2)
    return z + torch.cat((part, part), 1)


def _in_place(net, y):
    return net.relu(net.other(net.relu(y)))


def _normalized(net, y):  # its graph names `out=None`
    return F.normalize(net.other(y))


def _by_value(net, y):
    return net.other(y) if y.abs().mean() > 1e-3 else y


def _made(tail=lambda net, y: F.gelu(net.other(y)), cls=_Net) -> nn.Module:
    torch.manual_seed(0)
    net = cls(tail).eval()
    net.bn.running_var.fill_(0.5)
    return net


@pytest.mark.parametrize(
    ("net", "graphs"),
    [
        (_made(), True),
        (_made(_in_place), True),
        (_made(cls=_Pair), True),
        (_made(cls=_Masked), False),  # a trace takes the branch of a given mask
        (_made(_count), False),
        (_made(_by_value), False),
        (_made(lambda _net, y: y * torch.rand(1)), False),
    ],
)
def test_graph_only_of_a_network_that_repeats(net, graphs):
    state = {k: v.clone() for k, v in net.state_dict().items()}
    assert fold.repeats(net) is graphs
    assert net.calls == 0
    assert all(torch.equal(v, state[k]) for k, v in net.state_dict().items())


@pytest.mark.parametrize(
    ("tail", "separate"),
    [
        (_in_place, True),
        (_normalized, True),
        (_sum_into_the_input, True),
        (_write_into_a_part, False),
        (_read_after_a_write, False),
    ],
)
def test_writes_that_another_node_reads(tail, separate):
    net, x = _made(tail), torch.randn(2, 3, 8, 8)
    want = net(x)
    gm = fx.symbolic_trace(net)
    assert graph.separate_writes(gm) is separate
    writes = [n for n in gm.graph.nodes if graph._out_of_place(n, dict(gm.named_modules()))]
    assert len(writes) == {_in_place: 2, _normalized: 0, _sum_into_the_input: 0}.get(tail, 1)
    torch.testing.assert_close(gm(x), want)


def test_optional_argument_reaches_the_network():
    net, x, mask = _made(cls=_Masked), torch.randn(2, 3, 8, 8), torch.rand(2, 1, 8, 8)
    wants = net(x), net(x, mask)
    fast = patch(net, device="cpu")
    torch.testing.assert_close((fast(x), fast(x, mask)), wants, rtol=1e-4, atol=1e-5)


def test_limit_of_an_unknown_network():
    assert not calls._refused(0.009, 0.0)
    assert not calls._refused(0.05, 0.02)
    assert "5% off" in calls._refused(0.05, 0.01)
    assert "20% off" in calls._refused(0.2, 0.1)
    assert "not finite" in calls._refused(float("inf"), float("inf"))
    assert "no test image" in calls._refused(None, 0.0)


def test_kinds_of_outputs():
    class Output(dict):
        pass

    x = torch.zeros(1)
    assert calls._kinds(calls.OrderedDict(out=[x])) == calls._kinds({"out": [x]})
    assert calls._kinds(Output(out=x)) != calls._kinds({"out": x})
    assert calls._kinds((x, None)) != calls._kinds([x, None])


@pytest.mark.gpu
@pytest.mark.parametrize("size", [(1, 32, 32), (3, 40, 24)])
@pytest.mark.parametrize("name", ["traced", "in place", "pair", "mask", "value", "part", "deconv"])
@torch.no_grad()
def test_unknown_networks_on_kernels(name, size):
    nets = {
        "traced": _made(),
        "in place": _made(_sum_into_the_input),
        "pair": _made(cls=_Pair),
        "mask": _made(cls=_Masked),
        "value": _made(_by_value),
        "part": _made(_write_into_a_part),
        "deconv": _made(lambda net, y: F.silu(net.up(y))),
    }
    net = nets[name]
    n, h, w = size
    xs = [torch.randn(n, 3, h, w, device="cuda") for _ in range(2 if name == "pair" else 1)]
    ref = copy.deepcopy(net).cuda()
    fast = patch(net, mode="kernels", device="cuda")
    assert fast.report["family"] == "generic"
    assert fast.report["fx"] == (name in {"traced", "in place", "pair", "deconv"})
    assert fast.report["fused_convs"] + fast.report["routed_convs"] > 0
    assert "passed" in fast.report["kernels_check"]
    for _ in range(3):
        assert calls.difference(fast(*xs), ref(*xs)) < 1e-2
    if name == "mask":
        mask = torch.rand(n, 1, h, w, device="cuda")
        assert calls.difference(fast(*xs, mask), ref(*xs, mask)) < 1e-2


@pytest.mark.gpu
@pytest.mark.parametrize("fault", ["raises", "wrong"])
@torch.no_grad()
def test_a_failing_pass_ends_in_portable(fault, monkeypatch, caplog):
    fuse = cnn.fuse_all

    def broken(gm: fx.GraphModule) -> int:
        n = fuse(gm)
        if fault == "raises":
            msg = "no such pattern"
            raise RuntimeError(msg)
        gm.get_parameter("other.weight").mul_(1.2)
        return n

    monkeypatch.setattr(cnn, "fuse_all", broken)
    net, x = _made(), torch.randn(2, 3, 32, 32, device="cuda")
    ref = copy.deepcopy(net).cuda()
    fast = patch(net, device="cuda")
    assert (fast.mode, fast.backend.dtype) == ("portable", "float16")
    assert fast.report["kernels_check"].startswith("failed")
    assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 1
    assert "using portable" in caplog.text
    with graph_request(allow_replay=False):
        assert calls.difference(fast(x), ref(x)) < 1e-2
    with pytest.raises(BackendUnavailableError, match="mode='portable'"):
        patch(ref, mode="kernels", device="cuda")


@pytest.mark.gpu
@pytest.mark.parametrize("why", ["no image", "zeros"])
def test_nothing_to_compare_no_kernels(why, caplog):
    net = nn.Sequential(nn.Linear(24, 8), nn.GELU()) if why == "no image" else _made()
    if why == "zeros":  # as in a new head
        nn.init.zeros_(net.fc.weight)
    fast = patch(net, device="cuda")
    assert fast.mode == "portable"
    assert "no test image" in caplog.text
