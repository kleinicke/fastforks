"""Operator-list interpreters free each value after its last use (peak memory = live set, not all activations)."""

from __future__ import annotations

import weakref
from typing import Any

import pytest
import torch
from torch import nn

from fastforks.ocr.models.ppocrv6 import net as v6
from fastforks.shared import tflite
from fastforks.shared.liveness import release_after
from fastforks.shared.tflite_parse import Graph, Op


@pytest.mark.parametrize(
    ("steps", "keep", "want"),
    [
        ([((0,), (1,)), ((1,), (2,)), ((2,), (3,))], {3}, [(0,), (1,), (2,)]),  # chain
        ([((0,), (1,)), ((1,), (2,)), ((1,), (3,)), ((2, 3), (4,))], {4}, [(0,), (), (1,), (2, 3)]),  # branch
        ([((0,), (1, 9)), ((1,), (2,))], {2}, [(0, 9), (1,)]),  # unused second output dropped where written
        ([((0,), (1,)), ((1,), (2,)), ((2, 1), (3,))], {1, 3}, [(0,), (), (2,)]),  # a kept value is never dropped
        ([((0, 7), (1,)), ((1, 7), (2,))], {2}, [(0,), (1, 7)]),  # parameters: listed at their last read
    ],
)
def test_release_after(steps: list, keep: set[int], want: list[tuple[int, ...]]) -> None:
    assert [tuple(sorted(d)) for d in release_after(steps, keep)] == want


def _chain_probe(n: int) -> tuple[list[weakref.ref], list[list[bool]], Any]:
    """An op making a new tensor per step and recording, per step, which earlier step outputs are still alive."""
    refs: list[weakref.ref] = []
    alive: list[list[bool]] = []

    def op(x: torch.Tensor) -> torch.Tensor:
        alive.append([r() is not None for r in refs])
        y = x + 1
        refs.append(weakref.ref(y))
        return y

    return refs, alive, op


N = 6  # steps of the chain 1 -> 2 -> ... -> N + 1; at step k only the output of step k - 1 is still needed


def _check(alive: list[list[bool]], out: torch.Tensor) -> None:
    assert len(alive) == N
    for k, a in enumerate(alive):
        assert a == [False] * max(k - 1, 0) + [True] * min(k, 1), (k, a)
    assert float(out[0]) == N


def test_ppocrv6_program_frees_intermediates(monkeypatch: pytest.MonkeyPatch) -> None:
    _, alive, op = _chain_probe(N)
    monkeypatch.setitem(v6._OPS, "probe", op)
    prog = v6.Program.__new__(v6.Program)
    nn.Module.__init__(prog)
    prog.input_id, prog.output_id, prog.bufs, prog.consts = 1, N + 1, {}, {}
    prog.steps = [("probe", [k], {}, [k + 1]) for k in range(1, N + 1)]  # the setter recomputes the liveness plan
    _check(alive, prog._run(torch.zeros(1)))


def test_tflite_net_frees_intermediates(monkeypatch: pytest.MonkeyPatch) -> None:
    _, alive, op = _chain_probe(N)
    ops = [Op(code=0, inputs=(k,), outputs=(k + 1,), opts=None) for k in range(1, N + 1)]
    g = Graph(names=[], shapes=[], consts={}, ops=ops, inputs=[1], outputs=[N + 1])
    net = tflite.TfliteNet(g)
    monkeypatch.setattr(net, "_run", lambda o, env: op(env[o.inputs[0]]))
    (out,) = net._eager(torch.zeros(1))
    _check(alive, out)
