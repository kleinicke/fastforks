"""Numerical checks in the tile sweep need independent results even with one scratch tensor."""

import pytest
import torch

import call_sweep


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_sweep_compares_reused_output_before_overwrite(monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype) -> None:
    monkeypatch.setattr(call_sweep, "_time", lambda variants: dict.fromkeys(variants, 1.0))
    scratch = torch.empty(4, dtype=dtype)

    def rejected() -> torch.Tensor:
        msg = "unsupported shape"
        raise ValueError(msg)

    variants = {
        "ff0": lambda: scratch.fill_(2),
        "ff1": lambda: scratch.fill_(3),
        "ff2": rejected,
        "ff3": lambda: scratch.fill_(5),
    }
    sweep = call_sweep.Sweep()
    sweep._record("case", {}, variants, "ff1")
    assert sweep.rows["case"]["err"] == {"ff0": 1.0, "ff1": 0.0, "ff2": "unsupported shape", "ff3": 2.0}
    assert "ff2" not in sweep.rows["case"]["ms"]


def test_sweep_keeps_sub_decimal_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(call_sweep, "_time", lambda variants: dict.fromkeys(variants, 1.0))
    scratch = torch.empty(1, dtype=torch.float16)
    variants = {"ff0": scratch.zero_, "ff1": lambda: scratch.fill_(2**-20)}
    sweep = call_sweep.Sweep()
    sweep._record("case", {}, variants, "ff0")
    assert sweep.rows["case"]["err"]["ff1"] == 2**-20
