"""`_core.torch_ops`: a model call's stand-ins for `torch.nn.functional`, seen by every module that calls them."""

import threading

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.half import half_weights
from fastforks._core.torch_ops import ops_of, swapped


def _counted(calls: list[str]) -> dict:
    def layer_norm(x, *_args, **_kwargs):
        calls.append("norm")
        return x + 1

    def attention(query, *_args, **_kwargs):
        calls.append("attention")
        return query

    return {"layer_norm": layer_norm, "scaled_dot_product_attention": attention}


def test_modules_reach_the_stand_ins() -> None:
    calls: list[str] = []
    norm, attention = torch.nn.LayerNorm(8), torch.nn.MultiheadAttention(8, 2).eval()
    x = torch.randn(3, 1, 8)
    with swapped(_counted(calls)):
        assert torch.equal(norm(x), x + 1)
        attention(x, x, x, need_weights=False)
        torch._C._nn.scaled_dot_product_attention(x, x, x)  # as in `torch.fx`'s code
    assert calls == ["norm", "attention", "attention"]
    norm(x)
    assert len(calls) == 3


@pytest.mark.parametrize("batch_first", [True, False])
def test_encoder_layers_reach_the_stand_ins(batch_first: bool) -> None:  # noqa: FBT001
    """PyTorch's fast path of encoder layers calls no function of `torch.nn.functional`: off, the same result."""
    layer = torch.nn.TransformerEncoderLayer(64, 4, 96, dropout=0.0, batch_first=batch_first).eval()
    x, calls, linear = torch.randn(2, 9, 64), [], F.linear
    with torch.inference_mode():
        want = layer(x)
        with swapped({"linear": lambda *a: calls.append("linear") or linear(*a)}):
            torch.testing.assert_close(layer(x), want)
    assert len(calls) == 4  # the queries, keys and values as one, the output, two of the MLP
    assert torch.backends.mha.get_fastpath_enabled()


def test_names_come_back_after_errors_and_nested_calls() -> None:
    names = [(m, n) for m in (F, torch._C._nn) for n in _counted([]) if hasattr(m, n)]
    before = [getattr(m, n) for m, n in names]
    with pytest.raises(RuntimeError), swapped(_counted([])), swapped(_counted([])):
        raise RuntimeError
    assert [getattr(m, n) for m, n in names] == before


def test_other_threads_keep_pytorchs_functions() -> None:
    calls: list[str] = []
    x, out = torch.randn(3, 8), []
    with swapped(_counted(calls)):
        thread = threading.Thread(target=lambda: out.append(F.layer_norm(x, (8,))))
        thread.start()
        thread.join()
    assert not calls
    assert torch.equal(out[0], F.layer_norm(x, (8,)))


def test_libraries_name_functions_pytorch_has() -> None:
    libs = ["torch_ln", "flash_hacc", "vit_gemm", "fvm_conv", "torch_resize"]
    ops = ops_of(libs, every=True)
    names = {"layer_norm", "rms_norm", "scaled_dot_product_attention", "linear"}
    assert set(ops) == names | {"max_pool2d", "avg_pool2d", "adaptive_avg_pool2d", "interpolate"}
    assert set(ops) - set(ops_of(libs)) == {"linear"}  # `fuse_linears` has the `nn.Linear`s of eager models
    assert all(callable(getattr(F, n)) for n in ops)


def test_half_weights_take_the_packed_projection() -> None:
    """fp16 rows with fp32 `in_proj_weight` would leave every `nn.MultiheadAttention` to autocast's casts."""
    net = torch.nn.TransformerEncoderLayer(16, 2, batch_first=True)
    half_weights(net)
    attention = net.self_attn
    assert attention.in_proj_weight.dtype is attention.in_proj_bias.dtype is torch.float16
    assert attention.out_proj.weight.dtype is net.linear1.weight.dtype is torch.float16


@pytest.mark.gpu
def test_graphs_replay_what_eager_calls_compute() -> None:
    """Ours and PyTorch's kernels round differently: a model with graphs runs ours for every size."""
    net = torch.nn.TransformerEncoderLayer(64, 2, batch_first=True, device="cuda", dtype=torch.float16).eval()
    with torch.inference_mode(), swapped(ops_of(["torch_ln", "flash_hacc"], every=True)):
        for tokens in (1, 50, 700):
            x = torch.randn(1, tokens, 64, device="cuda").half()
            want = net(x, src_key_padding_mask=torch.zeros(1, tokens, dtype=torch.bool, device="cuda"))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                got = net(x, src_key_padding_mask=torch.zeros(1, tokens, dtype=torch.bool, device="cuda"))
            got.zero_()
            graph.replay()
            assert torch.equal(got, want), tokens


@pytest.mark.gpu
def test_max_pool_is_pytorchs() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    maps = torch.randn(2, 16, 13, 10, device="cuda").half()
    pools = [torch.nn.MaxPool2d(2), torch.nn.MaxPool2d(3, 2, 1), torch.nn.MaxPool2d((3, 2), (2, 1), ceil_mode=True)]
    pools += [torch.nn.MaxPool2d(3, 1, 1, dilation=2), torch.nn.MaxPool2d(2, return_indices=True)]
    for x in (maps, maps.to(memory_format=torch.channels_last), maps[:, :9], maps.float()):
        for pool in pools:
            want = pool(x)
            with torch.inference_mode(), swapped(ops_of(["fvm_conv"])):
                got = pool(x)
            torch.testing.assert_close(got, want, rtol=0, atol=0)
    with torch.inference_mode(), swapped(ops_of(["fvm_conv"])):
        assert F.max_pool2d(maps.to(memory_format=torch.channels_last), 2, stride=[]).shape == (2, 16, 6, 5)


@pytest.mark.gpu
def test_linear_takes_what_pytorchs_takes() -> None:
    """The kernel reads a bias as packed values: one of another shape, stride or address goes to PyTorch."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    x, w = torch.randn(64, 512, device="cuda").half(), torch.randn(512, 512, device="cuda").half()
    buf = torch.randn(1024, 2, device="cuda").half()
    biases = [None, buf[0, :1].expand(512), buf[0, :1], buf[:512, 0], buf.view(-1)[:512], buf.view(-1)[1:513]]
    shifted = torch.empty(512 * 512 + 1, device="cuda", dtype=torch.float16)[1:].view(512, 512).copy_(w)
    cases = [(x, w, b) for b in biases] + [(x, shifted, None), (x.repeat(400, 1), w[0], None)]
    ops = ops_of(["fvm_conv", "torch_ln"], every=True)
    for args in cases:
        want = F.linear(*(None if t is None else t.float() for t in args))
        with torch.inference_mode(), swapped(ops):
            got = F.linear(*args)
        torch.testing.assert_close(got.float(), want, rtol=0, atol=0.15)
    with torch.inference_mode(), torch.autocast("cuda", torch.float16), swapped(ops):
        got = F.linear(x, w, buf[:512, 0].float())  # autocast's own cast
        torch.testing.assert_close(got.float(), F.linear(x, w, buf[:512, 0]).float(), rtol=0, atol=0.15)
        assert F.linear(x.float().cpu(), w.float().cpu()).device.type == "cpu"


@pytest.mark.gpu
def test_attention_takes_grouped_queries() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    q, k = torch.randn(1, 8, 32, 64, device="cuda"), torch.randn(1, 2, 1024, 64, device="cuda")
    for a, b in ((q, k), (q.half(), k.half())):
        want = F.scaled_dot_product_attention(a, b, b, enable_gqa=True)
        with torch.inference_mode(), swapped(ops_of(["flash_hacc"], every=True)):
            got = F.scaled_dot_product_attention(a, b, b, enable_gqa=True)
        torch.testing.assert_close(got, want)
