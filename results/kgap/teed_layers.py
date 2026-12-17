"""Per-conv CUDA time of TED at the 1080x1920 bench detect size, NCHW vs channels-last (fp16, cuDNN).

python results/kgap/teed_layers.py
"""

from __future__ import annotations

import torch
from torch import nn

from fastforks import edges
from fastforks._core.bench import BenchSize, bench_inputs


def timed(fn, n: int = 50) -> float:
    """Median CUDA ms of `fn()`."""
    for _ in range(5):
        fn()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return sorted(ts)[n // 2]


def main() -> None:
    """Print one row per conv."""
    m = edges.load("teed", mode="portable", device="cuda")
    runner = m._runner  # noqa: SLF001
    net = runner.net
    (image,), _ = bench_inputs(m, BenchSize(1080, 1920))
    from fastforks.edges._ops import to_detect  # noqa: PLC0415

    x = to_detect(image, runner.ctx.params.short_side).half()
    print("detect input", tuple(x.shape))
    inputs = {}

    def keep(name):
        def hook(mod, i, o):
            inputs.setdefault(name, i[0].detach().clone())

        return hook

    hooks = [
        mod.register_forward_hook(keep(name))
        for name, mod in net.named_modules()
        if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d))
    ]
    with torch.inference_mode():
        net(x)
    for h in hooks:
        h.remove()
    tot = [0.0, 0.0]
    with torch.inference_mode():
        for name, mod in net.named_modules():
            if name not in inputs:
                continue
            xi = inputs[name]
            t_nchw = timed(lambda: mod(xi))
            mod_cl = type(mod).__new__(type(mod))
            mod_cl.__dict__ = dict(mod.__dict__)
            mod_cl._parameters = {
                k: (
                    None
                    if v is None
                    else nn.Parameter(v.contiguous(memory_format=torch.channels_last) if v.dim() == 4 else v)
                )
                for k, v in mod._parameters.items()
            }
            xc = xi.contiguous(memory_format=torch.channels_last)
            t_cl = timed(lambda: mod_cl(xc))
            tot[0] += t_nchw
            tot[1] += t_cl
            print(
                f"{name:32s} {str(tuple(xi.shape)):22s} {mod.__class__.__name__:16s} g{mod.groups:<3d} "
                f"NCHW {t_nchw:.4f}  CL {t_cl:.4f}"
            )
    print(f"total NCHW {tot[0]:.3f}  CL {tot[1]:.3f}")


if __name__ == "__main__":
    main()
