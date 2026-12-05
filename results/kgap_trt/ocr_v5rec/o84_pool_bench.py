"""v5 HGNet rec pools: PyTorch vs fvm_conv maxpool / avgpool (bitwise + us)."""
import statistics, torch
import torch.nn.functional as F
from fastforks._optimize import conv_ops
from fastforks.kernels import fvm_conv
fvm_conv.load(torch.device("cuda"))
CL = torch.channels_last
def t(f, n=30):
    for _ in range(5): f()
    ts = []
    for _ in range(5):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(n): f()
        b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) / n * 1e3)
    return statistics.median(ts)
torch.manual_seed(0)
x = torch.relu(torch.randn(6, 32, 24, 1344, device="cuda")).half().contiguous(memory_format=CL)
ref = lambda: F.max_pool2d(F.pad(x, (0, 1, 0, 1)), 2, 1)
new = lambda: conv_ops.maxpool(x, (2, 2), (1, 1), (1, 1))[:, :, 1:, 1:]
print(f"maxpool stem: torch {t(ref):.1f} us, fvm {t(new):.1f} us, bitwise {torch.equal(ref(), new())}, shape {tuple(new().shape)}")
x = torch.randn(6, 2048, 3, 672, device="cuda").half().contiguous(memory_format=CL)
ref = lambda: F.avg_pool2d(x, (3, 2))
new = lambda: conv_ops.avgpool(x, (3, 2), (3, 2), (0, 0))
a, b = ref(), new()
print(f"avgpool: torch {t(ref):.1f} us, fvm {t(new):.1f} us, bitwise {torch.equal(a, b)}, maxdiff {(a.float()-b.float()).abs().max():.3g}, ndiff {(a != b).sum().item()}")
