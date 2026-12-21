"""rtmpose-family GPU golden errors (mean, p99 per output) without asserting, per head variant.
usage: golden_stats.py MODE -k EXPR   (MODE 0: PAD_HEAD off, 1: all head convs, 2: only convs with out % 8 != 0)"""
import sys
import pytest
import torch
from fastforks.pose.models.rtmpose import model as rm

mode = int(sys.argv[1])
rm.PAD_HEAD = mode > 0
if mode == 2:
    full = rm._pad_head

    def odd_only(head):
        keep = [(m, m.out_channels) for m in head.modules() if isinstance(m, torch.nn.Conv2d)]
        sub = torch.nn.ModuleList([m for m, k in keep if k % 8])
        full(sub)

    rm._pad_head = odd_only


class Stats:
    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, session, config, items):
        tg = next(m for n, m in sys.modules.items() if n.endswith("test_golden"))
        orig = tg.gpu_errors

        def wrapped(ref, mode_, want, got):
            q = orig(ref, mode_, want, got)
            print(f"\nSTAT mode={mode} {ref} " + " ".join(f"{k}:mean={v[0]:.4f},p99={v[1]:.4f}(bounds {v[2]},{v[3]})" for k, v in q["rows"].items()), flush=True)
            return q

        tg.gpu_errors = wrapped


sys.exit(pytest.main(["tests/test_golden.py::test_gpu", "-k", sys.argv[3], "-m", "gpu", "--slow", "-p", "no:cacheprovider", "-s", "-q"], plugins=[Stats()]))
