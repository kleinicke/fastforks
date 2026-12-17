"""pytest plugin (`-p segon`): prints each GPU golden check's primary error (mean, p99) and the bound; SEGON=1: the
cards list `fvm_conv`; SEGON=2: also `cutlass_conv` (the flowseek block tails on cutlass_conv), the undeclared-library check off (the cards do not declare it yet)."""
import os

import numpy as np

from fastforks._core import cards as _c

if os.environ.get("SEGON"):
    _o = _c.ModelCard.kernel_libs_on
    _x = ("fvm_conv", "cutlass_conv") if os.environ["SEGON"] == "2" else ("fvm_conv",)
    _c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), *_x)


def pytest_collection_modifyitems(items):
    for it in items:
        mod = it.module
        if getattr(mod, "_segon_wrapped", False) or not hasattr(mod, "gpu_parity"):
            continue
        mod._segon_wrapped = True
        real = mod.gpu_parity

        def parity(ref, mode, *a, real=real, mod=mod, **kw):
            err = real(ref, mode, *a, **kw)
            tol = mod.tolerance(ref, mode)
            print(f"\nPARITY {ref} {mode} seg={os.environ.get('SEGON', '0')} mean {float(np.mean(err)):.5g} p99 "
                  f"{float(np.percentile(err, 99)):.5g} (bound {tol.get('gpu_mean')} {tol.get('gpu_p99')})", flush=True)
            return err

        mod.gpu_parity = parity
        if os.environ.get("SEGON"):
            mod._declared_launches = lambda *a: None
