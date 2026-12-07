"""pytest plugin (`-p segon`): prints each GPU golden check's primary error (mean, p99) and the bound; SEGON=lib,lib:
the cards also list these libraries (e.g. `fastbb`: flowseek's fp16 ViT), the undeclared-library check off (the cards
do not declare them yet)."""
import os

import numpy as np

from fastforks._core import cards as _c

if os.environ.get("SEGON"):
    _o = _c.ModelCard.kernel_libs_on
    _x = tuple(os.environ["SEGON"].split(","))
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
        if hasattr(mod, "gpu_errors"):  # the rows the assertions check, printed before them
            real_e = mod.gpu_errors

            def errors(ref, mode, *a, real_e=real_e, **kw):
                q = real_e(ref, mode, *a, **kw)
                for k, (mean, p99, bm, bp) in q["rows"].items():
                    print(f"\nERRORS {ref} {mode} seg={os.environ.get('SEGON', '0')} {k} mean {mean:.5g} p99 {p99:.5g} "
                          f"(bound {bm} {bp})", flush=True)
                return q

            mod.gpu_errors = errors
        if os.environ.get("SEGON"):
            mod._declared_launches = lambda *a: None
