"""pytest plugin (`-p cnt`): counts mask_up.classify / sigmoid_rows calls and prints them at the end."""
from fastforks.kernels import mask_up

N = {"classify": 0, "sigmoid_rows": 0}
for _k in N:
    def _w(*a, _f=getattr(mask_up, _k), _k=_k, **kw):
        N[_k] += 1
        return _f(*a, **kw)
    setattr(mask_up, _k, _w)


def pytest_sessionfinish(session):
    print(f"\nCALLS {N}", flush=True)
