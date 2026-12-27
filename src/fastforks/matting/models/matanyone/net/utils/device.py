# Vendored from pq-yang/MatAnyone e5ddc534c1fff9bb9e54cf476095d29071b7cb4f, matanyone/utils/device.py (S-Lab License 1.0, ../../LICENSE).
# fastforks: imports `matanyone.*` -> the vendored `fastforks.matting.models.matanyone.net.*`; other changes are marked `fastforks:`.
import torch

def get_default_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_built() and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

import contextlib
@contextlib.contextmanager
def safe_autocast(enabled=True):
    device = get_default_device()
    if device.type in ["cuda", "cpu"]:
        with torch.amp.autocast(device_type=device.type, enabled=enabled):
            yield
    else:
        yield  # MPS or other unsupported backends skip autocast
