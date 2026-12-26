"""PiDiNet (controlnet_aux `pidi`), vendored.

Definitions of upstream that nothing here uses are left out.
"""

from .pidinet import PiDiNet, config_model, nets, pidinet

__all__ = ["PiDiNet", "config_model", "nets", "pidinet"]
