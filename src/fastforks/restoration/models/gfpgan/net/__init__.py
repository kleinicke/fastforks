"""GFPGAN network (vendored, the clean architecture without compiled StyleGAN2 ops).

Definitions of upstream that nothing here uses are left out.
"""

from .gfpganv1_clean_arch import GFPGANv1Clean

__all__ = ["GFPGANv1Clean"]
