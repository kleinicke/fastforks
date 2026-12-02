"""XFeat's parameters (no PyTorch: the MLX runner imports this)."""

from __future__ import annotations

from dataclasses import dataclass

# upstream modules/lighterglue.py `default_conf_xfeat` (kornia LightGlue; `add_laf`, `scale_coef` are kornia-only, off)
LIGHTERGLUE = {
    "input_dim": 64,
    "descriptor_dim": 96,
    "add_scale_ori": False,
    "n_layers": 6,
    "num_heads": 1,
    "flash": True,
    "mp": False,
    "depth_confidence": -1,
    "width_confidence": 0.95,
    "filter_threshold": 0.1,
}


@dataclass(frozen=True)
class Params:
    """Variant parameters and load options."""

    matcher: str  # "mnn" (mutual nearest neighbours) or "lighterglue"
    detection_threshold: float  # upstream default 0.05
    max_keypoints: int  # per image (upstream `top_k`)
    long_side: int  # longest side the features are detected at; 0 = the input size (upstream)
