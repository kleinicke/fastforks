"""Vendored from yyfz/Pi3 9fa3ddb (BSD-3-Clause, see ../LICENSE).

`pi3.py` (= `pi3/models/pi3.py`), `layers/{attention,block,transformer_head,camera_head}.py` and `dinov2/`
(hub, layers, models); changes: `pi3.py` without `PyTorchModelHubMixin` and with `homogenize_points` inlined,
upstream's
`layers/pos_embed.py` (Naver, CC BY-NC-SA 4.0) is not vendored: the 2-D RoPE is `layers/rope.py` (Meta, Apache-2.0,
the file Depth Anything 3 ships; see ../LICENSE-Apache-2.0), the linear patch head is rewritten (`PatchHead`), and the Pi3X-only tails of
`layers/attention.py` (`PRopeFlashAttention`) and `layers/block.py` (`PoseInjectBlock`) are cut.

Definitions of upstream that nothing here uses are left out.
"""
