"""TripoSR golden from the authors' code (github.com/VAST-AI-Research/TripoSR @ `REF_COMMIT`, unpatched).

Reference: `TSR.forward` (DINO ViT image tokenizer, triplane transformer backbone, post-processor) on CPU float32 for
the `chair.png` example prepared as upstream's `run.py` does (`resize_foreground(.., 0.85)` composited on grey 0.5;
stored as `input`). The golden is the triplane scene code `[1, 3, 40, 64, 64]`; the mesh (marching cubes of the
decoder's density) is checked against upstream in `tests/test_multiview_triposr.py` and the parity record. Run with
upstream's dependencies on the path (ref-venvs/triposr: omegaconf, rembg, trimesh, torchmcubes shim).

Upstream pins transformers 4.35; with a newer one the ViT checkpoint keys are renamed on load and the position-embedding
interpolation of 4.35 (scale factor with the `+ 0.1` offset) is restored.

    FASTFORKS_GOLDEN_PATH=... python tools/golden/triposr.py <TripoSR clone> <config.yaml> <model.ckpt>
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from _common import reference_tree, write
from PIL import Image

UPSTREAM = "https://github.com/VAST-AI-Research/TripoSR"
REF_COMMIT = "107cefdc244c39106fa830359024f6a2f1c78871"
RENAMES = [
    (r"\.encoder\.layer\.(\d+)\.attention\.attention\.(query|key|value)\.", lambda m: f".layers.{m[1]}.attention.{m[2][0]}_proj."),  # noqa: E501
    (r"\.encoder\.layer\.(\d+)\.attention\.output\.dense\.", r".layers.\1.attention.o_proj."),
    (r"\.encoder\.layer\.(\d+)\.intermediate\.dense\.", r".layers.\1.mlp.fc1."),
    (r"\.encoder\.layer\.(\d+)\.output\.dense\.", r".layers.\1.mlp.fc2."),
    (r"\.encoder\.layer\.(\d+)\.", r".layers.\1."),
]  # fmt: skip


def interpolate_435(self, embeddings, height, width):  # noqa: ANN001, ANN201 - transformers 4.35's ViT method
    n_patch, n = embeddings.shape[1] - 1, self.position_embeddings.shape[1] - 1
    if n_patch == n and height == width:
        return self.position_embeddings
    cls, pos = self.position_embeddings[:, 0], self.position_embeddings[:, 1:]
    dim = embeddings.shape[-1]
    h0, w0 = height // 16 + 0.1, width // 16 + 0.1
    pos = pos.reshape(1, int(math.sqrt(n)), int(math.sqrt(n)), dim).permute(0, 3, 1, 2)
    pos = F.interpolate(pos, scale_factor=(h0 / math.sqrt(n), w0 / math.sqrt(n)), mode="bicubic", align_corners=False)
    return torch.cat((cls.unsqueeze(0), pos.permute(0, 2, 3, 1).reshape(1, -1, dim)), dim=1)


def rename(key: str) -> str:
    for a, b in RENAMES:
        new = re.sub(a, b, key)
        if new != key:
            return new
    return key


def main() -> None:
    clone, config, ckpt = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    sys.path.insert(0, str(reference_tree(clone, REF_COMMIT)))
    import transformers.models.vit.modeling_vit as vit  # noqa: PLC0415
    from omegaconf import OmegaConf  # noqa: PLC0415
    from tsr.system import TSR  # noqa: PLC0415 - upstream's package
    from tsr.utils import resize_foreground  # noqa: PLC0415

    vit.ViTEmbeddings.interpolate_pos_encoding = interpolate_435
    cfg = OmegaConf.load(config)
    OmegaConf.resolve(cfg)
    net = TSR(cfg)
    state = {rename(k): v for k, v in torch.load(ckpt, map_location="cpu", weights_only=True).items()}
    print(net.load_state_dict(state, strict=False))
    net.eval()

    rgba = resize_foreground(Image.open(clone / "examples" / "chair.png").convert("RGBA"), 0.85)
    a = np.asarray(rgba).astype(np.float32) / 255.0
    view = ((a[..., :3] * a[..., 3:4] + (1 - a[..., 3:4]) * 0.5) * 255.0).astype(np.uint8)
    with torch.no_grad():
        planes = net([view], device="cpu")
    write(
        "triposr@1",
        {"input": view.astype(np.float32), "triplane": planes.numpy()},
        family="triposr",
        upstream=f"{UPSTREAM}@{REF_COMMIT}",
        patch=None,
        settings=(
            f"CPU float32, TSR.forward scene code of examples/chair.png prepared as run.py (resize_foreground 0.85, grey "  # noqa: E501
            f"background; stored as input), transformers ViT keys renamed + 4.35 position "
            f"interpolation, torch {torch.__version__}"
        ),
        task="multiview",
    )
    print(
        f"triposr: triplane {tuple(planes.shape)}, |max| {planes.abs().max():.1f}, median |v| {planes.abs().median():.3f}"  # noqa: E501
    )


if __name__ == "__main__":
    main()
