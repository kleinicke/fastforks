"""PARSeq on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.ocr._runner import Runner

from .params import CHARSET, IMAGE, Params

if TYPE_CHECKING:
    from fastforks.ocr._runner import Context

LAYOUT = "parseq-v1"  # the layout of `model.py`'s conversion: the same cache file


def _to_input(image: np.ndarray) -> np.ndarray:
    """`[1, 3, H, W]` RGB uint8 (or float in [0, 1]) -> `[1, 3, 32, 128]` float32 in `[-1, 1]` (Pillow bicubic)."""
    from PIL import Image  # noqa: PLC0415

    x = image if image.dtype == np.uint8 else np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
    if tuple(x.shape[-2:]) != IMAGE:
        hwc = np.ascontiguousarray(x[0].transpose(1, 2, 0))
        resized = Image.fromarray(hwc).resize((IMAGE[1], IMAGE[0]), Image.Resampling.BICUBIC)
        x = np.asarray(resized).transpose(2, 0, 1)[None]
    return (x.astype(np.float32) / 255.0 - 0.5) / 0.5


class MlxPortable(Runner):
    """The encoder and the key / value cached decoding of `mlx_net`, converted once into the cache."""

    arrays = "numpy"
    Params = Params
    dtypes = ("float32", "float16")
    batch = None

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint)."""
        super().__init__(ctx)
        from fastforks._core.mlx import convert_cached, request_cache  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        p = ctx.params

        def build() -> tuple[dict, dict]:
            return mlx_net.prepare(ctx.state_arrays(), p.dim), {}

        found = convert_cached(ctx, LAYOUT, build, dtype=ctx.dtype, sources=mlx_net.SOURCES)
        self.mlx = mlx_net.MlxParseq(found.arrays, p.dim, p.enc_heads, p.dec_heads)
        request_cache(self, 128)

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray | list[str]]:  # ty: ignore[invalid-method-override] - an array runner
        """The text of a `[1, 3, H, W]` RGB crop (one line), as one quad over the whole image."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        logits = self.mlx(mx.array(_to_input(image)))
        mx.eval(logits)
        z = np.array(logits.astype(mx.float32))[0]
        z = np.exp(z - z.max(-1, keepdims=True))
        probs = z / z.sum(-1, keepdims=True)
        ids, p = probs.argmax(-1), probs.max(-1)
        ids_l = ids.tolist()
        end = ids_l.index(0) if 0 in ids_l else len(ids_l)  # the text stops at the first end token
        text = "".join(CHARSET[i - 1] for i in ids_l[:end])
        h, w = image.shape[-2:]
        box = np.array([[[0, 0], [w, 0], [w, h], [0, h]]], np.float32)
        return {"boxes": box, "texts": [text], "scores": np.array([p[: end + 1].mean()], np.float32)}


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
