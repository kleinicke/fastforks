"""CLIPSeg's network under transformers' names, which the checkpoint uses; the image forward is in `model.py`."""

from __future__ import annotations

from types import MappingProxyType

from torch import nn

from fastforks.shared.hf_net import Config, Network, clip


class _Decoder(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        d, vision, stages = c.reduce_dim, c.vision_config, len(c.extract_layers)
        self.conditional_layer = c.conditional_layer
        self.film_mul = nn.Linear(c.projection_dim, d)
        self.film_add = nn.Linear(c.projection_dim, d)
        k = vision.patch_size // 4
        self.transposed_convolution = nn.Sequential(
            nn.Conv2d(d, d, 3, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(d, d // 2, k, k),
            nn.ReLU(),
            nn.ConvTranspose2d(d // 2, 1, k, k),
        )
        self.reduces = nn.ModuleList(nn.Linear(vision.hidden_size, d) for _ in range(stages))
        sizes = {"hidden_size": d, "num_attention_heads": c.decoder_num_attention_heads}
        sizes["intermediate_size"] = c.decoder_intermediate_size
        layer = Config(**{**vars(vision), **sizes, "hidden_act": "relu"})
        self.layers = nn.ModuleList(clip.Layer(layer) for _ in range(stages))


class ClipSeg(Network):
    """CLIP with a light decoder over three of its vision layers (the "refined" checkpoint's upsampling head)."""

    DEFAULTS = MappingProxyType(
        {"projection_dim": 512, "text_config": clip.TEXT, "vision_config": {**clip.VISION, "patch_size": 16}}
    )
    UNUSED = tuple(f"clip.{k}" for k in clip.Clip.UNUSED)

    def __init__(self, config: Config) -> None:  # noqa: D107
        super().__init__()
        self.config = config
        self.clip = clip.Clip(config)
        self.decoder = _Decoder(config)
