"""Docling DocumentFigureClassifier: the Hugging Face -> timm EfficientNet-B0 key mapping."""

from __future__ import annotations

import pytest
import torch

from fastforks.classification.models.document_figure.model import _stage_block, timm_state_dict

timm = pytest.importorskip("timm")  # the vision group; CI installs only the dev and cpu groups


def test_stage_block():
    assert [_stage_block(i) for i in (0, 1, 2, 3, 15)] == [(0, 0), (1, 0), (1, 1), (2, 0), (6, 0)]
    with pytest.raises(KeyError):
        _stage_block(16)


def test_mapping_covers_timm_keys():
    """Every timm key of the network comes from one HF-named key of the same shape (a synthetic checkpoint)."""
    net = timm.create_model("tf_efficientnet_b0", pretrained=False, num_classes=26)
    inv = {
        "conv_stem.": "efficientnet.embeddings.convolution.",
        "bn1.": "efficientnet.embeddings.batchnorm.",
        "conv_head.": "efficientnet.encoder.top_conv.",
        "bn2.": "efficientnet.encoder.top_bn.",
    }
    sd = {}
    flat = 0
    for stage, n in enumerate((1, 2, 2, 3, 3, 4, 1)):
        for block in range(n):
            pre = f"efficientnet.encoder.blocks.{flat}."
            for k, v in net.state_dict().items():
                if k.startswith(f"blocks.{stage}.{block}."):
                    rest = k.split(".", 3)[3]
                    names = (
                        {
                            "conv_dw": "depthwise_conv.depthwise_conv",
                            "bn1": "depthwise_conv.depthwise_norm",
                            "conv_pw": "projection.project_conv",
                            "bn2": "projection.project_bn",
                        }
                        if stage == 0
                        else {
                            "conv_pw": "expansion.expand_conv",
                            "bn1": "expansion.expand_bn",
                            "conv_dw": "depthwise_conv.depthwise_conv",
                            "bn2": "depthwise_conv.depthwise_norm",
                            "conv_pwl": "projection.project_conv",
                            "bn3": "projection.project_bn",
                        }
                    )
                    head, _, tail = rest.partition(".")
                    if head == "se":
                        t1, _, t2 = tail.partition(".")
                        sd[f"{pre}squeeze_excite.{ {'conv_reduce': 'reduce', 'conv_expand': 'expand'}[t1] }.{t2}"] = v
                    else:
                        sd[f"{pre}{names[head]}.{tail}"] = v
            flat += 1
    for k, v in net.state_dict().items():
        if not k.startswith("blocks."):
            sd[next((inv[p] + k[len(p) :] for p in inv if k.startswith(p)), k)] = v
    out = timm_state_dict(sd)
    assert set(out) == set(net.state_dict())
    assert all(out[k].shape == v.shape for k, v in net.state_dict().items())
    assert isinstance(out["classifier.weight"], torch.Tensor)
