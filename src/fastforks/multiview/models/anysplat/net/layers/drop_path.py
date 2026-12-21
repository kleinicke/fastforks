# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/layers/drop.py

# fastforks: re-export the identical DINOv2 layer to keep the original import path and a single implementation.
from fastforks.shared.depth_anything_v2.net.dinov2_layers.drop_path import DropPath, drop_path

__all__ = ["DropPath", "drop_path"]
