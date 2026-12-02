"""Constants of the RT-DETR-style networks (RT-DETRv2, D-FINE), importable without PyTorch."""

BN_EPS = 1e-5  # fixed: `nn.BatchNorm2d` / `FrozenBatchNorm2d` default
LN_EPS = 1e-5  # fixed: `nn.LayerNorm` default
POS_TEMPERATURE = 10000.0  # fixed: HybridEncoder `pe_temperature`
ANCHOR_SIZE = 0.05  # fixed: decoder `_generate_anchors` grid_size (doubles per level)
VALID_EPS = 1e-2  # fixed: decoder `eps` of the anchor validity mask
HEADS = 8
