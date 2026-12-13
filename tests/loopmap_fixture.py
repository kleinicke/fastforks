"""Reproducible, untrained LoopMap parameters for upstream comparison only."""

from collections.abc import Callable

import torch
from torch import nn


def seeded_loopmap(build: Callable[[], nn.Module]) -> nn.Module:
    """Exercise all layers, including refinement, without distributing or requesting Meta's checkpoint."""
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(127)
        model = build().eval()
        for name, parameter in model.named_parameters():
            if name.endswith(".gamma"):
                parameter.fill_(0.1)
        # Activate the recurrent branch and put the initial camera away from a singularity.
        projection = model.get_submodule("token_fusion")
        assert isinstance(projection, nn.Linear)
        projection.weight.add_(torch.randn_like(projection.weight) * 0.05)
        head = [layer for layer in model.get_submodule("camera_head").modules() if isinstance(layer, nn.Linear)][-1]
        assert head.bias is not None
        head.bias[3] += 1
        head.bias[7:9] += 1
        return model
