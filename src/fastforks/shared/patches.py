"""Patch layouts shared by vision transformers in inference mode."""

import torch


def patch_rows(image: torch.Tensor, patch: int) -> torch.Tensor:
    """Pack complete NCHW patches for a flattened convolution weight, casting directly into the FP16 rows."""
    b, c, h, w = image.shape
    if patch <= 0 or h % patch or w % patch:
        msg = "Expected an image tiled by complete square patches"
        raise ValueError(msg)
    gh, gw = h // patch, w // patch
    src = image.reshape(b, c, gh, patch, gw, patch).permute(0, 2, 4, 1, 3, 5)
    return (
        torch.empty(src.shape, dtype=torch.float16, device=image.device).copy_(src).view(b, gh * gw, c * patch * patch)
    )


def positioned_tokens(
    patches: torch.Tensor, cls: torch.Tensor, position: torch.Tensor, registers: torch.Tensor | None = None
) -> torch.Tensor:
    """Position cls and patches, inserting register tokens outside the position grid."""
    b, n, c = patches.shape
    cls = cls.expand(b, -1, -1)
    if registers is None:
        tokens = torch.cat((cls, patches), 1)
        if tokens.dtype == position.dtype:
            return tokens.add_(position)
        return tokens + position
    regs = registers.expand(b, -1, -1)
    if torch.is_grad_enabled() or not (patches.dtype == cls.dtype == position.dtype == regs.dtype):
        tokens = torch.cat((cls, patches), 1) + position
        return torch.cat((tokens[:, :1], regs, tokens[:, 1:]), 1)
    start = 1 + regs.shape[1]
    result = patches.new_empty((b, n + start, c))
    torch.add(cls, position[:, :1], out=result[:, :1])
    result[:, 1:start].copy_(regs)
    torch.add(patches, position[:, 1:], out=result[:, start:])
    return result
