"""Patch-aligned network resolution used by Pi3 and Pi3X."""

import math

PATCH = 14


def network_size(h: int, w: int, pixel_limit: int) -> tuple[int, int]:
    """Upstream `load_images_as_tensor`: the largest multiple-of-14 size of about `pixel_limit` pixels."""
    s = math.sqrt(pixel_limit / (w * h))
    wt, ht = w * s, h * s
    max_patches = pixel_limit // PATCH**2
    k = min(max_patches, max(1, round(wt / PATCH)))
    m = min(max_patches, max(1, round(ht / PATCH)))
    while (k * PATCH) * (m * PATCH) > pixel_limit:
        if k / m > wt / ht:
            k -= 1
        else:
            m -= 1
    return m * PATCH, k * PATCH
