"""MaxViT: the timm network with the variant's weights, run through `fastforks._optimize`."""

from fastforks.shared import libnet


class Kernels(libnet.CNNKernels):
    """MaxViT warms each fixed crop and batch on its first eager request (as CoAtNet, timm's same `MaxxVit` class)."""

    _graph_capture_warmup = False


RUNNERS = {
    "portable": libnet.Portable,
    "kernels": Kernels,
    "portable_mlx": libnet.Mlx,
    "kernels_mlx": libnet.Mlx,
}
