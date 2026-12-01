"""siglip2 on Apple MLX, NumPy in and out: imports no torch on a warm conversion cache."""

from fastforks.shared.libnet import features_mlx

RUNNERS = {"portable_mlx": features_mlx.MlxPortable}
