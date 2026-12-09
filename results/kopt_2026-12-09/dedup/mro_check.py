"""IgevMetal: every MPS runner of the 7 IGEV families keeps its geometry / GRU classes and non-exportable module."""
import importlib

from fastforks.stereo._runner import IgevMetal, Runner

for m, gru in {"great_igev": 1, "igev_stereo": 1, "monster": 1, "monster_plusplus": 1, "igev_plusplus": 1,
               "mocha_stereo": 0, "selective_igev": 0}.items():
    mod = importlib.import_module(f"fastforks.stereo.models.{m}.model")
    c = mod.RUNNERS.get("metal_kernels") or next(v for v in mod.RUNNERS.values() if v.__name__ == "MetalKernels")
    geo = importlib.import_module(f"fastforks.stereo.models.{m}.net.geometry").FastGeoEncodingVolume
    upd = importlib.import_module(f"fastforks.stereo.models.{m}.net.update").ConvGRU
    assert issubclass(c, IgevMetal) and c.geo is geo and c.gru is (upd if gru else None), m
    assert c.module is Runner.module and c.__mro__[2] is mod.Portable, (m, c.__mro__)
    print(m, "ok", [k.__name__ for k in c.__mro__[:4]])
