"""MLX runs without torch (docs/plans/torch-free.md, step 1): torch stays installed, but never imported.

- Importing `fastforks` and every task package imports no torch (fast, no GPU).
- `TORCH_FREE`: the refs whose MLX runners compute on NumPy arrays (`Runner.arrays = "numpy"`); their model modules
  import without torch. A family joins by porting its MLX runners (see the plan) and adding a ref here.
- `test_mlx_without_torch`: each of those refs, in a subprocess that cannot import torch, with a warm MLX conversion
  cache and NumPy outputs, is within the golden's GPU tolerances (`test_golden._check`).
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fastforks._core import registry

# task -> refs (with a golden) whose every MLX runner computes on NumPy arrays: a warm MLX run imports no torch
TORCH_FREE: dict[str, tuple[str, ...]] = {
    "depth": (
        "depth-anything-v2-s@1",
        "midas-dpt-beit-large-512@1",
        "zoedepth-nk@1",
        "metric3d-vit-large@1",
        "pointdit-b-512@1",
        "pointdit-l-512@1",
        "unidepth-v2-vitl14@1",
        "unik3d-vitl@1",
        "omni-dc@1",
        "da3-small@1",
        "da3-base@1",
        "da3-large-1.1@1",
        "da3metric-large@1",
        "da3mono-large@1",
        "depth-pro@1",
        "video-depth-anything-s@1",
        "video-depth-anything-metric-s@1",
        "any2full-s@1",
        "any2full-b@1",
        "any2full-l@1",
        "lingbot-depth@1",
        "lingbot-depth-dc@1",
        "prompt-depth-anything-s@1",
        "prompt-depth-anything-l@1",
        "depthfm-v1@1",
        "lotus-normal-d-v1-1@1",
        "marigold-depth-v1-1@1",
        "marigold-normals-lcm-v0-1@1",
        "stablenormal-turbo@1",
        "moge-2-vits-normal@1",
        "moge-2-vitb-normal@1",
        "moge-3-vitl@1",
        "marigold-v2-depth@1",
        "zipdepth-base@1",
        "sapiens2-normal-0.4b@1",
    ),
    "ocr": (
        "parseq@1",
        "parseq-tiny@1",
        "ppocrv5-mobile@1",
        "ppocrv5-server@1",
        "ppocrv6-tiny@1",
        "ppocrv6-small@1",
        "ppocrv6-medium@1",
    ),
    "retrieval": (
        "boq-dinov2@1",
        "megaloc@1",
        "lvface-b@1",
        "clip-b32-openai-text@1",
        "clip-b16-openai-text@1",
        "clip-l14-openai-text@1",
        "siglip2-b16-256-text@1",
        "siglip2-l16-256-text@1",
    ),
    "calibration": ("anycalib-pinhole@1", "geocalib-pinhole@1"),
    "multiview": (
        "da3-small-multiview@1",
        "da3-base-multiview@1",
        "vggt-1b@1",
        "vggt-omega-1b-512@1",
        "loopmap@1",
        "pi3@1",
        "lingbot-map@1",
        "patchmatchnet@1",
        "mvsanywhere@1",
        "mvsplat-re10k@1",
        "depthsplat-small-re10k@1",
        "resplat-small-dl3dv@1",
        "resplat-base-re10k@1",
        "anysplat@1",
        "triposr@1",
        "mapanything-apache@1",
    ),
    "features": (
        "dinov2-vitb14@1",
        "dinov2-vitb14-reg@1",
        "dinov3-vitb16@1",
        "c-radio-v3-b@1",
        "tipsv2-b14@1",
        "clip-b16-openai@1",
        "siglip2-b16-256@1",
        "pe-core-b16-224@1",
        "pe-spatial-t16-512@1",
        "convnext_tiny.fb_in22k@1",
        "dinov3-convnext-tiny@1",
        "vjepa2-vitl-fpc64-256@1",
    ),
    "matching": (
        "loftr-indoor@1",
        "loftr-outdoor@1",
        "xfeat@1",
        "xfeat-lighterglue@1",
        "dedode-v2-b@1",
        "dedode-v2-g@1",
        "loma-b@1",
        "romav1@1",
        "romav2@1",
        "aliked-flexglue@1",
        "aliked-lightglue@1",
        "disk-lightglue@1",
    ),
    "pose": (
        "rtmpose-s@1",
        "hrnet-w32@1",
        "vitpose-base@1",
        "sapiens2-pose-0.4b@1",
        "yunet-n@1",
        "gnm-landmarks-s@1",
        "gnm-head@1",
        "rtmo-t@1",
        "rf-detr-keypoint-preview@1",
        "retinaface-mobilenet0.25@1",
        "retinaface-resnet50@1",
        "mediapipe-face-landmarker@1",
        "mediapipe-hand-landmarker@1",
        "sam-3d-body-dinov3-h@1",
        "gem-x-body@1",
        "nlf-l@1",
    ),
    "tracking": (
        "tapir@1",
        "bootstapir@1",
        "tapnext@1",
        "locotrack-b@1",
        "cotracker3-offline@1",
        "track-on2@1",
        "alltracker@1",
    ),
    "flow": (
        "raft-small@1",
        "raft-large@1",
        "gmflow-scale2-regrefine6-sintelft@1",
        "gmflow-scale1-things@1",
        "flowformer-small-chairs@1",
        "flowseek-t@1",
        "megaflow@1",
        "waft-a1@1",
        "memfof@1",
        "memfof-kitti@1",
        "neuflow-v2@1",
        "recover-cx@1",
        "recover-rn@1",
        "memflow@1",
        "sea-raft-s@1",
        "sea-raft-m-spring@1",
    ),
    "restoration": (
        "nafnet-gopro@1",
        "nafnet-sidd@1",
        "realesr-general-x4v3@1",
        "span-x2@1",
        "realesrgan-x2plus@1",
        "dat-light-x4@1",
        "drct-x4@1",
        "hat-s-x4@1",
        "swin2sr-x2@1",
        "swinir-m-x2@1",
        "realplksr-nomoswebphoto-x4@1",
        "codeformer@1",
        "seedvr2-3b@1",
        "seedvr2-7b@1",
        "big-lama@1",
        "gfpgan-v1.4@1",
        "restormer-deblur@1",
        "restormer-sidd@1",
        "uvdoc@1",
    ),
    "interpolation": (
        "rife-4.25@1",
        "rife-4.26@1",
        "rife-4.25-lite@1",
        "film@1",
        "gimm-vfi-r@1",
        "gimm-vfi-r-p@1",
        "ema-vfi@1",
        "ema-vfi-small@1",
        "ema-vfi-t@1",
        "ema-vfi-small-t@1",
    ),
    "segmentation": (
        "bisenet-face-parsing@1",
        "segformer-b0-ade20k@1",
        "segformer-b2-clothes@1",
        "segnext-mscan-t-ade20k@1",
        "fcn-r101-d8-ade20k@1",
        "hrnet-w48-fcn-ade20k@1",
        "deeplabv3plus-r101-d8-ade20k@1",
        "sapiens2-seg-0.4b@1",
        "sapiens-seg-0.3b-goliath@1",
        "eomt-l-dinov2-ade20k@1",
        "eomt-l-dinov3-ade20k@1",
        "mask2former-swinl-ade20k@1",
        "oneformer-swinl-ade20k@1",
        "dinov2-s-linear-ade20k@1",
    ),
    "edges": ("anyline@1", "mlsd@1", "hed@1", "lineart@1", "lineart-anime@1", "pidinet@1", "teed@1"),
    "matting": ("u2net@1", "isnet@1", "ben2@1", "birefnet@1", "inspyrenet@1", "vitmatte-s@1", "matanyone@1"),
    "promptable_segmentation": (
        "clipseg@1",
        "insid3-vitl16@1",
        "sam-vit-b@1",
        "sam-hq-vit-b@1",
        "mobile-sam@1",
        "efficientvit-sam-l0@1",
        "sam2.1-hiera-tiny@1",
        "edgetam@1",
        "sam3@1",
    ),
    "stereo": (
        "great-igev-kitti@1",
        "bridgedepth-sf@1",
        "cas-gwcnet-gc-sceneflow@1",
        "cfnet-sceneflow@1",
        "gwcnet-gc-sceneflow@1",
        "hitnet-eth3d@1",
        "nmrf-sceneflow@1",
        "psmnet-sceneflow@1",
        "fast-acvnet-sceneflow@1",
        "fast-acvnet-plus-sceneflow@1",
        "las2-s@1",
        "las2-h@1",
        "mocha-v1-sceneflow@1",
        "mocha-v2-sceneflow@1",
        "s2m2-s@1",
        "monster-sceneflow@1",
        "monster-plusplus-mix-all@1",
        "rt-monster-plusplus-mix-all@1",
        "defom-stereo-vitl-sceneflow@1",
        "waft-stereo-s@1",
        "foundationstereo-vit-s@1",
        "c-foundationstereo-s@1",
        "igev-stereo-sceneflow@1",
        "selective-igev-sceneflow@1",
        "igev-plusplus-sceneflow@1",
        "aanet-sceneflow@1",
        "aanet-plus-sceneflow@1",
        "dlnr-sceneflow@1",
        "raft-stereo-sceneflow@1",
        "crestereo-eth3d@1",
        "fast-foundationstereo@1",
    ),
    "detection": (
        "deim-s-coco@1",
        "dfine-n-coco@1",
        "rtdetrv2-s-coco@1",
        "rf-detr-n-coco@1",
        "rf-detr-seg-n-coco@1",
        "lw-detr-tiny-coco@1",
        "yolox-tiny@1",
        "rtmdet-tiny-coco@1",
        "detr-r50-coco@1",
        "owlv2-b16@1",
        "grounding-dino-tiny@1",
        "cellpose-sam@1",
        "faster-rcnn-r50-fpn-3x-coco@1",
        "mask-rcnn-r50-fpn-3x-coco@1",
    ),
    "classification": (
        "deit_base_patch16_224.fb_in1k@1",
        "dinov2_vitl14_lc@1",
        "falconsai-nsfw-vit@1",
        "resnet18.tv_in1k@1",
        "wd-vit-tagger-v3@1",
        "wd-convnext-tagger-v3@1",
        "inception_v3.tv_in1k@1",
        "fastvit_t8.apple_dist_in1k@1",
        "fastvit_sa24.apple_dist_in1k@1",
        "convnext_tiny.fb_in1k@1",
        "efficientnet_b0.tv_in1k@1",
        "mobilenet_v2.tv2_in1k@1",
        "mobilenet_v3_large.tv2_in1k@1",
        "regnety_160.tv2_in1k@1",
        "alexnet.tv_in1k@1",
        "vgg16.tv_in1k@1",
        "densenet121.tv_in1k@1",
        "squeezenet1_1.tv_in1k@1",
        "shufflenet_v2_x1_0.tv_in1k@1",
        "focalnet_tiny_lrf.ms_in1k@1",
        "hgnetv2_b0.ssld_stage2_ft_in1k@1",
        "davit_tiny.msft_in1k@1",
        "tiny_vit_5m_224.dist_in22k_ft_in1k@1",
        "shvit_s1.in1k@1",
        "efficientvit_b2.r288_in1k@1",
        "starnet_s1.in1k@1",
        "repvit_m0_9.dist_300e_in1k@1",
        "mobilenetv1_100.ra4_e3600_r224_in1k@1",
        "coatnet_nano_rw_224.sw_in1k@1",
        "convnextv2_base.fcmae_ft_in22k_in1k@1",
        "docling-figure-classifier-v2.5@1",
        "efficientformer_l1.snap_dist_in1k@1",
        "efficientformerv2_s0.snap_dist_in1k@1",
        "efficientnet_v2_s.tv_in1k@1",
        "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k@1",
        "mobilenetv4_conv_medium.e500_r256_in1k@1",
        "pplcnet-doc-ori@1",
        "vit_so400m_patch14_siglip_378.webli_ft_in1k@1",
        "swin_base_patch4_window7_224.ms_in22k_ft_in1k@1",
        "vit_base_patch16_224.augreg2_in21k_ft_in1k@1",
    ),
    "volume": ("nnfoundation-cnn@1", "nnfoundation-vit@1"),
}

# a meta-path finder that fails every torch import and records it (an `except ImportError` must not hide one)
BLOCK = """
import importlib.abc, sys
BLOCKED = []
class _NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in {"torch", "torchvision", "triton"}:
            if sys._getframe(2).f_code.co_filename == "<frozen importlib.util>":
                return None  # `importlib.util.find_spec` (is the library installed?) imports nothing
            BLOCKED.append(name)
            raise ImportError(f"torch-free run imported {name}")
sys.meta_path.insert(0, _NoTorch())
def done():
    assert not BLOCKED, f"imported {BLOCKED}"
    assert "torch" not in sys.modules
"""


# `from_photos` uncalibrated (downscaled, then swapped) and calibrated; `ref` is also run with torch
PHOTOS = """
import sys
import numpy as np
import fastforks
rng = np.random.default_rng(0)
def texture():
    return np.repeat(np.repeat(rng.integers(0, 256, (66, 130, 3)), 6, 0), 6, 1).astype(np.uint8)
back, front = texture(), texture()
h, w = 384, 640
a, b = back[:h, 40 : 40 + w].copy(), back[:h, 48 : 48 + w].copy()
a[40:230, 256:544], b[40:230, 228:516] = front[40:230, 256:544], front[40:230, 256:544]
b = np.roll(b, 3, axis=0)
k = np.array([[0.9 * w, 0, w / 2 - 0.5], [0, 0.9 * w, h / 2 - 0.5], [0, 0, 1]])
fastforks.set_outputs("numpy")
net = fastforks.stereo.load("las2-s@1", device="mlx")
match = fastforks.matching.load("aliked-lightglue", device="mlx")
got = {}
cases = (("small", (a, b), {"max_size": 480}), ("swapped", (b, a), {}), ("calib", (a, b), {"k1": k}))
for name, pair, options in cases:
    r = fastforks.stereo.from_photos(*pair, model=net, matcher=match, **options)
    maps = {"image": r.image, "disparity": r.stereo.disparity, "points1": r.matches.points1}
    maps |= {"scores": r.matches.scores, "inliers": r.matches.inliers, "ratio": r.matches.inlier_ratio}
    if r.rig is None:
        maps |= {"H1": r.H1, "H2": r.H2, "left": r.rectified[0], "right": r.rectified[1]}
    else:
        maps |= {"depth": r.stereo.depth(), "points": r.stereo.points().points}
    assert all(isinstance(v, (np.ndarray, np.floating)) for v in maps.values()), {n: type(v) for n, v in maps.items()}
    got.update({f"{name}.{n}": v for n, v in maps.items()} | {f"{name}.flipped": r.flipped})
np.savez(sys.argv[1], **got)
"""


@pytest.mark.model
@pytest.mark.mlx
def test_from_photos_without_torch(tmp_path, monkeypatch):
    """`stereo.from_photos` imports no torch on MLX, and gives the same bits as in a process with torch."""
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    monkeypatch.setenv("FASTFORKS_MLX", "1")  # conftest turns off the MLX verification that `auto` runs
    src = Path(__file__).parents[1] / "src"
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")])}
    with_torch = subprocess.run(  # also warms the conversion cache
        [sys.executable, "-c", "import torch\n" + PHOTOS, str(tmp_path / "torch.npz")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    _ok(with_torch)
    _ok(_blocked(PHOTOS + "done()\n", str(tmp_path / "free.npz")))
    with np.load(tmp_path / "torch.npz") as want, np.load(tmp_path / "free.npz") as got:
        assert sorted(want.files) == sorted(got.files)
        for k in want.files:
            np.testing.assert_array_equal(got[k], want[k], err_msg=k)


SEGMENT = """
import sys
import numpy as np
import fastforks
fastforks.set_outputs("numpy")
rng = np.random.default_rng(0)


def ct(shape, pad=0):
    x = rng.standard_normal(shape).astype(np.float32)
    for ax in range(3):
        x = np.apply_along_axis(lambda v: np.convolve(v, np.ones(5, np.float32) / 5, "same"), ax, x)
    x = np.maximum((x / x.std() * 350 - 200).astype(np.float32), -1000)
    if pad:
        x[:pad] = 0
        x[:, :pad] = 0
    return x


m = fastforks.volume.load("totalsegmentator-total-3mm", device="mlx", dtype="float16")
runner = m._runner
assert runner.arrays == sys.argv[2], runner.arrays
got = {}
cases = [
    ("a", ct((24, 40, 36)), (1.5, 1.5, 1.5)),
    ("b", ct((20, 32, 44), 3), (3.0, 1.0, 1.0)),
    ("c", ct((12, 16, 20)), (4.0, 4.0, 4.0)),
]
for name, v, sp in cases:
    got[name] = np.asarray(m(v, spacing=sp).labels)
np.savez(sys.argv[1], **got)
"""


@pytest.mark.model
@pytest.mark.mlx
def test_totalsegmentator_without_torch(tmp_path, monkeypatch):
    """TotalSegmentator (v2 grid) on MLX imports no torch and gives the labels of the torch glue, bit for bit."""
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    monkeypatch.setenv("FASTFORKS_MLX", "1")
    src = Path(__file__).parents[1] / "src"
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")])}
    force = (  # the host path declines every plan: the run falls back to the torch glue
        "import torch\nimport fastforks.volume.models.totalsegmentator.mlx as host\nhost._covered = lambda *a: False\n"
    )
    with_torch = subprocess.run(
        [sys.executable, "-c", force + SEGMENT, str(tmp_path / "torch.npz"), "torch"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    _ok(with_torch)
    _ok(_blocked(SEGMENT + "done()\n", str(tmp_path / "free.npz"), "numpy"))
    with np.load(tmp_path / "torch.npz") as want, np.load(tmp_path / "free.npz") as got:
        assert sorted(want.files) == sorted(got.files)
        for k in want.files:
            np.testing.assert_array_equal(got[k], want[k], err_msg=k)


def _blocked(code: str, *args: str) -> subprocess.CompletedProcess[str]:
    src = Path(__file__).parents[1] / "src"
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")])}
    return subprocess.run(
        [sys.executable, "-c", BLOCK + code, *args], capture_output=True, text=True, env=env, check=False
    )


def _ok(out: subprocess.CompletedProcess[str]) -> None:
    assert out.returncode == 0, out.stderr[-4000:]


def test_import_without_torch():
    code = "import fastforks\n" + "".join(f"import fastforks.{t}\n" for t in registry.TASKS) + "done()\n"
    _ok(_blocked(code))


def test_load_api_without_torch():
    """The public names a torch-free run touches: options, the outputs default, model cards, `list_models`."""
    code = (
        "import fastforks\n"
        "assert fastforks.get_outputs() == 'torch'\n"
        "fastforks.set_outputs('numpy'); assert fastforks.get_outputs() == 'numpy'\n"
        "assert fastforks.list_models(task='depth')\n"
        "fastforks.depth.model_card('depth-anything-v2-s')\n"
        "done()\n"
    )
    _ok(_blocked(code))


def test_mesh_save_without_torch(tmp_path):
    """A NumPy mesh (`PoseMeshResult.mesh()` of NumPy outputs) saves without torch."""
    code = (
        "import sys\n"
        "import numpy as np\n"
        "from fastforks.stereo.geometry.mesh import Mesh\n"
        "Mesh(np.eye(3, dtype=np.float32), np.array([[0, 1, 2]])).save(sys.argv[1])\n"
        "done()\n"
    )
    _ok(_blocked(code, str(tmp_path / "m.ply")))
    assert (tmp_path / "m.ply").stat().st_size > 0


def test_depth_cloud_and_intrinsics_without_torch(tmp_path):
    """A NumPy depth result saves its point cloud (input colours, mask), and an array runner takes intrinsics."""
    code = (
        "import sys\n"
        "import numpy as np\n"
        "from fastforks import InputError\n"
        "from fastforks._core.arrays import HOST\n"
        "from fastforks._core.cameras import intrinsics_input\n"
        "from fastforks.depth._api import DepthResult\n"
        "k = intrinsics_input([[9.0, 0, 4], [0, 9, 3], [0, 0, 1]], 2, HOST)\n"
        "assert k.shape == (2, 3, 3) and k.dtype == np.float32 and k.flags.writeable and k.flags.c_contiguous\n"
        "try:\n"
        "    intrinsics_input(np.eye(4), 1, HOST)\n"
        "except InputError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('4 x 4 accepted')\n"
        "mask = np.ones((6, 8), bool); mask[0] = False\n"
        "r = DepthResult(depth=np.ones((6, 8), np.float32), inverse_depth=None, points=None, intrinsics=k[0],\n"
        "                confidence=None,\n"
        "                mask=mask, normals=None, extras={}, kind='metric', model='m@1', backend=None)\n"
        "object.__setattr__(r, '_image', np.full((3, 6, 8), 7, np.uint8))\n"
        "r.save(sys.argv[1])\n"
        "head = open(sys.argv[1], 'rb').read().split(b'end_header')[0]\n"
        "assert b'element vertex 40' in head and b'red' in head, head\n"
        "done()\n"
    )
    _ok(_blocked(code, str(tmp_path / "d.ply")))


def _refs() -> list[str]:
    return [ref for refs in TORCH_FREE.values() for ref in refs]


@pytest.mark.mlx
@pytest.mark.parametrize("ref", _refs())
def test_model_module_without_torch(ref):
    """The model module and its `mlx_net` import torch-free, and its MLX runners compute on NumPy arrays."""
    pytest.importorskip("mlx.core")  # the MLX modules import it at the top
    task = next(t for t, refs in TORCH_FREE.items() if ref in refs)
    _card, _ = registry.resolve(task, ref)
    code = (
        "import sys\n"
        "from fastforks._core import registry\n"
        "m = registry.import_mlx(registry.resolve(sys.argv[1], sys.argv[2])[0])\n"
        "mlx = {k: v for k, v in m.RUNNERS.items() if k.endswith('_mlx')}\n"
        "assert mlx, 'no MLX runner'\n"
        "assert all(v.arrays == 'numpy' for v in mlx.values()), {k: v.arrays for k, v in mlx.items()}\n"
        "import importlib, importlib.util\n"
        "net = m.__name__.rpartition('.')[0] + '.mlx_net'  # imported by the runners at load\n"
        "if importlib.util.find_spec(net): importlib.import_module(net)\n"
        "done()\n"
    )
    _ok(_blocked(code, task, ref))


# the child: load `ref` on MLX, call it on the stored inputs with NumPy outputs, save the golden's keys
CHILD = """
import json
import numpy as np
import fastforks
fastforks.set_outputs("numpy")  # before the load: a torch-results default starts a background `import torch` there
spec = json.loads(sys.argv[1])
with np.load(spec["inputs"]) as z:
    args = [z[f"arg{i}"] for i in range(len(z.files)) if f"arg{i}" in z.files]
    guide = {k[3:]: z[k] for k in z.files if k.startswith("kw_")}
m = getattr(fastforks, spec["task"]).load(
    spec["ref"], device="mlx", mode=spec["mode"], dtype=spec["dtype"], **spec["options"]
)
assert m.backend.device == "mlx" and m.backend.mode == spec["mode"], m.backend
if "concepts" in spec:  # concept goldens: each prompt's raw output (as `test_golden.forward`), and a full call
    from fastforks.promptable_segmentation._api import _normalised

    fastforks.set_outputs("numpy")
    r = m(args[0], **spec["concepts"][-1][1], score_threshold=0.0)  # the last prompt: text and boxes, if taken
    assert len(r.masks) == len(r.scores) > 0 and isinstance(r.masks, np.ndarray)
    emb, got = m.get_image_embeddings(args[0]), {}
    for prefix, p in spec["concepts"]:
        boxes, labels = m._check_exemplars(p.get("input_boxes"), p.get("input_boxes_labels"), p.get("text"))
        boxes = _normalised(boxes, emb.image_size)
        with m._session():
            out = m._runner.segment_concept(m._features(emb), p.get("text"), boxes, labels)
        got |= {f"{prefix}{k}": out[k] for k in ("scores", "boxes")}
        got[f"{prefix}pred_masks"] = out["pred_masks"][guide[f"{prefix}mask_query"]]
    assert all(isinstance(v, np.ndarray) for v in got.values()), {k: type(v) for k, v in got.items()}
    np.savez(spec["outputs"], **got)
    done()
    sys.exit()
if "prompts" in spec:  # point / box goldens: one embedding, each prompt (as `test_golden.forward`)
    fastforks.set_outputs("numpy")
    emb, got = m.get_image_embeddings(args[0]), {}
    for prefix, p in spec["prompts"].items():
        r = m(emb, **p)
        got |= {f"{prefix}pred_masks": r.pred_masks, f"{prefix}iou_scores": r.iou_scores}
    assert all(isinstance(v, np.ndarray) for v in [*emb.features.values(), *got.values(), r.masks])
    if "video" in spec:  # SAM 2.1's video goldens: `video` on the synth clip per prompt, then SAMURAI
        sys.path.insert(0, spec["video"])
        from synth import clip, clip_prompts

        def track(model, prefix, frames, p):
            r = model.video(frames, **p)
            got.update({f"{prefix}{k}": getattr(r, k) for k in ("pred_masks", "object_score_logits")})

        for prefix, p in clip_prompts().items():
            track(m, prefix, clip(), p)
        if "samurai" in spec:
            sm = fastforks.promptable_segmentation.load(
                spec["ref"], device="mlx", mode=spec["mode"], dtype=spec["dtype"], samurai=True
            )
            track(sm, "samurai_box_", clip(spec["samurai"]), clip_prompts()["video_box_"])
    assert all(isinstance(v, np.ndarray) for v in got.values()), {k: type(v) for k, v in got.items()}
    np.savez(spec["outputs"], **got)
    done()
    sys.exit()
r = m(*args, outputs="numpy", **spec["kwargs"], **guide)
extras = dict(getattr(r, "extras", {}) or {})
def read(k):
    name, _, i = k.partition(".")  # "hidden_states.1": entry 1 of the tuple
    if spec["task"] == "volume" and name == "features":  # encoders: "features" is the deepest map
        return r.features[int(i) if i else -1]
    v = getattr(r, name, None)
    if name == "texts":  # OCR goldens store code points, zero-padded
        out = np.zeros((len(v), max(map(len, v), default=0)), np.float32)
        for n, t in enumerate(v):
            out[n, : len(t)] = [ord(c) for c in t]
        return out
    if name == "gaussians":  # splat goldens: "gaussians.<field>"
        return getattr(r.gaussians, i)
    return v[int(i)] if i and v is not None else v if v is not None else extras.get(k)
got = {k: read(k) for k in spec["keys"] if k not in spec["encoded"]}
if spec["encoded"]:  # image-text models: the texts' vectors
    got["text"] = np.asarray(m.encode_text(spec["encoded"]["text"]))
got = {k: np.asarray(v) for k, v in got.items() if v is not None}
if "video_alpha" in spec["keys"]:  # video matting: `video` on the golden's clip, from the first-frame mask
    fastforks.set_outputs("numpy")
    with np.load(spec["inputs"]) as z:
        got["video_alpha"] = m.video(z["clip"], mask=guide["mask"]).alpha
assert all(isinstance(v, np.ndarray) for v in got.values()), {k: type(v) for k, v in got.items()}
np.savez(spec["outputs"], **got)
done()
"""


def _inputs(task: str, want: dict[str, np.ndarray], model: Any) -> list[np.ndarray]:
    from test_golden import image, pair, size  # noqa: PLC0415 - test_golden imports torch: GPU runs only

    img = want["input"].round().astype(np.uint8) if "input" in want else image()
    if task == "volume":  # the golden's volume, in its own intensities (not 8-bit)
        img = want["input"]
    if task == "features":
        return [img]
    if task == "multiview":  # image-to-3D: the golden's view; else the golden's views (tests/synth.py scene())
        from synth import scene  # noqa: PLC0415

        return [img[None] if model._runner.max_views == 1 and "input" in want else scene()["images"]]
    if task == "stereo":  # the golden's pair, as NumPy
        return list(pair(*size(model.variant.io.min_size)))
    if task == "tracking":  # tests/synth.py clip() and the golden's queries
        from synth import clip  # noqa: PLC0415

        return [np.stack(clip()), np.asarray(want["queries"], np.float32)]
    if task in {"matching", "flow", "interpolation"}:  # the golden's image pair
        return [img, want["input2"].round().astype(np.uint8)]
    if task in {
        "depth",
        "classification",
        "segmentation",
        "detection",
        "edges",
        "restoration",
        "retrieval",
        "matting",
        "pose",
        "ocr",
        "calibration",
        "promptable_segmentation",
        "volume",
    }:
        return [img]
    msg = f"no torch-free golden call for task {task!r} yet"
    raise NotImplementedError(msg)


def _scene_kwargs(task: str, model: Any) -> dict[str, np.ndarray]:
    """The cameras / depth range a multi-view model requires, as the golden test passes them (`kw_` entries)."""
    if task != "multiview":
        return {}
    from synth import scene  # noqa: PLC0415
    from test_golden import SCENE_INPUTS  # noqa: PLC0415 - test_golden imports torch: GPU runs only

    return {f"kw_{k}": scene()[k] for k in SCENE_INPUTS if getattr(model._runner, k) == "required"}


def _prompted(
    task: str, model: Any, want: dict[str, np.ndarray], compare: dict[str, np.ndarray]
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """The prompts of a promptable golden for the child: its `spec` entries and its `kw_` arrays.

    Also warms the `video` conversion cache of a model with video goldens (SAM 2.1).
    """
    from synth import clip, clip_prompts, concepts, prompts  # noqa: PLC0415

    spec: dict[str, Any] = {}
    guide: dict[str, np.ndarray] = {}
    if task != "promptable_segmentation":
        return spec, guide
    if "text" in model.prompts:  # concept models
        taken = [(k, p) for k, p in concepts().items() if "input_boxes" not in p or "boxes" in model.prompts]
        spec["concepts"] = taken
        guide |= {f"kw_{k}mask_query": want[f"{k}mask_query"].astype(np.int64) for k, _ in taken}
    if "points" in model.prompts:
        spec["prompts"] = prompts()
        if "video_pred_masks" in compare:  # `video` has its own conversion
            model.video(clip(2), **clip_prompts()["video_box_"])
            spec["video"] = str(Path(__file__).parent)
        if "samurai_box_object_score_logits" in compare:
            spec["samurai"] = len(want["samurai_box_object_score_logits"])
    if "reference" in model.prompts:  # in-context: the golden's reference
        guide["kw_reference_images"] = want["reference"].round().astype(np.uint8)
        guide["kw_reference_masks"] = want["reference_mask"] > 0.5
    return spec, guide


@pytest.mark.model
@pytest.mark.mlx
@pytest.mark.parametrize("ref", _refs())
def test_mlx_without_torch(ref, tmp_path):
    import torch  # noqa: PLC0415 - the parent compares in torch, the child never imports it

    from synth import clip, prompt_kwargs, texts  # noqa: PLC0415
    from test_golden import API, TASK, _check, apple_proved, golden, options, outputs  # noqa: PLC0415

    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    task = TASK[ref]
    card = API[task].model_card(ref)
    want = golden(ref)
    opts = options(ref, want)
    compare = outputs(ref, want)
    keys = sorted(compare)
    for mode in ("portable", "kernels"):
        for dtype in card.mlx_dtypes(mode):
            m = API[task].load(ref, device="mlx", mode=mode, dtype=dtype, **opts)  # warms the conversion cache
            guide = {
                f"kw_{k}": want[k].round().astype(np.uint8)
                for k in ("trimap", "mask")
                if task in {"matting", "restoration"} and k in want
            }
            if task == "depth":  # the depth prompt of a prompted model, as the golden test builds it
                guide |= {f"kw_{k}": v for k, v in prompt_kwargs(m).items()}
            guide |= _scene_kwargs(task, m)
            prompted, prompt_guide = _prompted(task, m, want, compare)
            guide |= prompt_guide
            if task == "pose" and m.needs_boxes:  # the golden's person boxes
                guide["kw_boxes"] = np.asarray(want["boxes"], np.float32)
            video = {"clip": np.stack(clip())} if "video_alpha" in compare else {}  # video matting goldens
            np.savez(
                tmp_path / "in.npz", **{f"arg{i}": a for i, a in enumerate(_inputs(task, want, m))}, **guide, **video
            )
            spec: dict[str, Any] = {
                "task": task,
                "ref": ref,
                "mode": mode,
                "dtype": dtype,
                "options": opts,
                "kwargs": {"size": 112, "layers": [0, 1] if "hidden_states" in m.variant.outputs else []}
                if task == "features"
                else {"logits": True}
                if task == "segmentation"
                else {},
                "keys": keys,
                "encoded": {"text": texts()} if task == "retrieval" and m._runner.text else {},
                "inputs": str(tmp_path / "in.npz"),
                "outputs": str(tmp_path / "out.npz"),
            } | prompted
            _ok(_blocked(CHILD, json.dumps(spec)))
            with np.load(tmp_path / "out.npz") as z:
                got = {k: torch.from_numpy(z[k]).float() for k in z.files}
            if task == "segmentation" and m._runner.probabilities:  # the golden holds the probabilities
                got["logits"] = got["logits"].exp()
            _check(ref, mode, compare, got, f"{mode} {dtype} without torch: ", apple_proved(ref, "mlx"))


# calibrated stereo (a rig with lens distortion, both views) as one call and as `run_many`; `ref` is also run with torch
CALIBRATED = """
import sys
import numpy as np
import fastforks
from fastforks.stereo.geometry import StereoRig, camera
h, w = 192, 320
rng = np.random.default_rng(0)
tex = np.repeat(np.repeat(rng.integers(0, 256, (h // 8, w // 8 + 4, 3)), 8, 0), 8, 1).astype(np.uint8)
left, right = tex[:, 16 : 16 + w].copy(), tex[:, 28 : 28 + w].copy()
cams = [camera("pinhole-opencv", w, h, f * w, f * w, w / 2, h / 2, -0.12, 0.03, 0.001, -0.001) for f in (0.9, 0.91)]
rig = StereoRig(*cams, np.eye(3), np.array([-0.12, 0.002, 0.001]))
fastforks.set_outputs("numpy")
m = fastforks.stereo.load("las2-s@1", device="mlx")
got = {}
def keep(k, r):
    for name in ("left", "right"):
        v = getattr(r, name)
        cloud = v.points()
        maps = dict(v.numpy(), points=cloud.points, valid=cloud.valid)
        got.update({f"{k}.{name}.{n}": x for n, x in maps.items()})
keep("call", m(left, right, rig=rig, views="both"))
for i, r in enumerate(m.run_many([left, right], [right, left], rig=rig, views="both")):
    keep(f"many{i}", r)
plain = next(iter(m.run_many([left], [right])))
got["plain"] = plain.disparity
assert all(isinstance(v, np.ndarray) for v in got.values()), {k: type(v) for k, v in got.items()}
np.savez(sys.argv[1], **got)
"""


@pytest.mark.model
@pytest.mark.mlx
def test_calibrated_stereo_without_torch(tmp_path):
    """`rig=` calls and `run_many` import no torch on MLX, and give the same bits as in a process with torch."""
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    src = Path(__file__).parents[1] / "src"
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")])}
    with_torch = subprocess.run(  # also warms the conversion cache
        [sys.executable, "-c", "import torch\n" + CALIBRATED, str(tmp_path / "torch.npz")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    _ok(with_torch)
    _ok(_blocked(CALIBRATED + "done()\n", str(tmp_path / "free.npz")))
    with np.load(tmp_path / "torch.npz") as want, np.load(tmp_path / "free.npz") as got:
        assert sorted(want.files) == sorted(got.files)
        for k in want.files:
            np.testing.assert_array_equal(got[k], want[k], err_msg=k)


# SAM 2.1 video tracking: every prompt kind, several objects, clips longer than the memory bank and the 16 object
# pointers, SAMURAI past its stable window, both MLX dtypes; also run with torch (the public API tracks forward from
# frame-0 prompts only)
VIDEO = """
import sys
import numpy as np
import PIL.Image
sys.path.insert(0, sys.argv[2])
import fastforks
from synth import clip, clip_prompts
fastforks.set_outputs("numpy")
ref = "sam2.1-hiera-tiny@1"
load = fastforks.promptable_segmentation.load
m, got = load(ref, device="mlx"), {}
def keep(k, r):
    for name in ("masks", "pred_masks", "object_score_logits"):
        v = getattr(r, name)
        assert isinstance(v, np.ndarray), type(v)
        got[f"{k}.{name}"] = v
for prefix, p in clip_prompts().items():
    keep(prefix, m.video(clip(), **p))
mask = clip_prompts()["video_mask_"]["input_masks"]
boxes = [[30, 25, 70, 65], [90, 50, 130, 90], [5, 5, 30, 30]]
keep("masks", m.video(clip(10), input_masks=np.stack([mask, np.roll(mask, 60, 1)]) > 0))
points = np.array([[[50, 45], [90, 60]], [[110, 70], [0, 0]]], np.float32)
keep("points", m.video(clip(10), input_points=points, input_labels=[[1, 0], [1, -1]]))
keep("box_point", m.video(np.stack(clip(8)), input_boxes=boxes[0], input_points=[[50, 45]], input_labels=[1]))
keep("long", m.video([PIL.Image.fromarray(f) for f in clip(19)], input_boxes=boxes[:2]))
keep("samurai", load(ref, device="mlx", samurai=True).video(clip(20), input_boxes=boxes))
for dtype in m.card.mlx_dtypes("portable"):
    keep(dtype, load(ref, device="mlx", dtype=dtype).video(clip(4), input_boxes=boxes[0]))
np.savez(sys.argv[1], **got)
"""


@pytest.mark.model
@pytest.mark.mlx
def test_sam2_video_without_torch(tmp_path):
    """SAM 2.1 `video` (and SAMURAI) imports no torch on MLX, and gives the same bits as in a process with torch."""
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    src, tests = Path(__file__).parents[1] / "src", str(Path(__file__).parent)
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")])}
    with_torch = subprocess.run(  # also warms the conversion caches
        [sys.executable, "-c", "import torch\n" + VIDEO, str(tmp_path / "torch.npz"), tests],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    _ok(with_torch)
    _ok(_blocked(VIDEO + "done()\n", str(tmp_path / "free.npz"), tests))
    with np.load(tmp_path / "torch.npz") as want, np.load(tmp_path / "free.npz") as got:
        assert sorted(want.files) == sorted(got.files)
        for k in want.files:
            assert got[k].dtype == want[k].dtype, k
            np.testing.assert_array_equal(got[k], want[k], err_msg=k)
        assert want["samurai.masks"].any()
        assert want["long.masks"][-1].any()


# SAM 3 video tracking: point, box and mask prompts, two objects, a clip longer than the memory bank; also run with
# torch (the frame resize, the tracker and its results are the same arrays)
VIDEO3 = """
import sys
import numpy as np
sys.path.insert(0, sys.argv[2])
import fastforks
from synth import clip, clip_prompts
fastforks.set_outputs("numpy")
m, got = fastforks.promptable_segmentation.load("sam3", device="mlx"), {}
def keep(k, r):
    for name in ("masks", "pred_masks", "object_score_logits"):
        v = getattr(r, name)
        assert isinstance(v, np.ndarray), type(v)
        got[f"{k}.{name}"] = v
for prefix, p in clip_prompts().items():
    keep(prefix, m.video(clip(3), **p))
mask = clip_prompts()["video_mask_"]["input_masks"]
keep("masks", m.video(clip(3), input_masks=np.stack([mask, np.roll(mask, 60, 1)]) > 0))
keep("long", m.video(clip(9), input_boxes=[[30, 25, 70, 65], [90, 50, 130, 90]]))
np.savez(sys.argv[1], **got)
"""


@pytest.mark.model
@pytest.mark.mlx
def test_sam3_video_without_torch(tmp_path):
    """SAM 3 `video` imports no torch on MLX, and gives the same bits as in a process with torch."""
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    src, tests = Path(__file__).parents[1] / "src", str(Path(__file__).parent)
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")])}
    with_torch = subprocess.run(  # also warms the conversion caches
        [sys.executable, "-c", "import torch\n" + VIDEO3, str(tmp_path / "torch.npz"), tests],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if "gated" in with_torch.stderr or "not available" in with_torch.stderr:
        pytest.skip("sam3: gated weights not available locally")
    _ok(with_torch)
    _ok(_blocked(VIDEO3 + "done()\n", str(tmp_path / "free.npz"), tests))
    with np.load(tmp_path / "torch.npz") as want, np.load(tmp_path / "free.npz") as got:
        assert sorted(want.files) == sorted(got.files)
        for k in want.files:
            assert got[k].dtype == want[k].dtype, k
            np.testing.assert_array_equal(got[k], want[k], err_msg=k)
        assert want["video_box_.masks"].any()
        assert want["long.masks"][-1].any()


# `segment_instances` (Grounding DINO -> ByteTrack -> SAM 2.1 boxes): frames as a list and as a batch, a held track
# (hold) and a low threshold; also run with torch (where torch tensors are checked too)
INSTANCES = """
import sys
import numpy as np
sys.path.insert(0, sys.argv[2])
import fastforks
from fastforks import promptable_segmentation as ps
from synth import clip
fastforks.set_outputs("numpy")
frames, got = clip(8, 240, 320), {}
def keep(k, r):
    assert isinstance(r.labels, np.ndarray) and isinstance(r.ids, np.ndarray), type(r.labels)
    got[f"{k}.labels"], got[f"{k}.ids"] = r.labels, r.ids
    for t, (tr, h) in enumerate(zip(r.tracks, r.held, strict=True)):
        assert isinstance(tr.boxes, np.ndarray) and isinstance(h, np.ndarray)
        for name, v in {"ids": tr.ids, "boxes": tr.boxes, "scores": tr.scores, "held": h, "labels": tr.labels}.items():
            got[f"{k}.{name}{t}"] = v
    got[f"{k}.rows"] = np.array(str(r.to_list()))
keep("list", ps.segment_instances(frames, "orange circle, ball", device="mlx", score_threshold=0.2))
keep("batch", ps.segment_instances(np.stack(frames), "orange circle", device="mlx", score_threshold=0.2, hold=0))
assert got["list.labels"].any() and got["batch.labels"].any()
if "torch" in sys.modules:  # the default container: the same values as tensors
    import torch
    fastforks.set_outputs("torch")
    r = ps.segment_instances(frames, "orange circle, ball", device="mlx", score_threshold=0.2)
    assert isinstance(r.labels, torch.Tensor) and isinstance(r.tracks[0].boxes, torch.Tensor)
    np.testing.assert_array_equal(r.labels.numpy(), got["list.labels"])
    np.testing.assert_array_equal(r.tracks[3].boxes.numpy(), got["list.boxes3"])
np.savez(sys.argv[1], **got)
"""


@pytest.mark.model
@pytest.mark.mlx
def test_segment_instances_without_torch(tmp_path):
    """`segment_instances` on MLX models imports no torch, and gives the same values as in a process with torch."""
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    src, tests = Path(__file__).parents[1] / "src", str(Path(__file__).parent)
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")])}
    with_torch = subprocess.run(  # also warms the conversion caches
        [sys.executable, "-c", "import torch\n" + INSTANCES, str(tmp_path / "torch.npz"), tests],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    _ok(with_torch)
    _ok(_blocked(INSTANCES + "done()\n", str(tmp_path / "free.npz"), tests))
    with np.load(tmp_path / "torch.npz") as want, np.load(tmp_path / "free.npz") as got:
        assert sorted(want.files) == sorted(got.files)
        for k in want.files:
            assert got[k].dtype == want[k].dtype, k
            np.testing.assert_array_equal(got[k], want[k], err_msg=k)


# `restoration.remove_objects` (SAM 2.1 video -> SEA-RAFT flow chains -> LaMa): a textured clip that pans under a
# moving red block, given as masks and as a box; also run with torch (where the tensor outputs are checked too)
REMOVE = """
import sys
import numpy as np
import fastforks
from fastforks import restoration
fastforks.set_outputs("numpy")
t, h, w = 8, 144, 192
rng = np.random.default_rng(0)
coarse = rng.random((h // 8 + 1, (w + 4 * t) // 8 + 1, 3))
tex = (np.kron(coarse, np.ones((8, 8, 1)))[:h, : w + 4 * t] * 200 + rng.random((h, w + 4 * t, 3)) * 55).astype(np.uint8)
frames = [tex[:, 4 * (t - i) : 4 * (t - i) + w].copy() for i in range(t)]
masks = np.zeros((t, h, w), bool)
for i in range(t):
    masks[i, 50:90, 70 + 4 * i : 110 + 4 * i] = True
    frames[i][masks[i]] = (250, 30, 30)
got = {}
for k, prompt in {"masks": dict(masks=masks), "box": dict(boxes=[[70, 50, 110, 90]])}.items():
    r = restoration.remove_objects(frames, dilate=3, mode="auto", device="mlx", **prompt)
    for name in ("frames", "mask", "inpainted"):
        assert isinstance(getattr(r, name), np.ndarray), (name, type(getattr(r, name)))
        got[f"{k}.{name}"] = getattr(r, name)
    got[f"{k}.keys"] = np.array(r.keyframes)
    assert got[f"{k}.mask"].any() and got[f"{k}.inpainted"].any()
if "torch" in sys.modules:  # the default container: the same values as tensors
    import torch
    fastforks.set_outputs("torch")
    r = restoration.remove_objects(frames, dilate=3, mode="auto", device="mlx", masks=masks)
    assert isinstance(r.frames, torch.Tensor) and isinstance(r.mask, torch.Tensor)
    np.testing.assert_array_equal(r.frames.numpy(), got["masks.frames"])
    np.testing.assert_array_equal(r.mask.numpy(), got["masks.mask"])
np.savez(sys.argv[1], **got)
"""


@pytest.mark.model
@pytest.mark.mlx
def test_remove_objects_without_torch(tmp_path):
    """`remove_objects` on MLX models imports no torch, and gives the same values as in a process with torch."""
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    src = Path(__file__).parents[1] / "src"
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")])}
    with_torch = subprocess.run(  # also warms the conversion caches
        [sys.executable, "-c", "import torch\n" + REMOVE, str(tmp_path / "torch.npz")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    _ok(with_torch)
    _ok(_blocked(REMOVE + "done()\n", str(tmp_path / "free.npz")))
    with np.load(tmp_path / "torch.npz") as want, np.load(tmp_path / "free.npz") as got:
        assert sorted(want.files) == sorted(got.files)
        for k in want.files:
            assert got[k].dtype == want[k].dtype, k
            np.testing.assert_array_equal(got[k], want[k], err_msg=k)


# `pose.track_poses` and `pose.anonymize` with stand-in models: array runners (`_device` is `arrays.HOST`) take the
# NumPy path; in a process with torch the stand-ins are torch models, so the same call runs the torch path
POSE_STUBS = """
import sys
import numpy as np
from types import SimpleNamespace
import fastforks
from fastforks import pose
from fastforks._core import arrays
from fastforks._core.labels import label_set
host = "torch" not in sys.modules
if not host:
    import torch
fastforks.set_outputs("numpy")
H, W = 90, 160

def mk(a, dtype):
    a = np.array(a, dtype)
    return a if host else torch.from_numpy(a)

class Res:
    def __init__(self, boxes, scores, labels=None, masks=None):
        self.boxes, self.scores, self.labels, self.masks = boxes, scores, labels, masks
        self.class_names = ("person", "car")
    def __len__(self):
        return len(self.scores)
    def __getitem__(self, k):
        pick = lambda a: None if a is None else a[k]
        return Res(self.boxes[k], self.scores[k], pick(self.labels), pick(self.masks))

class Model:
    device = SimpleNamespace(type="cpu") if host else torch.device("cpu")
    _device = arrays.HOST if host else None
    open_vocabulary = False
    class_names = ("person", "car")
    needs_boxes = True
    keypoint_names = label_set("coco-keypoints-17")
    skeleton = ((0, 1),)
    def __init__(self, rows=None):
        self.rows, self.rng = rows, np.random.default_rng(1)
    def frame(self, x, k):  # the stand-ins read the frame index from pixel (0, 0) of channel 0
        return round(float(x[k, 0, 0, 0]) * 100)

class Detector(Model):
    def __call__(self, x, *, score_threshold=None, text=None):
        out = []
        for k in range(x.shape[0]):
            rows = self.rows(self.frame(x, k))
            out.append(Res(mk([r[0] for r in rows], np.float32).reshape(-1, 4), mk([r[1] for r in rows], np.float32),
                           mk([r[2] for r in rows], np.int64)))
        return out

class Pose(Model):
    def __call__(self, x, *, boxes):
        out = []
        shape = np.array([[(k % 4) / 3, k / 16] for k in range(17)], np.float32)
        for b in boxes:
            b = arrays.to_numpy(b)
            truth = b[:, None, :2] + shape[None] * (b[:, None, 2:] - b[:, None, :2])
            kp = (truth + 1.5 * self.rng.standard_normal(truth.shape)).astype(np.float32)
            sc = np.full(truth.shape[:2], 0.9, np.float32)
            sc[:, 3] = 0.2
            out.append(SimpleNamespace(keypoints=mk(kp, np.float32), keypoint_scores=mk(sc, np.float32)))
        return out

def video(t, h, w):
    rng = np.random.default_rng(0)
    v = rng.random((t, 3, h, w), dtype=np.float32) * np.float32(0.8) + np.float32(0.1)
    v[:, 0, 0, 0] = np.arange(t, dtype=np.float32) / np.float32(100)
    return v if not host else np.ascontiguousarray(v.transpose(0, 2, 3, 1))  # BHWC for arrays, BCHW for tensors

def as_np(x):
    return arrays.to_numpy(x)
got = {}
"""

POSES = (
    POSE_STUBS
    + """
def rows(t):
    r = [([10 + 1.7 * t, 4, 30 + 1.7 * t, 54 + 0.3 * t], 0.9, 0),
         ([100 - 2.1 * t, 10, 125 - 2.1 * t, 80], 0.8 if t % 7 else 0.3, 0),
         ([5, 5, 20, 30], 0.9, 1)]
    return r[:1] + r[2:] if 12 < t < 18 else r

v = video(30, H, W)
if not host:
    v = torch.from_numpy(v)
for name, kw in {"smooth": dict(min_cutoff=0.4, beta=5.0, fps=24.0), "raw": dict(min_cutoff=None)}.items():
    r = pose.track_poses(v, detector=Detector(rows), model=Pose(), **kw)
    assert isinstance(r.keypoints[0], np.ndarray if host else torch.Tensor), type(r.keypoints[0])
    for t in range(len(r.ids)):
        for f in ("ids", "boxes", "keypoints", "keypoint_scores"):
            got[f"{name}.{f}{t}"] = as_np(getattr(r, f)[t])
    got[f"{name}.json"] = np.array(json.dumps([r.openpose(t, threshold=0.5) for t in range(len(r.ids))]))
    got[f"{name}.rows"] = np.array(json.dumps(r.to_list()))
assert got["smooth.ids0"].size and got["smooth.keypoints20"].size
np.savez(sys.argv[1], **got)
"""
)

ANONYMIZE = (
    POSE_STUBS
    + """
class Faces(Model):
    def __call__(self, x):
        out = []
        for k in range(x.shape[0]):
            t = self.frame(x, k)
            h, w = (x.shape[1:3] if host else x.shape[-2:])
            b = [[w * 0.3 + 2.5 * t, h * 0.2, w * 0.45 + 2.5 * t, h * 0.45], [-10.3, h * 0.7, 40.2, h * 0.7 + 50.5],
                 [w - 30.7, 3.2, w + 20.5, 60.9]]
            out.append(Res(mk(b, np.float32), mk(np.linspace(0.95, 0.4, 3), np.float32)))
        return out

class People(Model):
    class_names = ("car", "person")
    def __call__(self, x, *, text=None):
        out = []
        for k in range(x.shape[0]):
            t = self.frame(x, k)
            h, w = (x.shape[1:3] if host else x.shape[-2:])
            b = np.array([[w * 0.1 + t, h * 0.3, w * 0.3 + t, h * 0.9], [w * 0.6, h * 0.05, w * 0.85, h * 0.5],
                          [3.3, 4.4, 20.2, 30.9]], np.float32)
            yy, xx = np.mgrid[0:h, 0:w]
            m = np.stack([((xx - (q[0] + q[2]) / 2) / ((q[2] - q[0]) / 2 + 1e-3)) ** 2
                          + ((yy - (q[1] + q[3]) / 2) / ((q[3] - q[1]) / 2 + 1e-3)) ** 2 < 1 for q in b])
            out.append(Res(mk(b, np.float32), mk(np.ones(3), np.float32), mk([1, 1, 0], np.int64), mk(m, bool)))
        return out

for k, (h, w, t, kw) in enumerate([(240, 320, 5, dict(method="blur", blocks=8, video=True, margin=0.2, hold=3)),
                                   (97, 131, 3, dict(method="pixelate", blocks=2, margin=0.5)),
                                   (500, 700, 2, dict(method="blur", blocks=4, people=People()))]):
    v = video(t, h, w)
    if not host:
        v = torch.from_numpy(v)
    r = pose.anonymize(v, faces=Faces(), **kw)
    assert isinstance(r.images, np.ndarray if host else torch.Tensor) and isinstance(r.faces[0], type(r.images))
    got[f"{k}.images"], got[f"{k}.mask"] = as_np(r.images), as_np(r.mask)
    for i, f in enumerate(r.faces):
        got[f"{k}.faces{i}"] = as_np(f)
    assert got[f"{k}.mask"].any()
np.savez(sys.argv[1], **got)
"""
)


@pytest.mark.parametrize("script", [POSES, ANONYMIZE], ids=["track_poses", "anonymize"])
def test_pose_video_without_torch(tmp_path, script):
    """`track_poses` and `anonymize` on array runners import no torch and equal the torch path bit for bit."""
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    src = Path(__file__).parents[1] / "src"
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(src), os.environ.get("PYTHONPATH", "")])}
    with_torch = subprocess.run(
        [sys.executable, "-c", "import json, torch\n" + script, str(tmp_path / "torch.npz")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    _ok(with_torch)
    _ok(_blocked("import json\n" + script + "done()\n", str(tmp_path / "free.npz")))
    with np.load(tmp_path / "torch.npz") as want, np.load(tmp_path / "free.npz") as got:
        assert sorted(want.files) == sorted(got.files)
        for k in want.files:
            assert got[k].dtype == want[k].dtype, k
            np.testing.assert_array_equal(got[k], want[k], err_msg=k)
