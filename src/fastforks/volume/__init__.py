"""3D volume segmentation: `load(model_id)` returns a callable `VolumeModel` producing a `VolumeResult`.

```python
from fastforks import volume

ct, meta = volume.read_nifti("ct.nii.gz")  # [D, H, W] float32, RAS-canonical; needs fastforks-core[nifti]
# ct, meta = volume.read_dicom("series_folder")  # same convention from a DICOM series; needs fastforks-core[dicom]
model = volume.load("totalsegmentator-v3-total-3mm")
result = model(ct, meta=meta)  # or spacing=(d, h, w) in mm
result.labels  # [D, H, W] uint8 labels on the input grid; result.class_names[k] names label k
result.save("labels.nii.gz")  # back in the file's orientation and affine (volume.write_nifti with meta)
result = volume.clean(result, min_ml=1.0)  # drop islands below 1 ml
volume.statistics(result, ct, path="stats.json")  # {class: LabelStats(volume_ml, bbox, centroid, intensity)}
volume.meshes(result, "meshes/", smooth=10)  # one .stl per organ, scanner RAS mm
```

`load(path)` runs any trained nnU-Net v2 model folder or checkpoint (plain / residual U-Nets, 2D / 3D):
`volume.load("nnUNet_results/Dataset001/nnUNetTrainer__nnUNetPlans__3d_fullres", folds=[0], step=0.5, mirror=True)`.
Encoder models (`nnfoundation-cnn`, `nnfoundation-vit`) load as a `VolumeEncoder`: `model(ct).features` are the
pretrained multi-scale feature maps. Promptable models (`nninteractive`) load as a `VolumeInteractive`:
`s = model.session(ct)`, then `s.add_point((z, y, x))`, `s.add_box(...)`, `s.add_scribble(...)` refine one mask.
"""

from fastforks.volume._api import (
    VolumeEncoder,
    VolumeFeatures,
    VolumeInteractive,
    VolumeMask,
    VolumeModel,
    VolumeResult,
    VolumeSession,
    list_models,
    load,
    model_card,
)
from fastforks.volume._nifti import VolumeMeta, read_dicom, read_nifti, write_nifti
from fastforks.volume._post import LabelStats, clean, connected_components, meshes, statistics

__all__ = [
    "LabelStats",
    "VolumeEncoder",
    "VolumeFeatures",
    "VolumeInteractive",
    "VolumeMask",
    "VolumeMeta",
    "VolumeModel",
    "VolumeResult",
    "VolumeSession",
    "clean",
    "connected_components",
    "list_models",
    "load",
    "meshes",
    "model_card",
    "read_dicom",
    "read_nifti",
    "statistics",
    "write_nifti",
]
