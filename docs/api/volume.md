# Volume segmentation API

_These pages are rendered by mkdocs (`uv run --group docs mkdocs serve`); in a plain viewer read the same text with `python -c "import fastforks; help(fastforks.volume)"`._

`load`, `list_models` and `model_card` have the signatures documented under [task functions](index.md#task-functions).

## nnU-Net v2

Load a trained model folder or a checkpoint with embedded plans. The plans and dataset metadata define the architecture, target spacing, input channels and output labels. The checkpoint provider determines the weight licence.

```python
from fastforks import volume

model = volume.load("./nnUNetTrainer__nnUNetPlans__3d_fullres", device="cuda")
ct, meta = volume.read_nifti("ct.nii.gz")
result = model(ct, meta=meta)
result.save("labels.nii.gz")
```

The loader supports 2D and 3D PlainConvUNet and basic-block ResidualEncoderUNet configurations. Cascade stages, BottleneckD blocks and custom preprocessors are outside its coverage. Folder loading defaults to all available folds, the checkpoint’s allowed mirroring axes and a sliding-window step of 0.5.

On an RTX 5060 Ti, two TotalSegmentator checkpoints ran single network patches 1.23× and 1.24× faster in FastForks portable than in upstream nnU-Net with FP16 autocast. Reusing the predictors on a CT already resampled to each checkpoint’s grid gave 14.0× for Dataset297 and 3.61× for Dataset291 with matching fold, step and mirroring settings. Other checkpoints and input grids need their own measurements. [Benchmark protocol and results](../plans/totalsegmentator-coverage.md#rtx-5060-ti-replication-november-17)

## Label post-processing

Clean the labels of any model (or of a NIfTI label file), then measure and mesh them. The functions run in plain PyTorch on the labels' device and take a `VolumeResult` or a `[D, H, W]` integer array with `spacing=` or `meta=`.

```python
result = volume.clean(result, min_ml=1.0)  # islands below 1 ml become background; largest=True, fill_holes=True
stats = volume.statistics(result, ct, path="statistics.json")  # TotalSegmentator's --statistics layout
stats["liver"].volume_ml, stats["liver"].centroid, stats["liver"].intensity  # ml, scanner RAS mm, mean HU
volume.meshes(result, "meshes/", smooth=10, suffix=".stl")  # one closed surface per class, scanner RAS mm
parts = volume.connected_components(result.labels == 5, connectivity=26)  # 1..n, largest first
```

Meshes come from `stereo.geometry.marching_cubes` with Taubin smoothing and are not simplified. With `meta`, vertices and centroids are scanner RAS coordinates. 3D Slicer saves models in LPS: multiply the vertices by `(-1, -1, 1)`. On a TotalSegmentator CT (301 × 175 × 231, 68 classes, RTX 5060 Ti), `clean`, `statistics` and `meshes` took 1.5 s, 0.07 s and 0.7 s.

These tools are for research, not for diagnosis: fastforks is not a medical device.

::: fastforks.volume
