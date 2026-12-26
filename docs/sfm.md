# Structure from motion

`fastforks sfm` turns an image folder into camera poses and a sparse point cloud, the way hloc or COLMAP's feature
pipeline do: image retrieval picks the image pairs, a matcher finds corresponding points, a GPU RANSAC verifies them,
and the COLMAP mapper (pycolmap) builds the reconstruction.

```bash
fastforks sfm scene/images scene/database.db              # COLMAP database: MegaLoc pairs (k=20), LoMa-B matches
colmap mapper --database_path scene/database.db --image_path scene/images --output_path scene/sparse
fastforks sfm scene/images scene/out --reconstruct        # both steps: out/database.db + out/sparse/0
fastforks sfm scene/images scene/out --reconstruct --matcher aliked-lightglue   # the fast matcher (below)
```

```python
from fastforks.matching import sfm

stats = sfm.colmap_database("scene/images", "scene/database.db", k=30)  # the default matcher, loma-b
print(stats.verified, stats.seconds)  # per stage: retrieval, matching (incl. verification), database
rec = sfm.reconstruct("scene/images", "scene/out", k=30)  # + pycolmap's mapper; rec.model = scene/out/sparse/0
print(rec.registered, rec.points, rec.seconds)
```

`reconstruct` and `--reconstruct` need pycolmap (`pip install 'fastforks-core[sfm]'`); `--mapper global` uses
GLOMAP's global mapper (pycolmap >= 3.12) instead of the incremental one. `--retrieval none` matches all pairs,
`--k` sets the pairs per image, `--single-camera` shares one set of intrinsics among images of the same size,
`--threshold` is the RANSAC inlier threshold (4 px, as COLMAP). The database uses the COLMAP 3 schema; COLMAP 4 and
pycolmap 4 read it. Dense matchers (`romav2`, `romav1`, `loftr`) also work (`dense_matches` most certain pixels
per pair, like hloc's `match_dense`) but take 10x longer and are not in the tables below.

## Which matcher

Nine scenes, each run from the image folder to the reconstruction on an RTX 5060 Ti with the pycolmap incremental
mapper (16 CPU threads). AUC@3 is the share of camera pairs whose relative pose is within 3 degrees of the reference
(100 = perfect), total time = matching front end + mapper incl. model loading, peak memory = GPU memory reserved by
the front end. Where a scene was run more than once the range is given in parentheses; differences inside such a
range are ties.

### Mip-NeRF 360 (125-311 photos of one object or room, 1/4 resolution)

Reference poses: the scenes' COLMAP reconstructions.

| scene | front end | AUC@3 | registered images | total time | peak memory | commercial use |
|---|---|---|---|---|---|---|
| garden | `aliked-lightglue` | 95.1 | 185/185 | 126 s | 1370 MB | yes |
| garden | `disk-lightglue` | 97.6 | 185/185 | 121 s | 2506 MB | yes |
| garden | `loma-b` (default) | 97.7 | 185/185 | 197 s | 3320 MB | yes |
| garden | `aliked-flexglue` | 95.2 | 185/185 | 279 s | 2418 MB | yes, DINOv3 licence terms |
| counter | `aliked-lightglue` | 95.6 | 240/240 | 223 s | 1426 MB | yes |
| counter | `disk-lightglue` | 96.1 | 240/240 | 250 s | 2438 MB | yes |
| counter | `loma-b` (default) | 98.2 | 240/240 | 286 s | 2376 MB | yes |
| counter | `aliked-flexglue` | 95.7 | 240/240 | 398 s | 2100 MB | yes, DINOv3 licence terms |
| stump | `aliked-lightglue` | 93.7 | 125/125 | 67 s | 1384 MB | yes |
| stump | `disk-lightglue` | 96.1 | 125/125 | 67 s | 2530 MB | yes |
| stump | `loma-b` (default) | 97.1 | 125/125 | 108 s | 2376 MB | yes |
| stump | `aliked-flexglue` | 94.5 | 125/125 | 181 s | 2140 MB | yes, DINOv3 licence terms |
| bicycle | `aliked-lightglue` | 93.1 | 194/194 | 135 s | 1422 MB | yes |
| bicycle | `disk-lightglue` | 92.8 | 194/194 | 143 s | 2568 MB | yes |
| bicycle | `loma-b` (default) | 94.4 | 194/194 | 197 s | 2392 MB | yes |
| bicycle | `aliked-flexglue` | 92.8 | 194/194 | 284 s | 2492 MB | yes, DINOv3 licence terms |
| kitchen | `aliked-lightglue` | 91.4 | 279/279 | 287 s | 1432 MB | yes |
| kitchen | `disk-lightglue` | 87.3 | 279/279 | 290 s | 2446 MB | yes |
| kitchen | `loma-b` (default) | 92.8 | 279/279 | 380 s | 2376 MB | yes |
| kitchen | `aliked-flexglue` | 92.0 | 279/279 | 482 s | 2124 MB | yes, DINOv3 licence terms |
| room | `aliked-lightglue` | 92.9 | 311/311 | 214 s | 1530 MB | yes |
| room | `disk-lightglue` | 94.1 | 311/311 | 282 s | 2580 MB | yes |
| room | `loma-b` (default) | 95.4 | 311/311 | 365 s | 2680 MB | yes |
| room | `aliked-flexglue` | 93.6 | 311/311 | 494 s | 2454 MB | yes, DINOv3 licence terms |

### ETH3D high-res (38-76 DSLR photos, 6048 x 4032, laser-scan reference poses)

| scene | front end | AUC@3 | registered images | total time | peak memory | commercial use |
|---|---|---|---|---|---|---|
| facade | `aliked-lightglue` | 62.6 | 76/76 | 121 s | 2324 MB | yes |
| facade | `disk-lightglue` | 44.2 | 76/76 | 132 s | 2974 MB | yes |
| facade | `loma-b` (default) | 59.0 (58.8-59.3) | 76/76 | 233 s | 3418 MB | yes |
| facade | `aliked-flexglue` | 71.0 | 76/76 | 261 s | 3100 MB | yes, DINOv3 licence terms |
| courtyard | `aliked-lightglue` | 25.4 | 38/38 | 58 s | 2286 MB | yes |
| courtyard | `disk-lightglue` | 28.4 | 38/38 | 62 s | 2936 MB | yes |
| courtyard | `loma-b` (default) | 77.0 | 38/38 | 85 s | 3416 MB | yes |
| courtyard | `aliked-flexglue` | 58.5 (58.0-59.1) | 38/38 | 126 s | 3098 MB | yes, DINOv3 licence terms |
| delivery area | `aliked-lightglue` | 37.9 (35.3-40.5) | 40/44 | 53 s | 2292 MB | yes |
| delivery area | `disk-lightglue` | 46.6 | 40/44 | 61 s | 2944 MB | yes |
| delivery area | `loma-b` (default) | 82.0 (80.8-83.2) | 44/44 | 101 s | 3416 MB | yes |
| delivery area | `aliked-flexglue` | 52.1 (50.1-54.1) | 44/44 | 118 s | 3098 MB | yes, DINOv3 licence terms |

### Mean over the scenes

| front end | Mip-NeRF 360 AUC@3 (6 scenes) | ETH3D AUC@3 (3 scenes) | total time Mip / ETH3D | peak memory | commercial use |
|---|---|---|---|---|---|
| `aliked-lightglue` | 93.6 | 41.9 | 175 s / 77 s | 1.5 / 2.3 GB | yes |
| `disk-lightglue` | 94.0 | 39.7 | 192 s / 85 s | 2.6 / 3.0 GB | yes |
| `loma-b` (default) | 95.9 | 72.7 | 256 s / 140 s | 2.7 / 3.4 GB | yes |
| `aliked-flexglue` | 93.9 | 60.5 | 353 s / 169 s | 2.5 / 3.1 GB | yes, DINOv3 licence terms |

Recommendation:

- **`loma-b`** (the default) is the most accurate: better than `aliked-lightglue` on 8 of 9 scenes (+1 to +3 AUC@3 on
  Mip-NeRF 360, +15 to +52 on the two wide-baseline ETH3D scenes, where it is the only one with correct poses; its one
  loss, facade, is 3.6 points) and it registers every image. The cost is about 2x the front-end time (1.5x the total
  with the mapper), 1.5-1.8x the GPU memory and 2.9 GB of weights.
- **`aliked-lightglue`** (`--matcher aliked-lightglue`) is the fast alternative: the fastest and smallest front end
  (1.5-2.3 GB peak, 50 MB of weights), registers every image on 8 of the 9 scenes and reaches 91-96 AUC@3 on the
  Mip-NeRF 360 scenes. Use it when a minute of time or 1 GB of GPU memory matters more than the last points of pose
  accuracy, or on scenes without wide baselines.
- `disk-lightglue` ties `aliked-lightglue` overall (better on 6 scenes, worse on 3, by -18 to +2.5). `aliked-flexglue`
  ties `aliked-lightglue` on Mip-NeRF 360 and is the best on facade, but 5x slower; its DINOv3 backbone weights carry
  Meta's DINOv3 licence terms.
- These are 6 indoor / garden scenes and 3 outdoor building scenes; other image sets can rank differently. Six of
  the nine scenes were run once; on the repeated ones the results move by up to 1 (facade) to 5 (delivery area)
  AUC@3 between runs, so differences of that size on the ETH3D scenes are not meaningful.

The default compute dtype (bfloat16 for `loma-b`) loses no SfM accuracy: in float32 the poses are the same within
the run-to-run range (garden 97.7 vs 97.7, facade 59.0 vs 59.8) at 2x the front-end time.

Every single run and the noise measurements are kept in the maintainers' measurement log (2026-11-13, 2026-11-14).

## From the model to a surface

`multiview.mvs_views("scene/out", "scene/images")` picks the best source views and a depth range for every photo of the
model, ready for MVSAnywhere or PatchmatchNet, and `multiview.fuse` makes one mesh of the depth maps:
[Photos to a dense surface](api/multiview.md#photos-to-a-dense-surface).

## Panoramas

`matching.stitch` joins photos taken from one standpoint into one panorama, the way OpenCV's `Stitcher` and Hugin do:
matches between the photos give homographies, a bundle adjustment finds every photo's rotation and focal length,
the horizon is straightened, and the photos are projected, corrected for exposure and blended.

```python
from fastforks import matching

pano = matching.stitch("trip/pano")  # a folder or a list of photos; matcher="aliked-lightglue"
pano.image, pano.mask  # [3, H, W] in [0, 1], [H, W] bool (where a photo covers the panorama)
pano.used, pano.focals  # photos that joined (others are left out with a warning), focal lengths in pixels
```

`projection="auto"` picks planar for a narrow view (straight lines stay straight), cylindrical for a wide
horizontal one and spherical for rows of photos or full circles. `blend="feather"` is faster than the default
multi-band blending but blurs where the photos disagree. For long ordered sequences pass `pairs` (e.g. each photo
with the next) instead of matching all pairs. The camera should turn, not move: moving between photos gives ghosts
at the seams. Lens distortion is not modelled.

## Localisation in an SfM model

`matching.localize` finds the pose of a new photo in a COLMAP model (from `sfm`, COLMAP or a dataset): the `k`
most similar registered images (`megaloc` retrieval, default 10) are matched with the photo, every match that lands
on a triangulated keypoint becomes a 2D-3D match, and P3P RANSAC (`estimate_absolute_pose`) solves the pose. The
model is read in pure Python (`matching.read_colmap_model`, `.bin` or `.txt`); pycolmap is not needed.

```python
from fastforks import matching

loc = matching.Localizer("scene/sparse/0")  # images from scene/images (or pass images=); matcher="loma-b"
pose = loc("new_photo.jpg", K=None)  # K: [3, 3] intrinsics; default searched (see below)
pose.ok, pose.R, pose.t, pose.center  # x_cam = R X + t (model frame); center = camera position
pose.num_inliers, pose.references  # inlier 2D-3D matches, the reference images used
json.dumps(pose.to_dict())  # ok, R, t, center, K, num_matches, num_inliers, references [{name, score, matches}]
```

`Localizer` describes the reference images once; `matching.localize(photo, model)` does it per call. Check `ok`
(enough inliers) before using the pose. Without `K` the query starts from the camera of a reference photo with the
same aspect ratio (its distortion included), else a centred camera with 1.2 x the long side, and the focal length is
searched (0.46 to 2.2 x the start, refined to 0.5 %; the lowest robust reprojection error wins, the reference camera
is kept unless clearly worse), so a centre crop or a zoom needs no `K`. An off-centre crop moves the principal point and still needs `K`. A photo turned by 90 or 180
degrees is turned back: the four turns are compared by retrieval, and the best one is matched too when it is not
the photo as given (the pose with more inliers wins; the pose and the points stay in the pixels of the photo as
given). Without retrieval (`retrieval=None`) turned photos are matched as given: `aliked-lightglue` is not rotation
invariant, `loma-b` mostly is.

On Mip-NeRF 360 garden (24 photos held out of a COLMAP model built without them, poses compared with the dataset's
after a similarity fit): `loma-b` 0.03 degrees and 0.5 % of the camera spacing (median), 1.5 s per photo;
`matcher="aliked-lightglue"` 0.06 degrees and 1.1 %, 0.27 s. Photos of another scene came back with `ok` false.
Without `K`, 1.2 and 1.3 x centre zooms and photos turned by 90 degrees either way were all localised within 2 degrees
on 5 scenes (30 photos, `aliked-lightglue`; median 0.08 degrees); a turned photo takes about twice as long.

## Change detection

`matching.detect_changes(before, after)` finds what changed between two photos of the same place: `after` is
aligned onto `before`, each pixel is scored by the feature distance (DINOv2 patches) and the photometric
difference, both taken where `after` covers `before`, an Otsu threshold splits changed from unchanged, and the
connected regions become boxes.

```python
from fastforks import matching

ch = matching.detect_changes("before.jpg", "after.jpg", align="homography")
ch.mask, ch.score, ch.valid  # [H, W] in before's pixels: changed, score in [0, 1], covered by after
ch.boxes, ch.areas  # [N, 4] x0, y0, x1, y1 pixels, areas in pixels, largest first
json.dumps(ch.to_dict())  # width, height, align, homography, threshold, changed / covered fraction, boxes
```

`align="homography"` (default, `aliked-lightglue`) suits a fixed camera, a tripod taken down and set up again, or
a flat scene; `"warp"` (dense `romav1` warp) suits other standpoints with small parallax: occlusion edges of near
objects then show as change. `"none"` takes already aligned photos. `features=None` uses the photometric difference
only (fast, but sensitive to light changes). `threshold` fixes the score threshold; `min_area` drops small regions
(fraction of the image).
