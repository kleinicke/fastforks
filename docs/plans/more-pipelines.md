# More pipelines: proposal

Status (2026-11-27): this is only a proposal. Nothing here is built. It was researched on `dev/v0.3.1`
(`wt-v031-comfy`). A pipeline here means one call that chains several fastforks models and/or classical algorithms.
Each one is a function in the task module it belongs to (as `matching.sfm`), plus a ComfyUI node with IMAGE / MASK /
STRING (JSON) / file outputs.

Scope note: `fastforks-next.md` puts "stateful systems (SLAM, SfM pipelines)" out of scope, and `roadmap.md` plans
TSDF and meshing in `fastsplat.mesh`. `matching.sfm` was built anyway. The candidates below have no per-scene training
and keep no state after the call. #5 and #8 overlap with fastsplat; see "Decisions for the user".

## What already exists

| pipeline | file | chain |
|---|---|---|
| SfM front end + mapper | `src/fastforks/matching/sfm.py` (`colmap_database`, `reconstruct`), CLI `fastforks sfm`, ComfyUI `nodes_sfm.py` | retrieval pairs -> sparse / dense matching -> GPU F-RANSAC -> COLMAP DB -> pycolmap mapper |
| geometric verification | `matching/_api.py` (`verify`), `matching/relative_pose.py`, `kernels/ransac` | 5-pt E / 7-8-pt F RANSAC + LM, `recoverPose`, midpoint triangulation (private) |
| absolute pose | `matching/absolute_pose.py` | P3P RANSAC + refinement (torch + kernels) |
| calibrated stereo | `stereo/calibrated.py`, `stereo/pipeline.py` (`run_many`), `stereo/geometry/*` | calib file (13 formats) -> rectify -> stereo net -> metric depth -> PLY / LAS |
| camera models | `stereo/geometry/cameras.py` | pinhole, OpenCV, KB4, Fisheye624, EUCM, UCM, DS, FOV, E57 ... project / unproject |
| multiview export | `multiview/_api.py` (`save`, `save_scene`, `unproject`), `_scene.py`, `_gaussians.py` | feed-forward poses + depth -> PLY / COLMAP / nerfstudio scene / Gaussians |
| depth -> cloud | `depth/_api.py` (`DepthResult.points`, `.save(".ply")`) | metric depth + intrinsics -> coloured cloud |
| object tracking | `detection/_tracks.py` (`ByteTracker`, `track_objects`), `shared/box_kalman` | detector -> Kalman + Hungarian |
| video masks / matte / depth | `promptable_segmentation/_api.py` (`video`, SAM 2 + SAMURAI), `matting` (`video`), `depth` (`video`) | first-frame prompt -> propagation |
| face restore | `integrations/comfyui/faces.py`, node `FaceRestore` | landmarks -> similarity align -> restore -> paste with a feathered mask |
| OCR | `ocr/_runner.py`, `_db.py`, `_crop.py` | DB text detection -> quad perspective crop (torch, OpenCV-exact) -> recogniser |
| volume I/O | `volume/_nifti.py`, `volume/_resample.py` (`fill_holes` in torch) | NIfTI / DICOM -> nnU-Net -> labels NIfTI |
| ComfyUI wiring | `integrations/comfyui/nodes*.py` (`Warp`, `Inpaint`, `RemoveBackground`, `VideoSegment`, `PointTrack`) | single steps; Detect to Segment is planned in `comfyui-pipelines.md` |

None of these exist anywhere in `src/` or `integrations/` (checked with grep): homography, stitching, stabilisation,
TSDF, marching cubes, mesh writers, ICP, Sim(3)/Umeyama, plane fit, 3D connected components, path smoothing.

## Shared building blocks (build once, small)

| id | block | used by | note |
|---|---|---|---|
| B1 | homography / affine RANSAC (4-pt DLT, 2-pt similarity), batched over pairs | 1, 3, 7, 9, 13 | plugs into the `_Scorer` protocol of `relative_pose.py`; torch first, kernel later |
| B2 | marching cubes + mesh writers (PLY with faces, OBJ, STL, GLB) | 5, 8, 14 | torch: the standard 256-case tables, edge interpolation; `stereo/geometry/ply.py` writes points only today |
| B3 | Sim(3) Umeyama, scale/shift fit of mono depth to sparse metric points | 4, 5, 6, 15 | ~50 lines; robust (IRLS / RANSAC) |
| B4 | plane RANSAC, PCA oriented box | 5, 6 | torch |
| B5 | connected components 2D / 3D (label propagation), small-island removal | 7, 8, 13 | `kernels/edge_components` is 2D 4-connected; 3D in torch |
| B6 | temporal filters: Gaussian path smoothing, One-Euro | 3, 12 | numpy |
| B7 | public DLT triangulation | 2, 4, 9 | the midpoint code exists privately in `relative_pose._recover_pose` |

All seven are plain PyTorch / numpy. The core allowlist (`tests/test_policy.py ALLOWED`) is torch, numpy, PIL,
platformdirs, safetensors and isal, so OpenCV is not a runtime option. It stays a test reference only, as in `_crop.py`.

## Ranking

Effort: S < 1 week, M 1-3 weeks, L > 3 weeks (one agent, incl. tests and docs). Plain = only torch / numpy / PIL
(+ existing extras). The licence column is for the default models; `nc` options are labelled.

| # | pipeline | one-line goal | effort | value | plain | licence (defaults) |
|---|---|---|---|---|---|---|
| 1 | Panorama stitching | photos -> one panorama | M | high (ComfyUI, phones, drones) | yes | clean |
| 2 | Two-photo depth | two uncalibrated photos -> rectified stereo depth + cloud | S | high (no stereo rig needed) | yes | clean |
| 3 | Video stabilisation | shaky video -> steady video | S-M (after B1) | high (ComfyUI video) | yes | clean |
| 4 | Video to posed scene | phone video -> COLMAP / nerfstudio scene | M | high (splatting, fastsplat input) | yes (+ `sfm` extra) | clean |
| 5 | Dense mesh | posed images -> fused depth -> TSDF -> mesh | L | high (photogrammetry, robotics) | yes | clean with MapAnything / stereo; MVSAnywhere nc |
| 6 | Metric measurement | photo (+ click / text) -> sizes, distances, area | S | medium-high (logistics, real estate) | yes | clean |
| 7 | Document scanner | photo of a page -> flat page + text (+ PDF) | M | high (general users) | yes | clean (2 small Apache ports) |
| 8 | Volume post-processing | labels -> clean labels, organ stats, meshes | S-M | medium-high (medical research, 3D print) | yes | clean |
| 9 | Visual localisation | query photo + SfM model -> camera pose | S-M | medium (AR, robots) | yes (+ `sfm`) | clean |
| 10 | Video object removal | video + prompt -> object removed | M | high in ComfyUI, quality risk | yes | clean (ProPainter would be nc) |
| 11 | Text-prompted video instances | video + "person" -> tracked masks per ID | S | high (ComfyUI, annotation) | yes | clean |
| 12 | Pose video | video -> per-person keypoints with IDs, smoothed | S | medium-high (ComfyUI ControlNet, sports) | yes | clean |
| 13 | Change detection | two photos of a scene -> change mask / boxes | S-M | medium (inspection, construction) | yes | clean |
| 14 | Depth effects | refocus / bokeh, relight, 3D parallax clip | S each | high in ComfyUI | yes | DA-v2-S and DA3 Metric. MoGe-2 weights are non-commercial. |
| 15 | Camera tracking (matchmove) | video -> per-frame cameras for Blender / VFX | M | medium | yes | LingBot-Map Apache; VGGT nc |
| 16 | Anonymisation | image / video -> faces (+ people) blurred | S | medium (dashcam, street data) | yes | clean |
| 17 | Dataset curation | folder -> near-duplicate groups, outliers, text search | S | medium (ML users) | yes | clean |

Order of work: B1 -> 1 -> 3; B7 -> 2; B3 -> 4 -> 5 (with B2) -> 8 (reuses B2). 6, 11, 12, 14 can be done at any time.

## Top 8 in detail

### 1. Panorama stitching: `matching.stitch(images) -> Panorama`
- Steps: `retrieval.pairs` for unordered sets (MegaLoc, MIT), or neighbours only for ordered sets -> sparse matches
  (`aliked-lightglue` Apache/BSD, `xfeat` Apache; dense `romav2` optional) -> **B1** homography RANSAC per pair ->
  maximum spanning tree on inlier counts -> rotation-only bundle adjustment (per-image R + f, LM in torch; or a
  homography chain for flat scenes / scans) -> spherical / cylindrical / planar warp (`grid_sample`) -> gain
  compensation (least squares per image) -> multi-band (Laplacian pyramid) blending with distance-transform weights.
  An optional MASK input or `promptable_segmentation` lowers seam weights on people or other moving objects.
- In / out: list of images or a folder; out panorama `[H, W, 3]`, validity mask, JSON (per-image H / R / f, used images).
  ComfyUI: IMAGE batch in -> IMAGE + MASK + STRING.
- Exists: matchers, retrieval, the RANSAC scaffolding, `grid_sample`, camera models (spherical: `E57Spherical`).
  Missing: B1, rotation BA, warps, blending, exposure. Licence: all own code. OpenCV's `Stitcher` (Apache-2.0) is
  the reference in tests.

### 2. Two-photo depth: `stereo.from_photos(left, right, model=...) -> StereoView`
- Steps: intrinsics from EXIF or `calibration` (GeoCalib, AnyCalib; Apache) -> matches -> `estimate_pose` (exists)
  -> `StereoRig.from_poses` + `rectify` (exist; Bouguet from R, t) -> stereo net on the rectified pair (`igev-stereo`,
  `raft-stereo` MIT; FoundationStereo nc) -> depth in baseline units. The scale is set by a user baseline in metres
  or by **B3** against a metric mono depth (MoGe-2, non-commercial weights).
- If the baseline is too large or the cameras rotate too much for rectification, fall back to `multiview` (MapAnything).
- In / out: two images (+ optional baseline / K); out `StereoView` (depth, cloud, `save(".ply")`), JSON rig.
  ComfyUI: the `Stereo` node gets "uncalibrated pair" mode.
- Exists: nearly all of it (`matching/relative_pose.py`, `stereo/geometry/rig.py`, `rectify.py`, `calibration`).
  Missing: glue, EXIF focal reader (PIL), scale option, a baseline-angle sanity check. Effort S.

### 3. Video stabilisation: `flow.stabilize(frames) -> StabilizedVideo`
- Steps: frame-to-frame motion from sparse tracks (`locotrack` Apache, `alltracker` MIT) or flow (`neuflow-v2` Apache,
  `sea-raft-s` BSD) -> **B1** similarity / homography RANSAC per frame (optional foreground mask from `segmentation`
  or SAM 2 to ignore movers) -> accumulate trajectory -> **B6** smoothing (Gaussian, with a crop budget) -> warp ->
  fixed crop, or border fill (previous frames warped by flow, then LaMa, Apache).
- In / out: frames (`[T, H, W, 3]` / file list); out frames, per-frame transforms JSON, crop box. ComfyUI: IMAGE batch
  in / out + strength / crop sliders.
- Exists: flow, tracking, `Warp` node, LaMa. Missing: B1, B6, the crop and fill logic. Rolling-shutter correction is
  not planned.

### 4. Video to posed scene: `matching.video_scene(video, out) -> SceneStats`
- Steps: keyframe selection (blur = Laplacian variance, overlap = median flow or retrieval similarity) -> camera
  prior from `calibration` (one camera: `single_camera` exists) -> pairs = sequential window + `retrieval.pairs`
  loop closures -> `sfm.reconstruct` (exists) **or** a feed-forward path (`lingbot-map` Apache, streaming, up to 1024
  views; `mapanything-apache`) with **B3** chunk alignment -> `save_scene` (COLMAP / nerfstudio, exists) + optional
  sky / people masks (`segmentation`) for splat training.
- In / out: video file or frames; out a scene folder (images, `sparse/`, `transforms.json`, masks), stats JSON.
  ComfyUI: IMAGE batch in -> folder path STRING.
- Exists: SfM, retrieval, `save_scene`, calibration. Missing: frame selection, sequential pair mode in
  `colmap_database` (today only retrieval top-k), writing the calibration prior into the DB camera, video decode
  (frames only, or an optional PyAV extra (BSD-3; check its bundled FFmpeg build licence)). Value: this is the
  input fastsplat needs.

### 5. Dense mesh: `multiview.fuse(views, ...) -> Mesh` (+ `reconstruct_mesh(images)`)
- Steps: poses (#4 or `multiview` feed-forward) -> per-view metric depth with confidence: `multiview` MVS
  (PatchMatchNet MIT; MVSAnywhere nc), calibrated stereo, or mono depth aligned with **B3** to SfM points / depth
  completion (`prompt-depth-anything`, `any2full`; check cards) -> multi-view consistency filter (reproject into
  k neighbours, keep agreeing depths) -> TSDF fusion (dense or hashed voxel grid in torch, with a settable minimum
  weight; Open3D's default of 3 gave empty sparse-view meshes) -> **B2** marching cubes -> small-component removal
  (**B5**) -> coloured PLY / GLB; the fused point cloud is an alternative output.
- In / out: `MultiViewResult`, SfM folder or images; out mesh file + fused cloud + stats. ComfyUI: path STRING + a
  preview IMAGE.
- Exists: poses, MVS / stereo / mono depth, `unproject`, PLY writer for points. Missing: filter, TSDF, B2, B3. Poisson
  meshing only via optional Open3D (MIT; wheels lag new Python versions, check before adding an extra).
- Overlap: `fastsplat.mesh` plans the same TSDF for rendered depth. Proposal: the depth-agnostic TSDF + marching
  cubes live here, and fastsplat calls them (needs the user's OK). Effort L.

### 6. Metric measurement: `depth.measure(image, mask | points) -> Measurement`
- Steps: metric depth + intrinsics (Depth Anything 3 metric or non-commercial MoGe-2; or a calibrated
  `StereoView` for precision) -> object mask (prompt points / box -> SAM 2 Apache, or text -> Grounding DINO / OWLv2
  Apache -> SAM 2) -> masked 3D points (edge pixels eroded) -> **B4** support-plane RANSAC + PCA oriented box ->
  length / width / height, area on the plane, distance between two clicked points, optional volume (points above the
  plane).
- In / out: image (+ prompts, optional K / stereo calib); out JSON (values with an error estimate from the depth
  confidence) + an overlay IMAGE. ComfyUI: IMAGE + MASK -> STRING + IMAGE.
- Exists: depth points, calibration, stereo points, SAM 2, detection. Missing: B4, glue, overlay. The docs must say
  that the error grows with distance and that mono metric depth is only accurate to a few percent.

### 7. Document scanner: `ocr.scan(image) -> ScannedPage`
- Steps: page outline: a segmentation mask (BiRefNet MIT, or SAM 2 with a centre box) -> polygon -> quad by
  4-corner RANSAC on the contour; MLSD lines (Apache) as a refinement -> perspective rectify (`ocr/_crop.perspective`
  + `crop_quads` exist, OpenCV-exact) -> optional dewarp of curved pages with UVDoc (new small port; PaddleX ships it
  as Apache-2.0, original repo licence to check) -> page orientation (PP-LCNet doc-ori, Apache, new small classifier
  port) -> optional clean-up (NAFNet MIT denoise / deblur, adaptive binarisation) -> PP-OCRv5 (exists) -> reading
  order -> text + JSON lines; optional PDF with a text layer (own minimal writer; PIL writes image-only PDFs).
- In / out: photo; out rectified IMAGE, STRING text, JSON (quads, lines), `.pdf`. ComfyUI: IMAGE -> IMAGE + STRING.
- Exists: OCR, perspective crop, matting / SAM, MLSD, NAFNet. Missing: quad fit, 2 small ports, reading order, PDF text.

### 8. Volume post-processing: `volume.postprocess(result) -> labels + stats` and `volume.meshes(result, folder)`
- Steps: TotalSegmentator labels (Apache, exist) -> per label keep the largest connected components / drop islands
  below N ml (**B5**, 3D, GPU) -> hole fill (`_resample.fill_holes` exists) -> optional morphological smoothing ->
  statistics per label: volume in ml (spacing from `VolumeMeta`), mean / std intensity (HU), bounding box,
  centroid in scanner coordinates (affine) -> **B2** marching cubes per label + Taubin smoothing + decimation
  (own code; `fast-simplification` MIT as an optional extra) -> STL / OBJ / GLB in scanner (RAS / LPS) coordinates.
- In / out: NIfTI / DICOM or `VolumeResult`; out cleaned NIfTI, `statistics.json` (TotalSegmentator's
  `--statistics` layout, so its users can switch), mesh files. ComfyUI: `VolumeSegment` gets "clean" + "meshes"
  options, outputs STRING (JSON) + folder.
- Missing: B5 3D, stats, B2, smoothing. Avoid: `connected-components-3d` (LGPL-3.0), `pymeshfix` (AGPL-3.0),
  `pymeshlab` (GPL-3.0). `scipy.ndimage` (BSD-3) is a test reference only. Label "research use, not a medical
  device" as on the cards.

## Further candidates (9-17)

| # | steps (fastforks + classical) | exists | missing | licence notes |
|---|---|---|---|---|
| 9 Visual localisation `matching.localize(query, sfm_dir)` | MegaLoc top-k against the model's images -> match -> 2D-3D from pycolmap tracks -> `estimate_absolute_pose` (GPU P3P RANSAC) -> pose + inliers JSON | retrieval, matching, `absolute_pose.py`, `sfm.py` | reading points3D / tracks (pycolmap extra), descriptor cache of the reference set | clean (hloc is Apache, only a reference) |
| 10 Video object removal | prompt / text -> SAM 2 video masks -> dilate -> flow both ways (SEA-RAFT) -> propagate known background pixels into the hole along flow chains -> LaMa per frame for the rest -> temporal blend | SAM 2 video, flow, LaMa, `Warp`, `Inpaint` nodes | flow completion in the hole, propagation, blending | ProPainter (NTU S-Lab, nc) / E2FGVI (nc; check) only as optional `[nc]` ports later |
| 11 Text-prompted video instances | Grounding DINO / OWLv2 (Apache) or RT-DETR / D-FINE per frame -> `ByteTracker` -> SAM 2 masks per new track, propagated by `video`, re-prompted when IoU drops | detection, tracking, SAM 2 video | the per-track loop (as the planned Detect to Segment), ID-coloured MASK batch | clean; SAM 3 does text itself but has the SAM licence |
| 12 Pose video | detector -> `ByteTracker` -> top-down RTMPose / ViTPose (Apache) per track -> **B6** One-Euro smoothing -> skeleton video + JSON with IDs (OpenPose JSON for ControlNet) | detection, tracks, pose, `Pose` node | per-track pose loop, smoothing, OpenPose JSON writer | clean; Sapiens is nc |
| 13 Change detection | RoMa v2 warp or B1 homography -> align photo B to A -> DINOv3 / RADIO patch-feature cosine distance + photometric difference, masked by match certainty -> Otsu threshold -> **B5** components -> boxes | matching, features | glue, threshold, components | RoMa v2 includes DINOv3 licence terms (check the card); DINOv2 / SigLIP2 features are cleaner |
| 14 Depth effects | (a) refocus / bokeh: depth (DA-v2-S, MoGe-2) + matting alpha at the subject edge -> layered depth-of-field scatter blur; (b) relight: normals (MoGe, Marigold normals Apache) + depth -> Lambertian + shadow-free shading with a user light; (c) 3D parallax: depth -> point / mesh render along a camera path -> holes filled with LaMa | depth, normals, matting, LaMa | the three renderers (torch) | MoGe weights are non-commercial |
| 15 Camera tracking | LingBot-Map streaming cameras, or sequential matches + E / PnP (both exist) -> **B3** chunk alignment -> TUM trajectory, Blender camera script, nerfstudio JSON | `lingbot-map`, `estimate_pose`, `estimate_absolute_pose` | exporters, chunking past 1024 views | scope: close to SLAM; only the feed-forward path is proposed |
| 16 Anonymisation | RetinaFace (MIT) / YuNet (BSD-3) faces + optional person segmentation -> blur / pixelate; video: ByteTrack keeps faces between missed detections | pose (faces), `ByteTracker`, segmentation | blur glue | no licence-plate detector in the repo (would be a new detection card) |
| 17 Dataset curation | SigLIP2 / DINOv3 embeddings -> cosine top-k (torch matmul) -> union-find near-duplicate groups, outliers (low k-NN density), text search through the SigLIP2 text tower | features, retrieval | text tower in `features` (check), grouping | clean |

## Not proposed

| idea | why |
|---|---|
| full SLAM / VO with BA and loop closure | stateful, out of scope (`fastforks-next.md`); DROID-SLAM / DPVO / MASt3R-SLAM are external (MASt3R nc) |
| background replacement (matting + composite) | ComfyUI already has compositing nodes; `RemoveBackground` / `VideoMatte` cover the model part |
| upscale + interpolate + face-restore chains | the existing nodes are simply wired one after another; there is nothing new to compute |
| own Poisson reconstruction | large solver; use optional Open3D (MIT) if users ask |
| checkerboard calibration | no network involved; OpenCV / mrcal (Apache-2.0) do it well |
| OpenMVS densification | AGPL-3.0 (subprocess only, as in `roadmap.md`) |

## Dependency licences checked (pip metadata / PyPI JSON, 2026-11-27)

| package | version | licence | use |
|---|---|---|---|
| pycolmap | 4.2.1 | BSD-3-Clause | existing `sfm` extra (#4, #9) |
| nibabel | 5.5.0 | MIT | existing `nifti` extra (#8) |
| open3d | 0.20.0 | MIT | optional Poisson / reference only (#5) |
| scikit-image | 0.26.0 | BSD-3 | marching-cubes test reference |
| scipy | 1.18.1 | BSD-3 | `ndimage` test reference |
| opencv-python(-headless) | 5.0.0 | Apache-2.0 | test reference only (not in the runtime allowlist) |
| trimesh | 5.1.1 | MIT | not needed (own writers); test reference |
| fast-simplification | 0.2.0 | MIT | optional decimation (#8) |
| manifold3d | 3.5.5 | Apache-2.0 | not needed |
| PyMCubes | 0.1.6 | BSD-3 | not needed (own B2) |
| poselib | 2.0.5 | BSD-3 | not needed (own RANSAC exists) |
| filterpy | 2.0.0 | MIT | not needed (B6 is ~30 lines) |
| kornia / kornia-rs | 0.8.3 / 0.2.0 | Apache-2.0 | not needed |
| rerun-sdk | 0.24.1 | MIT OR Apache-2.0 | possible viewer for #4 / #5 / #15 (optional) |
| plyfile | 1.1.5 | **GPL-3.0+** | avoid (own PLY writer exists) |
| pymeshlab | 2025.7 | **GPL-3.0** | avoid |
| pymeshfix | 0.18.1 | **AGPL-3.0** | avoid |
| connected-components-3d | 4.1.1 | **LGPL-3.0+** | avoid (own B5) |

## Decisions for the user
1. Scope: are #4, #5 and #15 acceptable in fastforks, given the "no SfM / SLAM pipelines" rule in `fastforks-next.md`
   (which `matching.sfm` already broke)?
2. Owner of TSDF + marching cubes: fastforks (#5, #8, with fastsplat calling them) or `fastsplat.mesh`.
3. Small model ports for #7 (UVDoc dewarp, PP-LCNet page orientation): yes / no.
4. Optional `[nc]` video-inpainting port (ProPainter) for #10, or only the commercial-clean flow + LaMa pipeline.
5. Where these functions go: in the task modules, as here (`matching.stitch`, `flow.stabilize`, `ocr.scan`, ...), or
   in one new `fastforks.pipelines` namespace.

## Decisions taken (2026-11-27, autonomous run; reversible)
1. Scope: yes, built (the user asked for the proposed pipelines); stateless, no per-scene training.
2. TSDF + marching cubes live in fastforks (B2); fastsplat can call them later.
3. No UVDoc / PP-LCNet ports for now: the document scanner (#7) is deferred until a licence-clean port is decided.
4. No nc ProPainter option.
5. Functions go into the task modules (`matching.stitch`, `flow.stabilize`, ...), no new namespace.
Build order: B1-B7, then #2, #6, #1, #3, #8, #4, #5; ComfyUI nodes after the API review is applied.
