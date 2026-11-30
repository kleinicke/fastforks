# Classical and geometric pipelines, round 2: survey, status, design notes

Status (2026-11-28, `dev/v0.3.1-classical`, worktree `wt-v031-class`):
- **Built to the bar** (own PyTorch code, measured against the reference tools for accuracy, speed and memory):
  chessboard calibration (`fastforks.calibration.board`, `fastforks calibrate`, ComfyUI "Calibrate camera from a
  chessboard"). Numbers: `dev-repo results 2026-11-28_classical_pipelines.md`.
- **Built, tested on synthetic ground truth only** (not yet benchmarked against OpenCV): the photo stacks of round 1
  (exposure merge, focus stack, burst merge, clean plate, planar mosaic), ComfyUI "Merge photos" and "Mosaic flat
  scenes", workflow w26.
- **Design notes only**: the geometric pipelines below (registration, VO, bundle adjustment, hand-eye, markers,
  self-calibration).

The bar for a geometric pipeline: a commercially usable component (code and weights licence), reimplemented in
PyTorch where it is classical, then compared with the established tool (OpenCV / Open3D / COLMAP / PoseLib) on the
same data for accuracy, speed and peak memory, CPU and GPU. Losses are reported, not hidden.

## Survey: state of the art and licences (pip metadata / repo LICENSE, 2026-11-27)

| Area | Reference tools (licence) | What we use / reimplement | Excluded |
|---|---|---|---|
| Camera calibration | OpenCV `calibrateCamera` / `fisheye` / `findChessboardCornersSB` (Apache-2.0), Kalibr (BSD-3), MATLAB toolbox (proprietary), mrcal (Apache-2.0 / LGPL parts: not used) | own detector (saddle response + grid growth + sub-pixel fit) and LM solver: pinhole / radtan / opencv / kb4, rigs | - |
| Two-view and absolute pose | PoseLib (BSD-3), OpenCV (Apache-2.0), MAGSAC++ (in OpenCV) | own GPU RANSAC (`matching.estimate_pose`, `estimate_absolute_pose`): ties PoseLib on MegaDepth-1500 AUC, `docs/plans/gpu-pose-solver.md` | - |
| SfM | COLMAP 3/4 and GLOMAP (BSD-3), pycolmap (BSD-3), OpenMVG (MPL-2.0), hloc (Apache-2.0) | own front end (`matching.sfm`: retrieval, matching, GPU verification) + pycolmap mapper | VGGSfM weights (CC BY-NC) as default |
| Feed-forward reconstruction | VGGT (code: own licence, weights NC; commercial variant), MapAnything (Apache-2.0 variant), DA3 | `multiview` models (already ported) | NC weights only labelled |
| Point cloud registration | Open3D (MIT: FPFH, RANSAC, ICP, colored ICP), PCL (BSD-3), TEASER++ (MIT), KISS-ICP (MIT), GeoTransformer (MIT) | planned: FPFH + mutual matching + RANSAC / TEASER-style GNC + point-to-plane ICP in PyTorch | - |
| Visual odometry / SLAM | DROID-SLAM (BSD-3), DPVO / DPV-SLAM (MIT), RTAB-Map (BSD-3), MASt3R-SLAM (CC BY-NC-SA, weights NC) | planned: matcher / flow front end + windowed BA (below) | ORB-SLAM2/3 (GPL-3.0), OpenVINS (GPL-3.0), VINS-Fusion (GPL-3.0) |
| Bundle adjustment | Ceres (BSD-3), GTSAM (BSD-3), g2o (BSD core; LGPL parts), Theseus (MIT), PyPose (Apache-2.0) | planned: own batched Schur-complement LM in PyTorch | g2o LGPL modules |
| Markers | AprilTag 3 (BSD-2), OpenCV ArUco / ChArUco (Apache-2.0) | planned: own quad detector + code decoding | - |
| Hand-eye | OpenCV `calibrateHandEye` (Tsai, Park, Horaud, Andreff, Daniilidis; Apache-2.0) | planned: closed form + joint LM refinement | - |

## Calibration (built, measured)

Against OpenCV 5.0 on synthetic boards (distorted pinhole and KB4 fisheye, 60 views each) and the real OpenCV stereo
set (13 pairs, 2-fold hold-out):
- Accuracy: corner p95 0.090 px vs 0.106 (cv2 classic + cornerSubPix) vs 0.158 (SB); camera error 0.034 vs 0.047 px;
  real hold-out RMS 0.262 vs 0.290; epipolar dy 0.105 vs 0.127 px. The SB detector misses 2 of 13 real views.
- Speed: detection 3.9 ms/image on the GPU (batched, 1280 x 960) vs 9.4 ms cv2 classic and 62.6 ms SB; on the CPU
  we are slower (15.3 / 10.3 ms vs 9.4 / 3.7 ms). Solve 47 ms vs 18 ms (opencv model: slower, torch per-op cost),
  kb4 56 ms vs 104 ms (`cv2.fisheye`).
- Memory: 160 MB RSS (CPU detection, float32 pyramids) vs 11 MB; 446 MB reserved on the GPU.
- Open: CPU detection speed (uint8 / half pyramids, fewer passes), solver overhead (one fused residual + Jacobian
  per iteration, or `torch.compile`), ChArUco boards (partial views), a ComfyUI board detector preview.

## Design notes: the next geometric pipelines

Ranked by value / effort. Each names its data, metrics and reference tool so it can be built to the same bar.

1. **Point cloud registration** `multiview.register(source, target)`. FPFH (normals by PCA on a k-NN graph, SPFH
   histograms, weighted sum; all as batched tensor ops) -> mutual nearest neighbours in feature space -> GPU RANSAC on
   3-point samples (the kernel pattern of `estimate_pose`) or graduated non-convexity (TEASER++ style, no
   certification) -> point-to-plane ICP (Gauss-Newton, k-NN by a voxel hash or `torch.cdist` in chunks). Data:
   3DMatch / 3DLoMatch (registration recall, RRE, RTE), ETH laser registration. Reference: Open3D
   `registration_ransac_based_on_feature_matching` + `registration_icp`, TEASER++. Risk: k-NN memory on 100k+
   points (chunking, voxel downsampling first). Use: joining scans from `multiview.fuse` / `video_scene`, ComfyUI
   "Align point clouds". Effort M.
2. **Pose AUC for the matcher choice on more data.** Extend the MegaDepth-1500 table (`docs/data/relative_pose_eval.jsonl`)
   with ETH3D (two-view, GT from laser scans) and Mip-NeRF 360 (COLMAP poses as pseudo GT) so the default matcher of
   `sfm`, `stitch`, `mosaic` and the stacks is chosen on indoor / object scenes too. No new code, GPU sweep only. Effort S.
3. **Visual odometry + trajectory error** `flow.odometry(video)`. Front end: our flow (SEA-RAFT / MEMFOF) or a
   matcher on keyframes -> essential RANSAC for the first pair -> PnP (`estimate_absolute_pose`) for the next frames
   with depth from triangulation or a metric mono-depth model -> windowed BA (item 4). Data: TUM RGB-D fr1/fr2/fr3,
   EuRoC, KITTI odometry (latency only), metrics ATE / RPE after Sim(3) alignment (Umeyama). Reference: DPVO (MIT),
   DROID-SLAM (BSD-3), COLMAP on the same frames. Risk high: scale drift, pure rotation; a full SLAM with loop
   closure is out of scope. Effort L.
4. **GPU bundle adjustment** `matching.bundle_adjust(cameras, points, observations)`. Batched LM with the Schur
   complement on the points (block-diagonal 3x3 inverses), PCG on the reduced camera system, Huber / Cauchy loss,
   fixed intrinsics or shared ones. Data: BAL (Bundle Adjustment in the Large: Ladybug, Trafalgar, Dubrovnik, Venice),
   metrics final cost and time to 1e-6 relative decrease. Reference: Ceres (`SPARSE_SCHUR`, `ITERATIVE_SCHUR`),
   pycolmap BA, Theseus. Also speeds up our calibration solver (same LM). Effort L.
5. **ChArUco / AprilTag boards** in `calibration.board`: quad detection (adaptive threshold -> contours -> polygon
   fit, all as tensor ops is hard; a CPU numpy path first), bit decoding with the dictionaries (generated, not copied;
   AprilTag BSD-2 / OpenCV Apache-2 tables allowed). Gains: partial boards, many cameras with one board. Data:
   rendered boards (as for the chessboard) + real ChArUco sets. Reference: `cv2.aruco.CharucoDetector`, AprilTag 3.
   Effort M.
6. **Hand-eye calibration** `calibration.hand_eye(robot_poses, camera_poses)`: Park / Daniilidis closed form, then a
   joint LM on reprojection errors of the board corners (better than pose-only). Data: synthetic robot paths with
   noise; reference `cv2.calibrateHandEye` (all five methods) and `calibrateRobotWorldHandEye`. Effort S.
7. **Self-calibration from a video / photo set**: intrinsics from the SfM front end + pycolmap with shared
   intrinsics and a distortion model; compare with AnyCalib (single image) and with the board calibration as GT.
   Effort S-M (mostly plumbing; risk: degenerate motion).

Not proposed: dense SLAM / neural fields (covered by the splatting work in 001 / 014), IMU fusion (no data path in
the library), GPL SLAM systems as references beyond reading their papers.

## Round 1: photo stacks (built, synthetic tests only)

A classical pipeline here: one call that combines our models (matchers, flow, segmentation) with classical geometry
or photometry, as `matching.stitch`, `flow.stabilize`, `depth.measure`, `stereo.from_photos`, `multiview.fuse`. Each
is a library function plus a ComfyUI node (`integrations/comfyui/nodes_photo.py`) and a workflow. Already built (not
proposed again): stitch, stabilise, measure, two-photo depth, fuse / mesh, video scene, volume post-processing,
localise, change detection, curate, refocus / relight / parallax, object removal, document scan, anonymise.

Effort: S < 2 days, M 2-5 days, L > 5 days (one agent, incl. tests and docs). All candidates are plain PyTorch /
numpy (core allowlist), no new dependency, own code; OpenCV only as a test reference.

| # | pipeline | chain (models + classical) | value | effort | risk | GT for the tests |
|---|---|---|---|---|---|---|
| 1 | **Exposure merge (HDR + exposure fusion)** `restoration.merge_exposures` | matcher (brightness-normalised) -> homography to the middle exposure -> exposure ratios from the pixels (or EXIF-free user EVs) -> Mertens fusion (Laplacian pyramid) **or** Debevec radiance merge (hat weights, reference deghosting) + Reinhard tone map, `.hdr` writer | high (phones, real estate, ComfyUI photo) | M | medium: unknown camera response (sRGB assumed, or estimated with Debevec from given EVs) | brackets rendered from DIV2K with a synthetic radiance range, 8-bit, noise, hand shake |
| 2 | **Focus stacking** `restoration.focus_stack` | matcher -> similarity (focus breathing) or homography to the middle frame -> Laplacian focus energy -> per-pixel argmax + sub-frame peak -> multi-band blend of the winner masks; index map = depth from focus | medium-high (macro, microscopy, product shots) | S-M | low-medium: halos at depth edges (all stackers have them), textureless areas pick arbitrary frames (low weight there) | Middlebury 2014 image + GT disparity, defocus blur proportional to the disparity offset per slice, breathing |
| 3 | **Burst merge (denoise)** `restoration.merge_burst` | optical flow (reference -> frame, at a reduced size) -> backward warp -> forward-backward + noise-scaled photometric weights (Immerkaer noise estimate) -> robust weighted mean | high (low-light phone bursts, video frames to a clean still) | M | medium: wrong flow on strong noise (flow at a smaller size), movers fall back to the reference | DAVIS frames (real motion) + synthetic Gaussian noise, the clean middle frame as GT |
| 4 | **Planar mosaic** `matching.mosaic` | matcher on all / consecutive pairs -> homography RANSAC -> max spanning tree -> chained homographies -> global Levenberg-Marquardt on the transfer errors -> gain compensation -> multi-band blend | high (whiteboards, walls, documents, microscope slides, nadir drone shots of flat ground; `stitch` says flat scans are not supported) | M | medium: non-planar scenes (parallax), drift on long chains without loop pairs | perspective views of a DIV2K image (known homographies) |
| 5 | **Clean plate / background** `restoration.clean_plate` | matcher -> homography to a reference (hand-held) or none (tripod, camera trap) -> optional exclusion masks (Segment, people) -> masked per-pixel median -> foreground masks (MAD threshold, opening, parts) -> boxes | high (tourist removal, camera traps, plates for VFX, static-camera background subtraction) | S-M | low-medium: movers that stay in > half the frames need the exclusion masks | DIV2K background + random pasted occluders per frame + jitter + noise |
| 6 | Colour calibration (ColorChecker / grey card) | user quad or mask of the chart (or detection later) -> homography to the 4x6 grid -> patch means -> 3x3 CCM in linear RGB (least squares, with an exposure term), white balance from a grey mask | medium (product photography, scientific imaging) | S | medium: automatic chart detection would need a detector card; with a quad input low | rendered charts with known CCM |
| 7 | Vignetting / flat-field | flat-field division (given flat), or radial polynomial fitted from the overlaps of a stitch / mosaic set (Goldman) | medium-low | S | low | synthetic vignette on DIV2K |
| 8 | Lens distortion from lines (plumb line) | line segments (MLSD / Anyline edges) -> division-model fit making the lines straight -> undistort; AnyCalib already estimates distortion from one image | medium | M | medium-high: needs many long straight lines; overlaps with AnyCalib | rendered grid with known distortion |
| 9 | Ground plane / scene scale | metric depth (MoGe-2) -> plane RANSAC (floor) -> gravity-aligned cloud, scale from a known length (a clicked pair) -> rescaled PLY / measurements | medium (AR, measuring) | S | low; overlaps with `depth.measure` (which fits the support plane) | rendered planes |
| 10 | Multi-frame super-resolution | burst alignment (#3) at sub-pixel accuracy -> shift-and-add / kernel regression on a 2x grid (Wronski et al.) | high if it works | L | high: needs very accurate sub-pixel flow on noisy frames; demosaicking-free JPEG input loses most of the gain | DIV2K shifted / downsampled bursts |
| 11 | Floor plan / planes from depth | depth + normals -> multi-plane RANSAC -> walls / floor segmentation, top-down plan of the walls | medium | M | medium-high: mono depth bends walls (known artefact) | synthetic rooms |
| 12 | Long exposure from video | flow / homography alignment -> mean (motion blur of water, light trails) with a sharp static background from the median | medium (ComfyUI photo effect) | S | low; a few lines on top of #5's alignment | not needed (an effect) |

Built: 1-5, the highest value with ground truth we can generate; they share one alignment step
(`restoration/_stack.py`). Not yet compared with OpenCV `createMergeMertens` / `createMergeDebevec` / `Stitcher`:
to do before calling them done. Next candidates: 6 (with a quad input), 12 (small), 9. Not planned: 10 (risk), 11
(mono-depth artefacts), 7 and 8 (niche or covered by AnyCalib).

## Design decisions (built ones)

- Library placement: photometric merges in `restoration` (`merge_exposures`, `focus_stack`, `merge_burst`,
  `clean_plate`), the geometric one in `matching` (`mosaic`, next to `stitch`). One shared module
  `restoration/_stack.py`: loading a stack (paths, folder, batch; one size), alignment to a reference
  (`"homography"` / `"similarity"` with a matcher, `"flow"` with a flow model, `"none"`), and the Laplacian pyramid of
  `matching/stitch.py`.
- Every result carries what was used (`aligned`, per-frame inliers or flow consistency, frames left out with a
  warning) and the per-stage seconds. Frames that cannot be aligned are left out with a `UserWarning`, never merged
  misaligned; if fewer than 2 frames remain, `InputError`.
- ComfyUI: one group module `nodes_photo.py`; IMAGE batch in, IMAGE / MASK / STRING (JSON) out; `align = none`
  runs without loading a model; `.hdr` files go under ComfyUI's output folder.
