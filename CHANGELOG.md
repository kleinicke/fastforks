# Changelog

## Unreleased

- Linux: CUDA graphs now work for any input size, layout and weights. Until now they needed an exact match in a
  table of measured workloads, so most real inputs ran without them. Each model times itself while it runs and keeps
  a graph only where it saves time (see [repeated sizes](docs/usage.md#video-and-repeated-sizes)).
  `FASTFORKS_CUDA_GRAPHS=0` turns graphs off. Small models keep graphs for up to 8 input sizes (it was 1 or 2), so a
  server's changing batch sizes all run at full speed.
- `model.tune_cuda_graphs` and `model.tune_cuda_graphs_for` are no longer needed. They still work with a warning and
  are removed after 2027-01-20.
- `features`: CLIP, SigLIP 2, BioCLIP and PE-Core resize photos to the square they were trained at (`model.input_size`),
  as their authors do; until now they ran at the photo's own size. ImageNet kNN top-1 of `siglip2-b16-256` 34.7 -> 41.7 %,
  `clip-b16-openai` 31.5 -> 34.0 %, `siglip2-b16-512` 41.8 -> 42.5 %, `pe-core-s16-384` 33.5 -> 34.1 %, 2 to 9 times as
  fast. Embeddings change: compute stored ones again, or pass `size=(height, width)` to keep the old ones.
- `interpolation`: FILM, `ema-vfi` and `ema-vfi-small`, which are trained for the middle frame only, reach other times by
  middle frames of middle frames (4x interpolation of DAVIS, PSNR of the frames at 0.25 and 0.75: +1.5, +4.1 and
  +3.8 dB). A frame at 0.25 now takes two runs.
- OMNI-DC: the samples of a depth prompt of another size than the photo are placed at the pixels they belong to; the
  nearest resize until now repeated or dropped them (iBims-1, 192x256 prompt: AbsRel 0.025 -> 0.005).
- Point trackers and MatAnyone decode the next files of a video in background threads (24 PNG frames of 1080 x 1920:
  LocoTrack-S 1.14 -> 0.31 s, CoTracker3 online 1.42 -> 0.36 s, MatAnyone 2.02 -> 1.95 s).
- GeoCalib: large photos are shrunk faster and with less memory: a 12 megapixel photo takes 436 instead of
  676 MB and 5 ms less (RTX 5060 Ti); on the CPU a 1080p photo takes 54 instead of 219 ms.
- GeoCalib says how sure it is: `result.extras` has `roll_uncertainty`, `pitch_uncertainty` and `vfov_uncertainty`
  (radians). On LaMAR photos the median error of the field of view is 1.6 degrees in the most certain fifth and
  6.9 degrees in the least certain one.
- `flow`: `model.video(frames)` gives the flow of a video pair by pair and reads and encodes each frame once:
  at 1080 x 1920 SEA-RAFT is 19 to 23 % faster, RAFT 13 to 14 % and GMFlow 9 %, for about 140 MiB, and MegaFlow 8 % for
  370 MB. MEMFOF also uses the frame before each pair there, as it was trained (10 % faster, 1954 instead of 1291 MiB):
  its mean error at the tracked points of DAVIS falls from 1.96 to 1.71 px, and from 6.90 to 3.38 px for every second
  frame.
- SeedVR2 restores videos: `model.video(frames)` runs windows of frames together, blends them and matches the colours
  to the input. 1280 x 720 output fits on 16 GB; use `tile=384` for 1920 x 1080.
- RIFE, EMA-VFI and GIMM-VFI: load option `flow_scale` (1.0, 0.5, 0.25) for 2K and 4K frames. GIMM-VFI is 4 to 11
  times as fast at 2560 x 1440 and can do 3840 x 2160 on 16 GB.
- SwinIR, Swin2SR, HAT and DRCT keep the attention masks of 4 input sizes, not 16.
- `multiview.mvs_views` chooses source views and depth ranges from a COLMAP model or our SfM result, so MVSAnywhere and
  PatchmatchNet run on your own photos; `fuse` turns the depth maps into a mesh.
- Depth Anything 3 with several views: `multiview.load("da3-base-multiview")` returns depth, confidence, intrinsics and
  poses of all views (small, base, large and giant).
- EdgeTAM tracks objects in videos (`video`, `iter_video`): 16 ms per frame on DAVIS at the J&F of SAM 2.1 tiny
  (35 ms).
- FlowSeek is as accurate in float16 as in float32 (flowseek-t on KITTI 2015: EPE 1.36 -> 1.26, Fl-all 4.4 -> 3.9 %).
- Optical flow at 1080 x 1920 on an RTX 5060 Ti: GMFlow (scale 1) 26 % faster, NeuFlow v2 21 % with a quarter less
  memory, FlowSeek 12 %, MegaFlow 6 %, FlowFormer 2 %.
- `fastforks.patch`:
  - Repeated input shapes run from a CUDA graph and with the kernels of `load` models: 1.8 to 7 times as fast for one
    224x224 image on an RTX 5060 Ti, with 30 to 112 MiB more memory (`release_graphs()` frees the graphs). Calls
    without a graph, such as the first ones of a shape, take 0.1 to 0.4 ms longer.
  - CoAtNet, MaxViT, DaViT, FocalNet, HGNet(V2), TinyViT, EfficientFormer(V2), SHViT and StarNet use the CUDA kernels.
  - float16 is compared with float32 on test images; a network that leaves the range of float16 runs in float32 with a
    warning instead of returning wrong numbers.
  - Patched models run inside `torch.autocast` and on a GPU that is not the current one, and can be copied with
    `copy.deepcopy`. Networks with their own class called `Block` are no longer taken for a ViT.
  - Networks of any other architecture (torchvision's ViT, Swin, ConvNeXt and DeepLabV3, Hugging Face's DINOv2 and CLIP,
    your own) use the CUDA kernels too, up to 2.3 times as fast as before. Their outputs are compared with float32 on
    test images first; a network that fails runs portable with a warning. Kernels have no backward: `mode="portable"`
    keeps gradients.
- Portable mode runs 1x1 convolutions with a ReLU as one operation: ResNet-50 4 to 6 % faster, RegNetY-16GF 6 %,
  ShuffleNet V2 15 %, SqueezeNet 13 %, with outputs as exact as before.
- Loading in portable mode needs about half the GPU memory for SAM ViT-B, SAM-HQ ViT-B and ViT-L, CLIP ViT-L, SigLIP 2
  so400m and PE-Core L (CLIP ViT-L 1197 -> 614 MB).
- `classification.load(name, weights=...)` takes fine-tuned weights with any number of classes (timm and torchvision
  families).
- `zero_shot` with more than 1024 labels encodes them once, not for every image.
- `export_onnx` and `export_tensorrt`: `batch=(1, 16)` exports a range of batch sizes (classification, features,
  detection). `export_tensorrt` warns when an engine's values differ from PyTorch's.
- `stereo`: option `max_disp` (up to 416 pixels) for Fast-FoundationStereo, C-FoundationStereo, MonSter, RT-MonSter++ and
  MoCha-Stereo, which are built for 192. It helps with close objects: Middlebury half size, bad-2 of
  `fast-foundationstereo` 4.8 -> 2.2 %, at 153 instead of 100 ms and twice the memory. The default stays.
- `stereo` on Linux, 994x1482, RTX 5060 Ti: `las2-h` 40 -> 34 ms and 826 -> 582 MB, `c-foundationstereo-s` 1085 -> 930 ms,
  `gwcnet-gc-sceneflow` 99 -> 83 ms and 1549 -> 1235 MB, `cfnet-sceneflow` 107 -> 92 ms and 959 -> 805 MB, Fast-ACVNet+ 23 ->
  20 ms; 1 to 6 % faster: the IGEV, MoCha, MonSter and GREAT networks, DLNR, PSMNet and Fast-FoundationStereo.
- `matching` on Linux: DeDoDe v2 is 13 to 17 % faster, LoMa and RoMa v1 and v2 4 %, XFeat 6 % with a fifth less memory.
  `match_pairs` with LoFTR and RoMa v1 keeps the features of each image: 18 to 36 % less time per pair, the same results
  as single calls.
- SegNeXt is 6 to 13 % faster, the DINOv2 linear heads 3 to 7 % on wide images, GeoCalib 3 % (portable 6 %).
- CLIP, SigLIP 2, BioCLIP, PE-Core, DINOv3, INSID3, SAM 3 and PointDiT use our attention and LayerNorm kernels on Windows
  and Jetson too, LoMa and `dedode-v2-g` the fused DINOv2 blocks on every supported GPU.
- `ocr.scan`, `ocr.extract_tables` and the ComfyUI OCR nodes use PP-OCRv6 small by default: about a quarter of the wrong characters of PP-OCRv5 mobile on our 255 test pages. Pass `ocr="ppocrv5-mobile"` (`reader=` for tables) for the old reader.
- PP-OCR: pages with many short lines (tables, receipts) are read 1.3x to 2x faster. PARSeq reads a list of word crops in batches: up to 4x faster.
- RTMW-l / RTMW-x 384: keypoint scores are now on the scale of the other pose models (divided by 10), so the usual threshold of 0.3 works.
- SAM 3D Body: groups of people run up to 1.4x faster and a single distant person 2x: the hand network skips hands that are too small to be used. GEM-X: 15 % faster with less memory (an own kernel fits the body rotations).
- The portable 3D body models (GEM-X, NLF, SAM 3D Body) run in float16 by default on NVIDIA GPUs: 1.2x to 3.6x faster with about half the memory. `dtype="float32"` gives the old behaviour. NLF takes `intrinsics=`.
- `sam-3d-body-dinov3-h`, `gem-x-body` and `nlf-l` run the people of several images or video frames in one network call. 8 images with one person each on an RTX 5060 Ti: 822 -> 660 ms (0.4 GB more memory), 162 -> 65 ms and 48 -> 24 ms.
- MediaPipe face and hand landmarks: 3x faster on pictures with six or more faces, a little faster otherwise.
- MediaPipe face landmarks come with their depth (`keypoint_depths`), and `load("mediapipe-face-landmarker", blendshapes=True)` adds 52 expression scores per face (`result.blendshapes`, names in `result.blendshape_names`) for 1 ms more. Both equal MediaPipe's own.
- New: `iter_video` and `iter_concept_video` give the masks of a video frame by frame. `iter_video` also takes a camera or any iterator of images, and its memory does not grow with the length.
- Promptable segmentation: 200 boxes on one image need 1.0 to 1.7 GB instead of 3.7 to 6.9 GB, and SAM-HQ no longer runs out of 16 GB. SAM, SAM 2.1 and EfficientViT-SAM XL decode them 1.5 to 3 times as fast in kernels mode; masks can differ slightly from the previous version.
- One image: EdgeTAM 7.1 -> 3.5 ms (it reserves 60 MB more), EfficientViT-SAM L1 7.0 -> 3.3 ms, Grounding DINO 8 % faster with less memory.
- SAM 2.1 video (tiny): 12 % faster with one object and 21 % with eight, with 13 and 28 % less GPU memory. `segment_instances` reads every frame once and takes 25 % less time.
- The point trackers shrink large frames one by one: 24 frames of 2160 x 3840 need 0.4 to 0.8 GB instead of 3.1 GB. Video Depth Anything with NumPy results and the ComfyUI nodes no longer keep all results on the GPU.
- Frames of 2160 x 3840 no longer run out of memory in `memfof-kitti` / `memfof-sintel` (18.8 s and 6.6 GB on an RTX 5060 Ti) and portable NeuFlow v2 (0.64 s, 4.8 GB): the matrices that do not fit are computed in parts.
- New: Marigold normals v1-1 (`marigold-normals-v1-1`), the authors' newer weights with the DDIM schedule. Mean angle on NYUv2 16.4 instead of 18.5 degrees, on iBims-1 16.8 instead of 17.2, at one step. `marigold-normals-lcm` stays.
- Faster depth and normals at 994x1482 in `kernels` mode: PointDiT B 18.5 -> 15.2 ms and L 54.1 -> 46.1 ms, Prompt Depth Anything S 10.0 -> 8.8 ms and 291 -> 197 MB, StableNormal 117.5 -> 109.3 ms (portable 291 -> 274 ms, both with 41 MB more), MoGe-3 138.3 -> 130.8 ms, UniK3D 61.4 -> 58.6 ms. At 2160x3840: Prompt Depth Anything S 9.5 -> 7.6 ms, Depth Anything 3 mono 14.8 -> 12.9 ms.
- Marigold, Lotus and StableNormal no longer download a text encoder: 1.36 GB less for Marigold, 0.68 GB less for Lotus and StableNormal. A weights folder of your own that holds a text encoder still runs it.
- Florence-2: prompts of similar length share one decoder graph. Changing between tasks takes 174 instead of 401 ms per image; without a graph beam search is 1 to 3 % faster.
- SeedVR2 3B in `kernels` mode: 512x512 images 1351 -> 941 ms and 2.9 -> 1.9 GB, 480x848 images 2175 -> 1512 ms and 4.0 -> 2.5 GB: the VAE runs in float16 as 2-D convolutions. A server with changing input sizes no longer keeps memory for every size it has seen.
- Tests: `tools/mode_parity_device.py --images` compares kernels and portable float16 with float32 on 32 to 128 real inputs and says whether a model is proved worse or proved not worse.
- Tests: the GPU goldens bound every stored output; a new fast test checks the goldens themselves.
- nnU-Net and TotalSegmentator need up to 45 % less GPU memory on large CTs and run up to 15 % faster, because the network's features are summed over the windows instead of one score per class; your own nnU-Net folders with several folds now also handle whole-body CTs on 16 GB. nnInteractive sessions can start from an existing mask: `session(volume, mask=...)`.
- Cellpose-SAM returns `label_map`, one `[H, W]` int32 map; `masks` is built from it on first use. An image with 1500 cells needs 1.5 GB instead of 7 GB, and 3000x4000 images with thousands of cells fit into 16 GB.
- Cellpose-SAM in `kernels` mode checks the flows with a kernel: finding the masks of an image with 2000 cells takes 94 instead of 484 ms, the whole 2048x2048 image 1.3 instead of 1.7 s. The masks are the same.
- Cellpose-SAM's flow check follows upstream v4.3: cells that touch another cell are no longer dropped by mistake.
- RF-DETR Seg computes and resizes only the masks it returns: 4K photos with a dozen objects take 32-45 % less time.
- RF-DETR, LW-DETR, D-FINE and RT-DETR run fewer GPU launches per image; 4K photos stay uint8 until the resize (rf-detr-n 248 -> 153 MB).
- Faster and Mask R-CNN pool all pyramid levels in one launch: 12-13 % faster and 60 MB less.
- Detectors with a fixed input size run a list of images of any sizes, and the tiles of `detect_tiled`, several per network call.
- `detect_tiled` uses tiles of the network's input size with 20 % overlap and counts objects on tile borders once: AP on 4K mosaics dfine-n 27.7 -> 38.8, yolox-s 25.4 -> 38.7, but AP of small objects falls for 3 of 4 models (faster-rcnn 27.1 -> 19.9; `tile_size=400` brings the old tiles back). DeepForest keeps its settings.
- Grounding DINO accepts any number of class names: long lists run as several captions.
- YOLOX, RTMDet and R-CNN no longer import torchvision on CUDA: the first call of a new process is about a second faster.
- TripoSR decodes its 256^3 density grid 17 % faster on GeForce cards (a call 78 -> 74 ms on an RTX 5060 Ti) at the same distance from the float32 mesh.
- LoopMap and Pi3X have a `kernels` mode: 2.1 and 2.4 times as fast as `portable` at 8 views of 512x640, with 26 and 36 % less memory; it is the default on CUDA cards with the kernels.
- HITNet in `kernels` mode runs small image pairs in batches: 8 pairs of 256x320 take a third less time.
- SwinIR, HAT, DRCT and Swin2SR in `kernels` mode no longer keep the weights of each block's first MLP layer twice (12 MB less for `swinir-l-x4-real`).
- Docs: how well the twelve multi-view models that estimate cameras do so, on the nine Mip-NeRF 360 scenes with 8 and 24 photos (`tools/eval_cameras.py`).
- Faster in `kernels` mode, most of it at 8 views of 512x640: DepthSplat 58 -> 39 ms, MVSplat 73 -> 55 ms, ReSplat small
  216 -> 184 ms and base 849 -> 716 ms, each with 6 to 14 % less memory; the depths of DepthSplat and MVSplat are closer to the float32 network.
- RealPLKSR is 20 % faster in `kernels` mode, HITNet and RIFE 7 % (RIFE with 50 MB less at 1080p), BiRefNet 4 %, BEN2, Grounding
  DINO and CREStereo 2 to 3 %, InSPyReNet and WAFT 2 %.
- Docs: accuracy of the face, hand and foot points of DWPose and RTMW on COCO-WholeBody; what fewer `iters` cost MonSter, MonSter++ and DEFOM-Stereo.
- Fixed: cameras and other inputs given as an expanded CPU tensor (`K.expand(8, 3, 3)`) raised a RuntimeError on CUDA.
- LoopMap in `kernels` mode samples its global attention in scenes of more than about 80 views, as its authors' newer
  code does: 185 views of 336x512 with four passes take 26 instead of 78 s on an RTX 5060 Ti, with equally accurate poses.
- RF-DETR (detection, segmentation, keypoints) no longer needs transformers or torchvision, and loads in 0.3 to 0.6 s
  instead of 2.5 s. `portable` mode is 11 to 15 % faster on the GPU with 4 to 15 % less memory, and
  `torch.compile(fullgraph=True)` works on its `module()`. The outputs are unchanged.
- Faster in `kernels` mode: CLIP B/32 (13 %), Mask2Former and OneFormer (5 to 6 %), Grounding DINO (2 to 6 %, with 47 to
  94 MB less memory), DINOv2, SigLIP 2 and TIPSv2 (3 to 9 % at small sizes), RT-DETR (2 to 3 %).
- RTMO is 14 to 29 % faster in `kernels` mode (rtmo-t 1.85 -> 1.31 ms, rtmo-l 4.26 -> 3.67 ms). RTMDet and YOLOX take 5
  to 17 % less time on images whose size changes with every call. FILM at 1080p is 4 % faster with 7 % less memory.
- TAPNext and TAPNext++ are 6 % faster in `kernels` mode with the same outputs (24 frames, 256 queries: 257 -> 241 ms).
  MatAnyone is 9 % faster on a 1088 x 1920 image (274 -> 250 ms) and 3 % on video.
- MatAnyone in `kernels` mode takes 27 to 39 % less time on videos (20 frames of 1088 x 1920: 1444 -> 877 ms). Videos
  between 512 x 768 and 544 x 960 now use CUDA graphs and reserve more memory for it (604 -> 1024 MB).
- Florence-2 in `kernels` mode writes texts and finds objects 1.6 to 3.1 times as fast with up to 30 % less memory (a
  caption by `florence-2-large` 107 -> 38 ms): the whole beam search runs on the GPU. Rounding differs, so some texts and
  boxes change slightly; they are as close to float32 as before.
- Track-On2 is 15 % faster in `kernels` mode with 20 % less memory (24 frames of 480 x 854: 236 -> 200 ms), Grounding DINO
  3 to 5 %, Cellpose-SAM 3 to 5 % with the same masks, LoFTR 3 %.
- PatchmatchNet is 19 to 22 % faster in `kernels` mode, with 13 % less memory at 2 views.
- HITNet is 6 % faster in `kernels` mode at 994 x 1482 (40.3 -> 37.9 ms) and 3 % at 480 x 640, with the same output;
  LiteAnyStereo V2 is 2 to 3 % faster with 3 to 13 MB less memory.
- Multi-view models keep 8-bit photos as uint8 on the GPU: about 100 MB less per 12-megapixel photo.
- Classifiers and image encoders in `kernels` mode resize 8-bit photos without a float copy. A 12-megapixel photo on an RTX 5060 Ti: `resnet18` 0.97 -> 0.49 ms and 372 -> 235 MB, `clip-b16-openai` 7.4 -> 1.75 ms and 482 -> 353 MB; same results.
- `multiview.video_scene` gives LingBot-Map the whole video in one call instead of windows of 24 keyframes: the camera error is 1.4 to 5 times lower on 13 of 17 test pieces, equal on 2 and higher on 2 (views of a single object: 6.2 -> 36.6 cm at worst), for up to twice the GPU memory (6.3 -> 12.3 GB). `window=24` brings the windows back.
- Fused convolutions in `kernels` mode no longer turn NaN into 0 in their ReLU or ReLU6: an overflow or a NaN input now shows in the output instead of giving a clean-looking wrong result. Same speed.
- `tracking.load("alltracker", height=768, width=1024)`: the network's frame size is a load option; the card promised it, but `load` refused it (AJ 67.4 -> 72.1 on 10 DAVIS videos, 15 -> 70 ms per frame).
- The published accuracy of HRNet in float16 was up to 1 AP too high (rows from before the port was finished). Measured again, it equals the original's within 0.1.
- `volume.read_dicom` also notices a missing slice in a series of only three or four slices.
- `Instances.cpu()` works on a result with NumPy outputs (it raised an `AttributeError`).
- DAT is 6 to 12 % faster and DAT x4 reserves 13 to 31 % less memory. Swin2SR x4 is 14 to 16 % faster up to 512x512 and 2 to 6 % above, SwinIR 3 to 10 % from 512x512 on (42 % less memory at 512x512), HAT 4 % on large images with 10 % less memory, Restormer 4 to 9 % with up to 15 % less memory, NAFNet 3 to 6 % from 512x512 on, BEN2 3 %.
- New models: `realesr-animevideov3` for anime video and `realesr-general-wdn-x4v3`. `load("realesr-general-x4v3", denoise=0.5)` keeps more of the image's noise and texture, as the original's `-dn` (default 1, as before).
- MoGe, Depth Anything V2, Depth Pro, UniK3D, LingBot-Depth, DINOv3, SAM and ViTMatte sum their patch embedding in float32 on GeForce cards: MoGe ViT-L's encoder has 22 to 42 % less rounding error.
- `del model` frees the GPU memory at once. About a quarter of the families (mostly CNNs, also Cellpose-SAM) kept their weights there until Python's garbage collector happened to run. So did the first model of a process if its load was the first to import torchvision (ResNet).
- `dinov2-s-linear-ade20k` is 28 % faster at 512 x 512 (3.65 -> 2.63 ms, RTX 5060 Ti, 42 MB more memory): its ViT now replays from a CUDA graph where that is faster (`cuda_graphs`, on by default as elsewhere).
- GIMM-VFI and EMA-VFI no longer keep a grid in GPU memory for every frame size they have seen.
- `compile()` of PARSeq compiles its network. Before, calls ran the eager code. On CUDA the default (a CUDA graph) stays faster.
- RF-DETR (boxes, masks, joints) and LW-DETR decode positions in float32. In float16 they moved in steps of 0.94 px at 1080p and 1.9 px at 4K, visible as jitter in video.
- DepthSplat, MVSplat and ReSplat: float64 `cam_to_world` far from the origin (UTM coordinates) keeps its precision, and on Apple GPUs the Gaussians are no longer shifted.
- FlowFormer runs images larger than its training size in overlapping tiles, as its authors evaluate it. On 200 KITTI pairs resized to 1080p the error falls from 20.6 to 3.9 px (Things) and from 4.1 to 2.5 px (Sintel), and a pair takes 604 instead of 710 ms.
- LoopMap raised `ValueError: expected finite poses` when an attention score overflowed float16 in kernels mode. It now runs again in float32, like the other models.
- Results of a text prompt (`CLIPSeg`, SAM 3) have `pred_masks`, the mask logits before the threshold: their sigmoid is CLIPSeg's heat map.
- VGGT pads portrait photos to a square, as its authors' loader can: on five DTU scans the depth error falls by a third at 3:4 and by half at 9:16, and a call takes as long as for square photos (8 views at 3:4: 590 instead of 414 ms).
- RF-DETR and LW-DETR decode boxes and joints in float32: they no longer snap to steps of a pixel in large images, and their mean error against the float32 network falls by about a third (rf-detr-n 0.076 -> 0.041 px, lw-detr-medium 0.117 -> 0.087 px in kernels mode).
- SigLIP 2 text models keep their table of 256 000 words in host memory: encoding images takes 413 instead of 789 MB (b16) and 1260 instead of 1760 MB (l16); one new text takes 0.15 ms longer.
- Grounding DINO, MM-Grounding-DINO and LLMDet run their text encoder in float16 and hold one copy of the Swin attention weights: in kernels mode the peak falls from 829 to 615 MB (Grounding DINO tiny), 1083 to 833 MB (base) and 1740 to 1434 MB (LLMDet large) at the same speed.
- CoTracker3 offline decides visibility as its authors' evaluation does (visibility x confidence > 0.6) and no longer hides many visible points: AJ 65.1 -> 67.9 and occlusion accuracy 88.3 -> 93.5 on ten DAVIS clips. The tracks are unchanged.
- Live point tracking: `iter_video` of TAPNext and Track-On takes a camera or any iterator of images and returns the points of each frame as soon as it is there.
- CoTracker3 in portable mode frees its GPU memory when the model is deleted, not at the next garbage collection.
- `mediapipe-hand-landmarker` also returns each hand's 3D keypoints in metres (`keypoints_3d`) and the probability
  that it is a right hand (`right_hand`), in a `HandPoseResult`.
- `result.gaussians.render(...)` draws the Gaussians of a scene from any camera (RTX 5060 Ti: 1 to 2 ms per view
  for 0.1 to 0.5 million Gaussians, 23 ms for 2.8 million; plain PyTorch, much slower, without kernels). It uses the blur each model was trained with, which matters: held-out views
  of RealEstate10K lose 2 to 6 dB with the other one.
- `interpolation`: `model.video(frames, timesteps=(0.5,))` makes the new frames of a whole video, one at a time. It reads
  and prepares each frame once: RIFE on 1080p PNG frames 53 -> 11.5 ms per pair.
- DepthSplat: the nearest depth is the authors' 0.5 instead of 1, so scenes have the scale it was trained at. Depth error on
  five DTU scans 0.098 -> 0.029, held-out views of RealEstate10K 17.0 -> 19.3 dB. New: `depthsplat-small-dl3dv`,
  trained on general scenes at 448 x 768.
- ReSplat scales each scene to the camera distances it was trained at, whatever its unit: depth error on five DTU scans
  (in millimetres) 0.423 -> 0.030 for `resplat-small-dl3dv`, 0.140 -> 0.025 for `resplat-base-re10k`.
- New models: `florence-2-large`, `florence-2-base-ft` and `florence-2-large-ft`; `eva02_base_patch14_448` (89.0 %
  ImageNet top-1); `freepik-nsfw-eva02-base`, which finds 75 % of the explicit images of UnsafeBench where
  `falconsai-nsfw-vit` finds 41 %, at the same precision.
- Pi3 returns `intrinsics`: the focal lengths fitted to its points, as Pi3X does, so that `save_scene` works for it.
- `depth`: `da3-small` and `da3-base`, the two smaller Depth Anything 3 models for any view (Apache-2.0).
- `matting`: `birefnet-matting`, `birefnet-hr-matting` (2048 x 2048) and `birefnet-portrait`, BiRefNet trained for soft
  edges (MIT). `fastforks.compat.rembg` accepts the three names.
- VGGT, VGGT-Omega, Pi3, Pi3X, LoopMap and MapAnything take photos of different sizes in one scene, e.g. some of them
  upright: the maps and `intrinsics` are in the pixels of each photo. On five DTU scans the depth error is 4 to 45 %
  lower than after cutting all photos to one size.
- Pi3X in kernels mode kept 580 MB of its weights in GPU memory after `del model`, for every load. Fixed, also for the
  small tensors LineArt and LaMa kept. SAM 3D Body frees its 2 GB at once instead of at the next garbage collection.
- New: `generate_masks(image)` finds the objects of an image without a prompt, for SAM, SAM-HQ, MobileSAM, EfficientViT-SAM, SAM 2.1, EdgeTAM and SAM 3 (the original's automatic mask generator with its defaults, without crops).
- Convolutional models run faster on x86 CPUs, about 15 % for the median of 20 (Ryzen 5800X, 4 threads): PiDiNet 1.47 -> 0.84 s, Real-ESRGAN anime 2.8 -> 1.75 s, DETR 1.5 -> 1.2 s. YOLOX does not gain.
- Pose models export at their own input size by default (`export_onnx`, `export_tensorrt`): RTMPose, RTMW, DWPose and HRNet at 384 x 288 and the face and hand models at 256 x 256 instead of 256 x 192.
- SAM 3 and CLIPSeg take several texts at once, `text=["car", "person"]`: one result with `labels` and `class_names`, and the image is encoded once.
- SAM 3 and SAM 3.1 take clicks (`input_points`, `input_labels`) and `input_masks` on images and return the clicked object as SAM 2 does. `input_boxes` still finds every object like the one in the box. An embedded image takes 11 MB more memory.
- SAM 3 with `stream=True` also keeps its text layers in host memory: one image needs 630 instead of 1155 MB. Without
  it, a known text on an image embedding takes 13.4 instead of 15.4 ms, and a new text 21.5 instead of 15.3 ms.
- Jetson and other Arm Linux machines: `pip install fastforks` stays on 0.5.0, whose kernels are built for them. 0.5.1 has
  none; installed from source it runs in `portable` there.
- Removed the 0.1.1 names that warned until 2026-12-15:
  - `load(model, options={...})`: pass options as keywords, `load(model, iters=16)`; `load(..., labels=)` is
    `class_names=`.
  - `model.export_size()` is `model.size_range().export_size`.
  - `stereo.PairResult`, `stereo.StereoPairResult` and the constructor `StereoResult(disparity, ...)`: use the
    `StereoResult` a call returns. `stereo.write_disparity(path, d)` is `result.save(path)`,
    `stereo.pipeline.PairViews` is `stereo.calibrated.PairViews`.
  - `threshold=` of SAM 3 is `score_threshold=`, `zyx=` of `VolumeSession.add_point` is `point=`, the ReSplat
    option `refine` is `iters`.
  - `ModelCard`, `Backend`, `ImageLike`, `SizeRange` and `TensorRTEngine` are only in `fastforks`, not in the task
    packages. `ModelCard.option_renamed` is gone.
- Faster CUDA `kernels` mode (float16, RTX 5060 Ti). Convolutions, linear layers, attention and layer norms of all
  models now run on a few kernels of our own instead of cuDNN, cuBLAS and CUTLASS. 244 models, at least one per
  architecture, at 480x640: time -18 %, peak memory -7 % (geometric means). 197 of them are more than 5 % faster, four are
  2 % slower (Depth Pro, Depth Anything V2 S and L, Real-ESRGAN general x4).
  - Stereo: PSMNet, GwcNet and Cascade GwcNet -34 to -39 %, SEA-RAFT -27 to -32 %, CREStereo -30 %.
  - GeoCalib -58 %, AnyCalib -48 %, NAFNet (GoPro) -42 %, MobileSAM -40 %, DAT -33 %, EfficientViT-SAM -32 %, DRCT -22 %.
  - RoMa v1 198 -> 120 ms and v2 327 -> 176 ms, LoMa 84 -> 51 ms, DeDoDe v2 143 -> 96 ms.
  - MemFlow 96 -> 31 ms, TAPIR 86 -> 50 ms, Track-On 376 -> 236 ms, TAPNext 314 -> 258 ms.
  - TotalSegmentator v3 small 3 mm 749 -> 299 ms, total 3 mm 909 -> 614 ms.
  - FlowFormer 78 -> 61 ms, GMFlow with refinement 60 -> 49 ms.
  - RIFE 4.26 at 1080p 16.0 -> 6.8 ms, peak memory 582 -> 447 MB.
  - MiDaS BEiT-L at 994x1482 50 -> 27 ms. ZoeDepth 34 -> 28 ms. OMNI-DC 72 -> 53 ms.
  - Segmentation label maps only compare the classes that can win at a place: SegFormer-B0 2.1 -> 1.2 ms, HRNet-W48 FCN
    9.8 -> 6.3 ms, SegNeXt-B 8.6 -> 5.4 ms and 203 -> 145 MB. The labels are the same as before.
  - OneFormer at 1024x2048 70 -> 57 ms, 1681 -> 844 MB. VGGT and AnySplat use 400 MB less.
  - MatAnyone 74 -> 47 ms, Florence-2 57 -> 38 ms, PARSeq -35 %, ViTMatte -27 %, EdgeTAM -22 %, RF-DETR -20 %.
  - New CUDA graphs: AnySplat, MVSplat and ReSplat now take half the time, Mask2Former -34 %, NLF -12 %. GREAT-IGEV and
    FlexGlue use theirs by default.
- The same change on datacentre cards, time against the former kernels: A100 -13 % (87 models), H100 -23 % (72), B200
  -37 % (21). On H100 and B200 large products and convolutions stay with cuBLAS and cuDNN, which have faster
  instructions there.
- CUDA kernels for Turing cards (RTX 20 series, T4): on a T4 1.5x as fast as `portable` in the median of 34 models. RTX 20
  itself is not tested. GTX 16 cards have no tensor cores and stay on `portable`.
- Sums in these kernels are now close to float32 accuracy at the same speed, so the option `fp32_accumulate` is gone. It
  still works with a warning until 2027-01-20.
- Faster attention kernels: C-RADIO, RF-DETR, OWLv2 and TinyViT, on L4 and A100 up to 37 % per attention call.
  LingBot-Depth 199 -> 159 ms. XFeat 6.6 -> 4.7 ms and with LighterGlue 15.2 -> 13.3 ms (float16 extractor, as many
  matches). NMRF -20 %, AllTracker-tiny -28 %, BootsTAPIR -12 %, ReSplat small -20 % and base -15 %, MemFlow at 1080p
  -11 %, DeDoDe v2 G -7 %. D-FINE and DEIM resize uint8 images in one step.
- `mode="auto"` picks the kernels for 11 more models on Linux; it still used old timings for them.
- Models that need no cuDNN convolution load without starting cuDNN.
- Fixed with PyTorch 2.16 (what pip installs since 2026-12-17): checkpoints saved before PyTorch 1.6 did not load
  (`WeightsError`), among them U²-Net, RetinaFace, GFPGAN, VGG and AANet.
- Kernels run on Linux with glibc 2.28 or newer (RHEL 8, Ubuntu 20.04, Debian 11; it was 2.34), and with NVIDIA's CUDA
  compatibility package (new CUDA on clusters with an older driver).
- A warning says so if the machine has an NVIDIA GPU that the installed PyTorch cannot use, e.g. after
  `pip install torch` on Windows. Until now the models just ran slowly on the CPU.
- Less time around the network: OpenCV frames (`frame[..., ::-1]`) reach the GPU 7 ms sooner at 1080p, a 1080p PNG is
  written in 190 instead of 450 ms (16-bit: 120 instead of 810 ms), and models that need torchvision load 0.7 s faster.
  `track_objects` and the other trackers read the next frames while the GPU works.
- A batch that does not fit the GPU is split and runs in parts. Until now it ended with an out-of-memory error.
- Downloads continue where they stopped and try again after a network error or a busy server. Several processes that
  need the same file download it once. `HF_ENDPOINT` (an `https://` mirror) works for all Hugging Face files.
- On Linux, weights that are not in the file cache are read with several requests at a time (4 times as fast on our SSD).
- Containers with the weights in the image or on a volume no longer hash them again in every new process (about 1 s per
  GB), if only root or the container's user can write to the cache.
- `model.warmup(sizes)` calls the model until its CUDA graph is captured and timed, not only once.
- Every function that takes a video also takes a folder of images. `result.save("x.json")` of detections and instances
  contains the masks as COCO run lengths.
- `fastforks doctor MODEL` runs a model once and says what is wrong or slow on this machine. `fastforks env` lists every
  `FASTFORKS_*` variable that is set. `fastforks bench` uses the allocator setting of the published numbers.
- New warnings, once per process: the model returned NaN, a PIL image has a rotation that is not applied, a uint16 image
  holds only 10 or 12 bits, and on Windows the GPU memory is full (the driver then uses the slow system RAM without an
  error).
- `restoration.load(path)` and the ComfyUI Upscale node read more ESRGAN files: BSRGAN and RealSR, and 1x, 2x and 8x
  files in the oldest layout (most community upscalers).
- nnU-Net models trained on fold `all` and SPAN upscalers without `norm` (the default of neosr) load. LaMa takes bool
  masks. The ComfyUI edges node has the resolution and the M-LSD thresholds.
- New: `restoration.restore_faces(photo)` restores every face of a photo with GFPGAN or CodeFormer. `pose.align_faces`
  cuts out the aligned faces that LVFace needs. Both were only in the ComfyUI pack.
- D-FINE trained on Objects365 first: `dfine-s-obj2coco`, `-m-`, `-l-` and `-x-`; more accurate on COCO at the same speed
  (published AP of L: 57.3 instead of 54.0).
- `gravity` of calibration results was documented as pointing down; it points up, `(0, -1, 0)` for a level camera. The
  values are unchanged.
- Cut-outs have no rim of the old background any more: `result.save("cutout.png", image="photo.jpg")` and
  `result.foreground(image)` of matting results, `decontaminate=True` of the rembg drop-in, and the ComfyUI nodes Remove
  background and Video matte.
- New models: Google GNM. `gnm-landmarks-s` and `gnm-landmarks-l` find 729 face points with an uncertainty per point,
  `gnm-head` gives a 3D head mesh with identity, expression, pose and position in metres. The landmark models find one
  face without a box. In 16 bit the points move by 0.07 to 0.18 pixels of the 448-pixel face crop (median of 300 faces).
- Kernels with window attention are 3 to 8 % faster (Swin-B 1.68 instead of 1.81 ms, TinyViT, CoAtNet): the constant position
  bias is no longer copied at each call.
- Video tracking with SAM 2, SAM 3 and EdgeTAM in kernels mode is faster: sam2.1-hiera-tiny 16.0 instead of 21.1 ms a frame (8 objects
  69 instead of 114), EdgeTAM 8.9 instead of 13.9 (reserves 80 to 160 MB more), SAM 3 with 4 objects 125 instead of 151.
- AllTracker (5 to 7 %), CoTracker3 (8 to 9 %) and GeoCalib (9 %) are faster in kernels mode; AllTracker needs 48 MB less.
- Marigold V2 in kernels mode computes its products in float16 instead of bfloat16: 2.68 instead of 3.70 s for a 994x1482 image at the
  same memory, and nearer to float32.
- `result.render(image)` draws the meshes of GNM Head, SAM 3D Body and GEM-X over the photo.
- ComfyUI: the new node Head / body mesh draws these meshes over the image and writes them as `.glb`, `.ply`, `.obj` or
  `.stl`. Pose has a style `overlay` that draws the skeleton over the image.
- On a Mac without the `mlx` package, one warning gives the pip command; most models are faster through MLX.
- ComfyUI: the depth nodes (Depth, Video depth, Stereo, Depth completion, Multiview, Two-photo depth) have an output `raw`
  with the model's own values as 32-bit floats (metres for metric models, pixels for disparity), to save as EXR.
- ComfyUI: Interpolate repeats the last frame at a scene cut instead of mixing the two scenes.
- ComfyUI: a node asks for as much memory as its model needs. For large models it was up to 11 GB too much, which threw
  the loaded diffusion model out, and a cached model asked for nothing. Video depth takes clips three times as long.
- Results that change, because they were wrong:
  - MVSplat: `depth` is now the depth along the optical axis. It was the distance to the camera.
  - UniDepth V2 and UniK3D: `confidence` is higher where the depth is better. It was the predicted error.
  - BiRefNet: the mask is resized back with antialiasing, as in the authors' code.
  - MVSAnywhere: a view from the same place as the reference no longer spoils the depth range.
  - A `.png` of a relative depth map uses the full 16-bit range. It was nearly black or clipped. Metric depth keeps
    value x 256. Pixels outside `mask` are 0.
- Fixed: a hang after an error inside a model with streamed weights. PyTorch defaults that the calling program changed
  (default dtype or device, `cudnn.benchmark`) no longer change results or break a load.
- Fixed: `run_many` with a generator that reuses one array paired the wrong images. SAM 2 and EdgeTAM used memory on the
  first GPU also when loaded elsewhere. `result.save` creates a missing folder.
- Fixed: an image in page-locked memory that is overwritten right after the call (a camera's ring buffer) could give the
  model the next frame. RANSAC stayed on the slow path for good after one failed download of its kernels. On Windows, a
  cache made in an elevated prompt could not be read by a normal one. `retrieval.pairs` works with fewer than 21 images.
- Fixed: a DICOM series with a missing slice, an unreadable file or a localizer among the slices raises `InputError`
  instead of returning a wrong volume. A tilted gantry gives right coordinates (they were up to centimetres off).
- `volume.statistics` marks labels that the scan cuts off (`cut`): their volume is only the visible part.
- `volume.clean` handles all labels in one pass instead of one after the other.
- Errors instead of useless results: NaN voxels in nnInteractive and nnFoundation, nnInteractive boxes through several
  slices (the model only knows boxes in one slice), an empty depth prompt for OMNI-DC and Any2Full.
- Anomaly detection: `fit(images, coreset=...)` selects patches at most 6 times instead of once per image (200 images:
  minutes instead of about 20).
- MatAnyone no longer locks 15 GB of memory for a minute of 1080p video. `retrieval.curate` uses each model's own input
  size and decodes photos on all cores. The rembg drop-in keeps ViTMatte loaded between images.
- Embeddings kept from `pooler_output` no longer keep all image tokens in GPU memory (up to 250 times as much). ViTMatte
  keeps its tables for the last 8 image sizes, not for all.
- `.glb` meshes have the right colours in viewers. They were too pale and looked like metal.
- Fixed: `result.matches()`, `result.verify()` and `zero_shot` with NumPy outputs, `verify` with negative match scores,
  ReSplat on invalid points, S2M2 at some resolutions, and odometry, stitching, mosaics, change detection, volume
  statistics and board calibration on Apple MPS (float64 does not exist there).
- Fixed: when the GPU memory was nearly full, a model gave up on its CUDA graph for good. It now tries again later.
- Fixed in `portable` mode: ViTMatte on images at most 224 px high and wider than that.
- Fixed in `kernels` mode: MonSter++ (mean error 0.13 -> 0.003 px against float32), overflow of large sums, DISK on
  images without features, LoFTR on pairs without matches, empty inputs, and FoundationStereo keeping 49 MB after the
  model was deleted.
- All 225 model families with CUDA kernels run on NVIDIA drivers from 525 on (CUDA 12.x; it was 95). Driver 580 or newer
  loads slightly faster builds of some kernels. Not yet tested on drivers older than a build's toolkit. A library the
  driver rejects raises `KernelUnavailableError` when it loads, so `auto` still falls back to portable.
- Docs: the [overview](docs/overview.md) and the model pages start with the models that are the most accurate at their
  speed, commercially usable ones first, and say which model is made for which job. The tables show accuracy for all
  tasks that have it, and the examples use better models. The training data of WAFT-Stereo, FoundationStereo and
  BridgeDepth (rvc) is now listed.
- ComfyUI pack:
  - It installs `fastforks-core` with the libraries it needs instead of `fastforks`, so no CPU `onnxruntime` any more. That
    package can replace the `onnxruntime-gpu` of other node packs; see [how to repair it](docs/comfyui.md#install).
  - It no longer upgrades transformers. The models that need version 5.19 or newer (RF-DETR, Grounding DINO, OWLv2,
    LW-DETR, CLIPSeg, EoMT, Mask2Former, OneFormer, SegFormer, Florence-2, text queries) say so in the node, with the pip
    command.
  - Detect objects, Track objects and Track and segment objects start with `dfine-l-coco`, which needs no transformers.
    Saved workflows keep their model. To find objects by any text, pick Grounding DINO or OWLv2.
  - Pose and Track poses draw the OpenPose picture that pose ControlNets need. The new input `style` switches back to
    `skeleton`, the drawing of earlier versions.
- 0.4.1 showed `moge-2-vits-normal`, `moge-2-vitb-normal`, `moge-2-vitl-normal` and `moge-3-vitl` without the
  non-commercial label. Their weights are CC-BY-NC-SA-4.0; the label is there since 0.5.0.
- `fastforks doctor` lists the models that run on portable because their kernels cannot load on this machine, with the
  reason and the fix.
- `ocr.scan_codes` and the ComfyUI node Scan codes need tapirscan 2.0.1, which reads more small, blurred and light-on-dark
  codes. Its group `all` now has 40 formats: write `extended` for the old 18. `common1D` is
  `["retail", "Code128", "Code39", "ITF"]` and the effort `very-high` is `high`; choose again in saved workflows.

## 0.5.0 (2026-12-21)

- Added 13 model variants. See the [usage guide](docs/usage.md) for examples and installation options.
  - SAM 3.1 uses Meta’s gated checkpoint for image segmentation and forward video tracking from the first frame.
    Video tracking requires PyTorch. Interactive video edits and backward propagation are unavailable.
  - Pi3X accepts RGB views and optional camera or depth priors. LoopMap requires the non-commercial package
    and approved access to Meta’s weights.
  - Table Transformer detects tables and recognizes their structure. `fastforks.ocr.extract_tables` combines
    the two stages with OCR. DeepForest detects tree crowns or birds in aerial images.
  - BioCLIP and BioCLIP 2 include both image and text encoders for retrieval and zero-shot classification.
  - Florence-2 Base supports captioning, OCR, grounding and region prompts. Reuse `model.encode_image(image)`
    across prompts to avoid running the vision encoder again.
- CUDA float16 downloads can use smaller pinned checkpoints for 155 more variants. A local full-precision
  checkpoint still works. This changes download size and first load, not the requested inference precision.
- On Linux, `model.tune_cuda_graphs_for(image, **kwargs)` tests repeated calls with changing inputs before
  enabling CUDA graph replay. It supports image pairs, top-down pose boxes, image encoders, Pi3 and VGGT
  scenes, and detectors that return a list for a batch of one image. For tiled restoration, use
  `model.tune_cuda_graphs_for(frame, tile=128)` to measure a complete request including blending.
  Linux x86-64 NVIDIA GPUs can reuse compatible RTX 5060 Ti replay settings automatically. Jetsons
  use separate Orin Nano measurements. A local trial can override an inferred default.
- Fixed InSPyReNet Fast keeping a second CUDA graph cache in kernels mode.
- Fixed MatAnyone in float16 (CUDA): the attention mask's sigmoid now runs in float32. In float16 it rounded logits near 0 to exactly 0.5 and marked those pixels foreground; the authors' float16 code has the same error. Outputs now match the float32 reference more closely (GPU golden mean difference 4.9e-5 -> 2.2e-6), with no speed cost.
- `interpolate_many(first, second, timesteps=(0.25, 0.5, 0.75))` renders multiple intermediate frames per image pair. FILM, RIFE, EMA-VFI and GIMM-VFI reuse work within the call on PyTorch. ComfyUI's Interpolate node enables this for multipliers above 2. Turn off `reuse_features` to limit peak memory. On a Linux RTX 5060 Ti in kernels mode, three 1080p frames took 337 ms instead of 588 ms with FILM and 43 ms instead of 47 ms with RIFE 4.26. FILM used 85 MiB more temporary GPU memory and RIFE used 22 MiB less.
- Python 3.10 is supported (it was 3.11 or newer): NVIDIA's JetPack 6 PyTorch wheels for Jetson exist for 3.10 only. One new dependency there, `tomli`; on 3.11 and newer nothing changes.
- The CUDA kernels build on Jetson Orin (aarch64, sm_87, JetPack 6) with `python tools/build_kernels.py`; none are published for download yet. The cuDNN fp16-accumulate convolutions run there with JetPack's cuDNN 9.3.
- Jetson Orin: fp32 accumulation runs at the fp16 rate there, so the fp16-accumulate kernels gain nothing by their precision alone. With cuDNN older than 9.10 every `cudnn_hacc` conv and transposed conv is tuned and then timed once against torch's own conv, and the faster one runs (RIFE 4.25 1080p kernels 183 -> 166 ms, portable 166 ms). On Orin the fused fp16 GEMMs of `lin` (ViT linears) are timed once per shape against cuBLAS (`wd-vit-tagger-v3` kernels 30.8 -> 28.1 ms). AllTracker's frame attention runs through memory-efficient SDPA on Orin, where cuBLAS runs its batched 16 x 16 GEMMs as slow gemv kernels (`alltracker` kernels 4.15 -> 2.28 s).
- Fixed: with warnings turned into errors (`python -W error`, pytest's `filterwarnings = error`), torch 2.11 loaded some convolutional models without folding their BatchNorms, with slightly different outputs.
- Apple MLX `rt-monster-plusplus-*` first call at a new size, or after macOS dropped its Metal shader cache, about 2.7 s faster (994x1482, float16: 12.5 s -> 9.8 s with no libraries built yet): the DINOv2 trunk, stage 0 and the motion mix run eagerly, so 11 of 67 fused Metal libraries (each built from source, ~0.25 s) are no longer needed. Warm call +0.8 % to +2.1 % in interleaved runs (float16 994x1482 0.609 -> 0.614 s, 480x640 0.1245 -> 0.1268 s, float32 994x1482 0.869 -> 0.887 s), peak memory unchanged (1058 / 343 MB float16, 1311 MB float32). `shared/mlx_rt_monster.py` is a hashed source: the `rt-monster-plusplus-*` MLX conversion caches rebuild once.
- Apple MLX fixed: `codeformer`, `gfpgan`, `lama`, `ppocrv5`, `hed`, `mlsd` and `lineart-anime` failed to load (and SEA-RAFT / MEMFOF failed in their first resize) with `ImportError: cannot import name '_taps'`: the shared bilinear weight matrices moved to `torch_cpu_np.linear_matrix` and `mlx_conv` / the two flow ports still imported the removed private helper. `mlx_conv` no longer imports it and the flow ports call `linear_matrix` (bit-exact to torch); `codeformer` and `sea-raft-s` / `memfof` golden tests pass on MLX. `shared/mlx_conv.py` is hashed into the conversion cache key of those seven families (the edit changes it), so their MLX conversion caches rebuild once on the next load. A regression test covers the cache writer receiving its own copy of the arrays.
- Apple MLX first load (conversion-cache miss) 0.8-4.8 s faster for the ports whose converters copied every weight through float64: the weights now reach MLX as float32 directly (`np32` in `_core/np_checkpoint.py`; float64 and non-floating tensors keep the old path). Affected ref families, whose conversion caches rebuild once on the next load: VGGT (`vggt-1b`, `vggt-omega-*`), Pi3, AnySplat, PointDiT, MapAnything, LingBot-Map, MegaFlow, MM-Grounding-DINO, OWLv2, EoMT, CLIP / SigLIP text-image retrieval refs, DINOv2 and its linear probes (classification, segmentation, `dinov2-vitl14`, `c-radio`), Depth Anything V2 and 3, TIPSv2, MiDaS / ZoeDepth BEiT backbone, the SwinSR-family refs (`swinir`, `vitpose`, `sapiens2-*`, ...), and every port built on the shared `mlx_vit`, `mlx_flow` and `mlx_vggt` helpers (UniDepth, UniK3D, Metric3D, AnyCalib, RoMa v1, Prompt Depth Anything, LingBot-Depth, Any2Full, MONSTER, DEFOM, BridgeDepth, WAFT-Stereo, FlexGlue, MatAnyone, MEMFOF). M1 Pro 16 GB, float16, new process, empty cache, 3 interleaved old / new pairs: `vggt-1b` load 14.5 / 14.2 / 13.9 -> 7.8 / 7.1 / 7.8 s, `mapanything-apache` 6.9 / 6.9 / 6.9 -> 5.1 / 4.9 / 5.2 s. The cache files are bit-identical (digest of every array name and its bytes, old against new code, per converter). Also fixed: the background cache writer shared its dict with the caller, so a converter that pops its arrays (DA3, CLIP) could write an empty file on a miss; the writer now gets a copy. Sources under 1 GB that use their own float64 steps (BN folds, matmuls, Python-scalar scaling) are unchanged.
- Apple MLX first load (conversion-cache miss) of the SAM family (`sam-vit-*`, `sam-hq-vit-*`, `mobile-sam`, `efficientvit-sam-*`) about 0.4 s (13-18 %) faster: the weights reach MLX as float32 directly instead of through a float64 copy of each tensor (the float64 pass was 1.0 s of a 2.4 s conversion). M1 Pro 16 GB, float16, `sam-vit-h`, three interleaved new-process pairs, warm page cache: load 2.13 / 2.17 / 2.18 -> 1.75 / 1.81 / 1.72 s, with the cache write 3.02 / 2.90 / 2.87 -> 2.47 / 2.64 / 2.54 s; the cache file's arrays are bit-identical (digest of every array). Cached loads, warm speed and outputs are unchanged. The conversion source files are hashed into the cache key, so users' SAM-family caches are rebuilt once (one conversion with PyTorch).
- Apple MLX: the unfolded 3 x 3 convolution of the Sapiens2 normals' head now lives in one shared helper (`shared/mlx_unfold.py`: `conv3x3`, `unfold_weight`, and a size rule `worth` on pixels x channels with a 192 MiB cap on the unfolded map); outputs bit-identical to before (1b, float16, 1024x768: max abs 0, 3064 vs 3072 ms warm, same peak 4278 MB), weight layout unchanged. No other port gains enough to use it: 62 ports traced, the best (`metric3d-vit-large`, six 1024 -> 1024 convs on 44 x 76) is estimated at 2.1 % (29 of 1424 ms), all others 0.6 % or less. No further cache rebuild beyond the Sapiens2 one below (same release, `mlx_net.py` is hashed).
- Apple MLX Sapiens2 normals (`sapiens2-normal-1b`, `-0.4b`) 3.6 % faster warm (1b float16, 0.4b float32 5 %): the head's two 3 x 3 convolutions on the 64 x 48 token map (1536 -> 1536, 1536 -> 3072 channels) run as one GEMM of the unfolded input instead of `mx.conv2d`, which reaches only 1.7 TFLOP/s on a map that small (151 -> 56 ms and 50 -> 29 ms alone). M1 Pro 16 GB, `sapiens2-normal-1b`, float16, 1024x768, 4 interleaved new-process pairs of 5 calls after 2 warm-ups: 3183 -> 3070 ms median (every pair 3.4-3.8 %), peak footprint unchanged (4.7 GB); output 69.6 dB below the signal against the previous MLX output (max abs 0.03, float16 rounding), `-0.4b` float32 119 dB (max abs 6e-5). The converted weights of both models are rebuilt once on the first load after the update (the cache layout and the hashed source file changed).
- Apple MLX Pi3 (`pi3`), AnySplat and PointDiT (`pointdit-b-512`, `pointdit-l-512`) 4-7 % faster warm: the q / k norm and the rotary embedding of their attention blocks run as the shared one-pass `mlx_vit.norm_rope_qkv` Metal kernel (LayerNorm for Pi3 and AnySplat through `mlx_vggt.Aggregator(fused=True)`, RMSNorm for PointDiT) instead of a float32 elementwise chain plus a copy of v. M1 Pro 16 GB, float16, new process per run, 4 interleaved old / new pairs, 7 calls each: `pi3` 8 x 336x518 7.60 -> 7.29 s (-4.1 %, MLX peak 3222 -> 2777 MB; depth 83.8 dB below the signal, confidence 62.2 dB), `anysplat` 8 x 336x518 4.29 -> 4.12 s (-3.9 %, peak equal; depth 74.8 dB, confidence 68.2 dB; the Gaussian count after pruning moves by 0.02 %), `pointdit-l-512` 994x1482 784 -> 731 ms (-6.8 %, peak 2418 -> 2240 MB; points 71.8 dB, depth 53.2 dB), `pointdit-b-512` 264 -> 247 ms (-6.4 %, peak 1345 -> 974 MB; points 70.5 dB, depth 50.1 dB; the sampler amplifies float16 rounding). Their golden tests pass. `mlx_net.py` is hashed into the conversion cache key, so the first MLX load of each of these refs rebuilds its cache once.
- Apple MLX MegaFlow 3.8 % faster warm: its aggregator now runs the q / k LayerNorm and the rotary embedding as the shared one-pass `norm_rope_qkv` Metal kernel (`fused=True`, as VGGT-1B), instead of a float32 elementwise chain plus a copy of v. M1 Pro 16 GB, float16, 768x1024, new process per run, 4 interleaved old / new pairs, 7 calls each: warm 6.38-6.39 -> 6.14-6.15 s (every run within 0.02 s), MLX peak 3863 MB unchanged; flow 70.5 dB below the signal against the previous MLX output (max abs 0.038 on flow up to 8.2 px, float16 rounding). `mlx_net.py` is hashed into the conversion cache key, so the first MLX load of MegaFlow rebuilds its cache once.
- Apple MLX `s2m2-*` first call at a new size, or after macOS dropped its Metal shader cache, about 3 s faster (`s2m2-s`, 994x1482: 13.3-13.8 s -> 10.1-10.3 s with no libraries built yet): the last stages (4x upsampling, disparity init) run eagerly, so 14 of 58 fused Metal libraries (each built from source, ~0.25 s) are no longer needed. Warm call about 2 % slower (`s2m2-s` 1.40 -> 1.43 s), peak memory unchanged (0.48 / 2.04 GB at 480x640 / 994x1482). `mlx_net.py` is a hashed source: the `s2m2-*` MLX conversion caches rebuild once.
- Apple MLX first load (conversion-cache miss) of every port 1-4 s faster: the converted arrays are written to the cache file on a background thread, so the first call overlaps with the write instead of waiting for it (the file is still written to a temporary name and renamed; a second load of the same file in that process waits for it; a process that ends right after the load finishes the file before exiting; `FASTFORKS_MLX_CACHE_SYNC=1` writes before the load returns, as before). M1 Pro 16 GB, float16, new process, external-disk weights and cache, interleaved old / new pairs: `megaflow` load 7.0 -> 4.5 s, `s2m2-xl` 2.5 -> 1.4 s (3 pairs), `sapiens2-seg-1b` 11.7 -> 8.0 s (3 pairs); the first call is as slow as before. No source hashed into a cache key changed, so existing conversion caches stay valid (a hash-key edit would rebuild them once).
- Apple MLX Depth Anything 3 (`da3-*`), VGGT-1B, VGGT-Omega and LingBot-Map 3-4 % faster warm: the LayerNorm of q and k and the rotary embedding run as one Metal pass (`mlx_vit.norm_rope_qkv`, float32 registers, one rounding) instead of a float32 elementwise chain plus a copy of v, behind a new default-off `fused` flag of the shared attention path (pi3, MegaFlow and AnySplat unchanged). M1 Pro 16 GB, float16, new process per run, interleaved old / new, 10 warm calls: `da3-giant-1.1` 994x1482 625 -> 605 ms (-3.2 %, 4 pairs, peak 3291 -> 2727 MB; depth 88.8 dB below signal, max abs 2.7e-4), `vggt-1b` 8 x 336x518 5.69 -> 5.47 s (-4.0 %, 5 pairs, peak 4814 -> 4439 MB; depth 76.6 dB), `vggt-omega-1b-512` 8 x 336x518 6.01 -> 5.77 s (-3.9 %, 4 pairs, peak equal; depth 80.6 dB), `lingbot-map` 8 x 480x640 6.61 -> 6.31 s (-4.4 %, 4 pairs, peak equal; depth 84.4 dB). The first MLX load of VGGT-1B, VGGT-Omega, LingBot-Map and of the other `mlx_vit.py` ports (ViTPose, OWLv2, EoMT, PARSeq, RoMa v1, DeDoDe, Sapiens2) rebuilds the conversion cache once (the sources are part of its key); Depth Anything 3's cache is unaffected.
- Apple MLX Perception Encoder (`pe-core-*`, `pe-spatial-*`) and the EVA02 classifiers (`eva02_large_patch14_448...`, `wd-eva02-large-tagger-v3`) 4-10 % faster warm at equal or slightly lower peak memory: the rotary embedding of q and k runs in the shared one-pass `rope_qkv` Metal kernel, as for V-JEPA 2 (and the EVA02 SwiGLU as the `swiglu` kernel). M1 Pro, 224x224 (wd-eva02 448x448), float16, 4 interleaved new-process pairs of 10 calls: `pe-core-t16-384` 3.6 -> 3.2 ms, `pe-core-b16-224` 15.0 -> 14.2, `pe-core-l14-336` 57.0 -> 54.8, `pe-spatial-l14-448` 56.3 -> 54.2, `eva02_large_patch14_448` 197.4 -> 189.6, `wd-eva02-large-tagger-v3` 196.2 -> 188.4; peak 1-9 % lower. float16 outputs are as close to float32 as before (`pe-core-l14-336` 41.5 -> 41.7 dB below the signal); float32 `pe-core-l14-336` 72.1 -> 64.1 ms. `mlx_features.py` and `mlx_vit_cls.py` are hashed into the conversion caches, so the first load of every `libnet` timm port (PE, EVA02, ViT classifiers) converts once more.
- Apple MLX V-JEPA 2 (`vjepa2-vitl-fpc64-256`, ViT-g alike) 7.7 % faster warm with slightly lower peak memory: the 3D rotary embedding of q and k now runs as the shared one-pass `rope_qkv` Metal kernel (`fused=True`) instead of unfused float32 elementwise chains. M1 Pro 16 GB, float16, 224x224, 4 interleaved new-process A/B pairs: warm 48.8 -> 45.0 ms (every run within 0.1 ms), MLX peak 651 -> 641 MB, process peak 917 -> 909 MB; output 73.7 dB below the signal against the previous MLX output (float16 rounding of 11 of 200k q values by one ulp, max abs 0.34 on activations up to 44). The conversion cache is keyed by `LAYOUT`, not by source, so existing caches stay valid.
- Apple MLX first load (conversion-cache miss) of the Stable Diffusion 2 depth / normal ports (`marigold-depth-v1-1`, `marigold-normals-lcm-v0-1`, `lotus-normal-*`, `stablenormal-turbo`, `depthfm-v1`) 25-43 % faster: the miss now reads the weight files ahead on one background thread in the order the conversion needs them (text encoder, UNet, VAE, then ControlNet; DepthFM: checkpoint, VAE) instead of faulting each memory-mapped file in with small reads. M1 Pro 16 GB, float16, new process per run, 3 interleaved old / new pairs, weights on an external disk (0.84 GB/s): `marigold-depth-v1-1` 18.5 / 18.2 / 18.9 -> 10.9 / 10.4 / 10.1 s, `depthfm-v1` 12.1 / 10.7 / 10.4 -> 8.1 / 7.7 / 7.8 s; the converted arrays are bit-identical (all 770 of `marigold-depth-v1-1` compared). `shared/sd2/mlx_net.py` and the DepthFM `model.py` are hashed into the conversion cache keys, so the first MLX load of these models rebuilds their cache once; cache hits are unchanged (0.13 s).
- Apple MLX first load (conversion-cache miss) of ports that convert one large checkpoint (Sapiens2, Sapiens, S2M2, SAM / SAM-HQ, NNFoundation ViT, MegaFlow) 1.9-4x faster at the same peak memory: the miss now reads the checkpoint front to back on a background thread (safetensors tensor by tensor) while the conversion runs, instead of faulting the memory-mapped tensors in one small read after another. M1 Pro 16 GB, float16, cold file cache, checkpoint on an external disk: `sapiens2-seg-1b` 22.5 -> 12.0 s, `sapiens-seg-1b-goliath` 41.9 -> 10.2 s, `s2m2-xl` 13.0 -> 4.3 s, `megaflow` 15.7 -> 8.0 s, `nnfoundation-vit` 11.5 -> 6.1 s, `sam-vit-h` 9.6 -> 5.1 s; peak footprint within 1 %, written cache arrays bit-identical (`s2m2-xl` compared). No source hashed into a cache key changed, so existing conversion caches stay valid.
- Apple MLX first load (conversion-cache miss) of the timm-based ViTs (Perception Encoder, SigLIP2, CLIP-style `libnet` ports) 2-3x faster with lower peak memory: the conversion builds the torch network from the checkpoint's own memory-mapped tensors (no random init, no second copy of the weights) and reads the file ahead on a background thread while it converts. M1 Pro 16 GB, float16, new process, external-disk weights: `pe-core-g14-448` 62 -> 26 s (peak footprint 9.4 -> 5.6 GB), `siglip2-g16-256` 30.3 -> 9.1 s (6.1 -> 3.0 GB), `pe-core-l14-336` 7.1 -> 3.5 s. The converted arrays are bit-identical and the cache files are unchanged (same names and contents format), so existing caches stay valid; cache hits are not affected.
- Apple MLX HRNet-W48 / mmseg kernels mode: the Winograd weights of the 189 stride-1 3x3 convolutions are no longer evaluated one by one in the first call (`conv_mlx.weights(..., lazy=True)`, the same kernel and bits, evaluated with the rest of the graph). M1 Pro, `hrnet-w48-fcn-ade20k` kernels float16, 1024x2048, filled caches, new process per run: first call 0.225 -> 0.178 s (warm 0.12 s unchanged, load 0.09 s, outputs identical); the surveyed kernels rows were re-measured (stale rows from 2026-11-25: float16 233.6 -> 129.8 ms, first call 1.26 -> 0.20 s) and `auto` now takes kernels for it.
- Apple MLX first call shorter with the default torch outputs: loading an MLX model now starts a background thread that imports torch (only when the outputs are torch tensors, torch is installed and not loaded yet), so the 0.4-0.8 s `import torch` overlaps with the model's work instead of running in the first call. Nothing changes with `outputs="numpy"` / `FASTFORKS_OUTPUTS=numpy` (torch is never imported) or without torch; `import fastforks` still imports none. M1 Pro, float16, new process per run, median of 5: `da3-giant-1.1` 994x1482 first call 1.23 -> 0.83 s (load + first call 1.42 -> 1.02 s), `sam3` 2.08 -> 1.69 s (2.27 -> 1.88 s), `depth-anything-v2-s` 0.60 -> 0.52 s; load time unchanged. Results unchanged.
- Apple MLX IGEV++ float16 faster, outputs bit-identical: the four 128 -> 96 channel 3 x 3 convolutions of each update run as 128 -> 64 and 128 -> 32 (MLX's implicit GEMM is slow at 96 output channels). M1 Pro, `igev-plusplus-sceneflow`, interleaved runs: 994x1482 5.9 -> 5.3 s, 480x640 1.26 -> 1.13 s, 375x1242 1.92 -> 1.75 s; MLX peak unchanged at 994x1482, +28 MB at the smaller sizes. float32 is unchanged (no gain there).
- Apple MLX point / box prompting (SAM, SAM-HQ, MobileSAM, EfficientViT-SAM, SAM 2.1, EdgeTAM) faster on large images: the binary masks come from one Metal kernel per layout that resizes and thresholds at once. M1 Pro, float16, one click on an embedded 3000x4000 image: `sam-vit-b` 24 -> 13 ms (MLX peak 401 -> 310 MB), `sam2.1-hiera-tiny` 22 -> 11 ms (301 -> 227 MB); 1080p and smaller unchanged. Masks bit for bit unchanged. The SAM 2.1 / EdgeTAM MLX conversion caches are built once again.
- Apple MLX GIMM-VFI-R (`gimm-vfi-r`, `gimm-vfi-r-p`) faster: the full-size decoder's wide 3 x 3 convolutions (256 channels) run as the F(4,3) Winograd Metal kernel instead of `mx.conv2d`. M1 Pro, `gimm-vfi-r`, 1088x1920: float16 10.8 -> 9.0 s, float32 17.5 -> 15.1 s; 736x1280: float16 4.7 -> 4.1 s, float32 7.3 -> 6.3 s; MLX peak memory within -3 % to +1 %. float32 frames move by at most 2e-6; float16 frames stay as close to float32 as before.

## 0.4.2 (2026-12-16)

Packaging only; no model or kernel code changed.

- `pip install fastforks` now also installs Apple's MLX on Apple silicon (the `libs` extra includes `mlx`, skipped elsewhere by its platform marker), so `device="mlx"` works without the `fastforks-core[mlx]` extra.
- The `fastforks` package has the same extras as `fastforks-core`, so `pip install "fastforks[sfm]"` (and `nifti`, `dicom`, `codes`, ...) works.
- A missing optional library's error names the package you installed (`fastforks[...]` or `fastforks-core[...]`); the NIfTI and DICOM messages use the same hint.

## 0.4.1 (2026-12-10)

- Float16 CUDA runs download a half-size float16 copy of the weights where the card lists one (83 weight files in 32
  families, `fastforks/<model>-fp16` on Hugging Face, pinned by revision) when the float32 file is not on disk. Each copy
  builds the same model as the float32 file (checked bit for bit per variant, `tools/fp16_identity.py`); a float32 file
  already on disk is still used and cast on load. The three `sam2.1` image-and-video models (tiny, small, base-plus)
  serve the float32 file for now: their float16 copies rounded tensors that the video mode keeps in float32, and they
  return once the corrected copies are uploaded.
- Faster CUDA kernels mode in many families (new fused kernels, CUDA graphs pinned for more inputs): for example `sam-vit-b` 31.9 -> 22.2 ms, `cellpose-sam` 677x677 326 -> 219 ms,
  `oneformer-swinl-ade20k` 1024x2048 106 -> 70 ms (RTX 5060 Ti). The speed and memory rows of kernels and portable are
  measured again (1139 rows), and `auto` follows them: it stays on portable where kernels measured no faster.
- `cellpose-sam` scores are deterministic: they were summed with an atomic `index_add_` (run-to-run noise in the last
  bits), now in a fixed order.
- Windows: the rebuilt kernel libraries (`fvm_conv`, `dpt_fused`, `cutlass_conv`, `igev`) are validated on Windows for
  17 families (golden checks on an RTX 5060 Ti); `docs/windows_test_checklist.md` lists the pre-release checks.
- The `gem-x-body` golden is a CPU self-reference of the port (its generator and settings are pinned in
  `tools/golden/gemx.py`), not an output of NVIDIA's original code.
- Developers: `tools/gpu_suite.py` takes the GPU lock command from `--lock` or `FF_GPU_LOCK` and refuses to start
  without it or `--no-lock`. The repository passes `ruff format --check`, `ruff check` and `ty check` again.
- Apple MLX MEMFOF (all four checkpoints) faster: the 512 and 1024 channel 3 x 3 convolutions run as the float32 Winograd Metal kernel. M1 Pro, 1080x1920 `memfof`, alternating runs: float16 3.2 -> 2.2 s (MPS 2.8), float32 3.9 -> 2.8 s; process peak footprint float16 about 1.95 -> 2.0 to 2.15 GB, float32 2.25 to 2.55 -> 3.1 to 3.2 GB (the transformed weights are held). The 2x checkpoints `memfof-kitti` / `-sintel` gain less (float16 15.7 -> 14.3 to 14.6 s, float32 18.9 to 20.0 -> 18.3 to 18.6 s; float32 peak 4.1 -> 4.4 to 4.6 GB). float32 flows move by at most 1e-5 px and stay as close to torch CPU float32; float16 flows move by at most 0.002 px, within their own float16 error.
- Apple MLX MatAnyone faster: the float32 sensory-memory convolution (512 -> 768) runs as the F(4,3) Winograd Metal kernel and the memory readout's top-30 as a Metal kernel instead of `mx.topk`. M1 Pro, float16, one 1080x1920 image 3197 -> 2889 ms (MPS 3080), a 22-frame 1080p video 19.1 -> 15.4 s; peak footprint of the image call up about 0.35 GB (1.42 -> 1.77 GB). The top-30 values are bit for bit as before; float32 alphas stay as close to torch CPU, float16 alphas move within their own float16 error.
- Apple MLX Fast-ACVNet / Fast-ACVNet+ slightly faster: the superpixel softmax and 3 x 3 up-sampling run as the Metal kernel LiteAnyStereo V2 already used, now shared (about 8 -> 0.5 ms alone; `fast-acvnet-plus-sceneflow` float16 994x1482 whole net about 1.5 % faster in interleaved runs). Disparities move by at most 1e-5 px, no farther from torch CPU float32; LiteAnyStereo V2 is bit for bit unchanged.
- Apple MLX HITNet: the image preparation kernel reads the padded size from its grid instead of its template, so a new image size no longer builds a Metal library (M1 Pro, `hitnet-eth3d`, float16, extra time of a never-seen size over a repeated one: median about 75 ms, now under 10 ms); outputs bit for bit unchanged.
- Apple silicon: `load("marigold-v2-depth")` without a device now takes the MLX port (bfloat16), as MPS cannot run the model; before, it chose the CPU.
- Apple MLX HITNet: image preparation, the up-sampling merges of the feature net and the first 1x1 convolution of each refinement stage as Metal kernels; hitnet-eth3d float16 149 -> 138 ms (float32 253 -> 241 ms). Disparities move by about 0.003 px (float16), on average closer to PyTorch float32.
- Apple MLX `recover-rn` faster: the 7x7 stride-2 stem runs as a 4x4 convolution of the pixel-unshuffled pair (50 -> 13 ms) and the convex 8x up-sampling as one Metal kernel (12 -> 1 ms). Flows move by at most 0.007 px (float16) / 6e-6 px (float32), no farther from torch CPU float32 than before. M1 Pro, 1080x1920: float16 415 -> 370 ms (MPS 382), float32 663 -> 584 ms, first call 0.53 -> 0.43 s, process peak unchanged.
- Apple MLX TotalSegmentator 2 (and the other MLX nnU-Net sliding windows): the label argmax over the 118 heads is one Metal kernel (120 -> 8 ms per 112x112x128 window), the weighted logit sum one fused kernel, and the NumPy resamplings are cheaper (the exact fused multiply-add without `np.nextafter`, the order-0 zoom innermost axis first); labels bit for bit unchanged. M1 Pro, 200^3 CT at 1.5 mm, float16: `totalsegmentator-total-3mm` 652 -> 495 ms (MPS 537), `-total-6mm` 120 -> 80 ms (MPS 108); `auto` takes MLX for `-total-3mm` (`-total-6mm` has no golden and stays as it was).
- Apple MLX SAM-family image preparation (SAM, SAM-HQ, MobileSAM, EfficientViT-SAM): an image that needs the resize is
  resized and normalised on the GPU, bit for bit the NumPy path; efficientvit-sam-l0 float32 55.1 -> 49.1 ms, below
  MPS.
- Apple MLX ViTPose / ViTPose++ slightly faster: the overlap-add of the first transposed convolution (with bias and ReLU, accumulated in float32) is one Metal kernel, and the host DARK decoding reads and blurs one square per heatmap instead of nine (1.95 -> 0.87 ms for 15 people, bit for bit the same). Heatmaps move by at most 5e-4 (float16) / 1.2e-7 (float32) and are not farther from torch CPU float32 than before; keypoints of low-confidence ties may land elsewhere. M1 Pro, 15 people, `vitpose-plus-small`: float16 67.5 -> 64.9 ms, float32 80 -> 73 ms, process peak about 30 / 40 MB lower; MPS Metal kernels float16 (57-58 ms) stay faster.
- Apple MLX LiteAnyStereo V2 (`las2-s`, `-m`, `-l`, `-h`) faster: the softmax and 3 x 3 convex 4x up-sampling run as one Metal kernel (about 8 -> 0.4 ms) and the convolutions with 40 output channels run zero-padded to 64 (up to twice as fast, bit for bit the same). Outputs move only through the new kernel, at most 1.2e-5 px, and are not farther from torch CPU float32 than before. `las2-s` float16 142 -> 119 ms, float32 174 -> 149 ms (M1 Pro, 994x1482; MPS Metal kernels float16 123 ms), so `auto` now takes MLX float16; its process peak grows by 34 MB (float16) / 47 MB (float32). `las2-m` 181 -> 160 ms, `-l` 300 -> 277 ms (float16).
- Apple MLX PP-OCRv5 (`ppocrv5-mobile`, `-server`): the detector input, text-line crops, recogniser batches and greedy CTC step run on the GPU (`ocr/_mlx_host.py`, as PP-OCRv6; both now share `_mlx_host.read`), no longer in NumPy with the recogniser's `[6, T, 18385]` probabilities copied to the host. Boxes, texts and scores equal as bytes to the previous code (13 pages incl. blank, noise, rotated and 156 lines, float16 and float32; PP-OCRv6 likewise). M1 Pro, 1080x1920 text page, fp16, warm: mobile 600 -> 229 ms (fp32 657 -> 288), server 1600 -> 1234 ms (fp32 1909 -> 1588); first call mobile 0.73 -> 0.31 s; peak footprint mobile 1.99 -> 0.77 GB, server 2.68 -> 1.44 GB. `auto` now takes MLX (float16) for `ppocrv5-mobile` (MPS: 550 ms). (The mobile default on a Mac was already MLX float16.)
- Apple speed rows re-measured (M1 Pro, MLX and MPS) with the new MLX first-call protocol for the 25 models `auto` runs on MLX with less than 40 ms to spare: all stay on MLX; within MLX `auto` now takes float32 for `dinov2-vits14`, `mobilenetv1_100`, `pe-spatial-t16-512` and `resnet18` and float16 for `shufflenet_v2_x1_0` and `starnet_s2`, and `vit_base_patch16_224.augreg2_in21k_ft_in1k` with `dtype="float32"` stays on MPS.
- Apple MLX first-call times in the speed survey (`tools/speed_survey.py`): the inputs are in memory before the load and a full garbage collection runs before it, so `first_call_s` is that of a call right after `load` (before, 20 ms either way depended on where Python's collection fell, and large inputs built in between hid up to 30 ms of the Metal warm-up). EfficientFormer L1 / L3 / L7 and V2-S0 / S1 / S2 re-measured on MLX and MPS: MLX first calls 69-90 ms, `load` about 30 ms lower (the collection no longer falls into it), no model changes between MPS and MLX; other rows keep their old protocol until re-measured. `efficientformer_l1`'s higher first call than in November is the Metal start-up that its 1 s load used to cover (load plus first call: about 1.0 s then, under 0.2 s now).
- Apple speed rows re-measured (M1 Pro, MLX and MPS, filled Metal cache) for the 22 models whose MLX `auto` route was held back by the first-call limit: `auto` now takes MLX for `dwpose-s`, `realesrgan-x2plus` and `vgg16.tv_in1k` (float16), requested float16 or float32 gains a route on several others, and `efficientformer_l1` goes back to MPS (first call 75 ms against a limit of about 34 ms).
- Apple MLX first call of a process, every MLX model: the warm-up of the first load (`_core.mlx.warm_device`) builds a tiny custom kernel on a second thread beside the first evaluation, so the Metal compiler is started before a small model's first call; load time unchanged, outputs bit for bit unchanged (EfficientFormer-L3 / L7, V2-S0 / S1 / S2 and `ppocrv5-mobile`, float32 and float16). The antialiased resize no longer imports `numpy.ma` (6 ms). M1 Pro, first call: `efficientformer_l3` / `l7` / `efficientformerv2_s0`-`s2` 73-95 -> 58-68 ms, warm calls unchanged within the noise. Auto now takes MLX for `efficientformer_l7` and `efficientformerv2_s2`.
- Apple MLX RT-DETRv2, D-FINE and DEIM (`detection/_rtdetr_mlx.py` `_select`): the box head runs only on the 300 selected memory rows (it is row-wise) instead of all 8400 before the top-k, outputs bit for bit unchanged (`np.array_equal` on logits and boxes, batch 2). M1 Pro, fp16, 640x640, warm: `rtdetrv2-l-coco` 51.4 -> 49.9 ms, `rtdetrv2-s` 24.1 -> 23.7 ms, `dfine-m` 28.0 -> 26.9 ms; MLX peak unchanged.
- Apple MLX PP-OCRv6 (`ppocrv6-tiny`, `-small`, `-medium`): both networks' arrays now come from the conversion cache (`ppocrv6-v1-det` / `-rec`, one file per run dtype) instead of being converted from the Paddle checkpoints on every load (801 single-array casts and evaluations and a read of both parameter files); a hit builds the networks over a zeros skeleton read from the program JSON (`paddle_params.skeleton`, new `mlx_port.cached` for builders that are not torch modules) and imports no PyTorch, as before. The batch norm gains and offsets that were built outside `swin.arr` go through the cache too. Detector and recogniser outputs equal as bytes against the previous code (random inputs, 3 models x float16 / float32, on the miss and on the hit); MLX peak unchanged. M1 Pro, new process, `load` median of two, fp16: tiny 0.173 -> 0.057 s, small 0.222 -> 0.064 s, medium 0.328 -> 0.075 s. The first load after the update converts once (files 2 to 135 MB per network).
- Apple MLX antialiased resize weights (`shared.mlx_aa._aa_matrix`, used by the models that resize with torch's `antialias=True` through `mlx_graph` / `mlx_matting`: BiSeNet, U2-Net, InSPyReNet, the graph-translated ports): a new input size builds its `[out, in]` weight matrix in blocks of rows with equal window length instead of one Python iteration per output row, bit for bit the same matrix (`np.array_equal` and dtype on 3856 cases: 230 size pairs, align_corners, scale, bilinear and bicubic). 2.5 to 6.8 ms -> 0.2 to 2.1 ms per axis (M1 Pro); the first call at a new size of `bisenet-face-parsing` 18.7 -> 14.6 ms, warm calls and memory unchanged.
- `sam-3d-body-dinov3-h` and `gem-x-body` take an optional camera: `model(image, boxes=..., intrinsics=K)`, K `[3, 3]` in pixels of the input (`[[fx, s, cx], [0, fy, cy], [0, 0, 1]]`), one for all images or `[B, 3, 3]` one per image (a list of images takes a list), on every backend (MLX without torch with `outputs="numpy"`). `focal` is then fx and the keypoints are the 3D keypoints plus `translation` projected with K. As in the reference code, the crop condition and the body's depth use fx and the projection the whole matrix (SAM 3D Body's rays fx and fy); the networks were trained on square pixels. Without `intrinsics=` results are bit for bit unchanged. Other pose models raise `InputError` when given intrinsics; the checks are depth's (`[3, 3]` / `[B, 3, 3]`, fx, fy > 0, last row `[0, 0, 1]`, finite).
- Apple MLX body models, loads shorter, results unchanged: `sam-3d-body-dinov3-h` keeps the MHR pose correctives' output layer in the conversion cache as its nonzero blocks (49 MB instead of 694 MB, cache layout `mhr-v2`) and no longer scans 660 MB for them on every load; `gem-x-body` keeps the prepared SOMA rig (the parsed template USD, twist tables, identity basis) in the conversion cache (`soma-rig-v1`) instead of parsing it on every load. M1 Pro, fp16, `set_outputs("numpy")`, new process, conversion files in the page cache: `sam-3d-body-dinov3-h` load 0.71-0.83 -> 0.24 s, max RSS 2.9 -> 2.3 GB; `gem-x-body` load 0.42 -> 0.23 s; warm calls and MLX peaks unchanged. SAM 3D Body: all 25 result arrays equal as bytes (golden call and a 512x448 call); GEM-X: rig equal field by field and 16 of 17 results equal as bytes (`vertices` differs by one ulp at 0.07 % of the values from run to run even in the old code: an atomic scatter-add). The first load after the update converts the two files once (needs PyTorch). `nlf-l` and the first-call and new-size delays (Metal pipeline compilation, no host tables) are measured in `docs/plans/mlx-improvement-carryover.md`, Round seven.
- Apple MLX host-side round five, results bit for bit unchanged (old against new `np.array_equal`, the old code kept in the same process): the top-k after the sigmoid of Mask / Faster R-CNN (RPN, per level), RF-DETR, LW-DETR and the RT-DETR family (D-FINE, RT-DETRv2) uses `detection._nms_host.top_k_stable`, which partitions for the k-th value and stable-sorts only the candidates at or above it (ties keep the ascending index order of `np.argsort(-v, kind="stable")`, NaN falls back to the full sort; 3000 random arrays incl. heavy ties, signed zeros, NaN, inf, plus the model outputs on the golden photo and 4 random / flipped images per model, float16 and float32). M1 Pro, uint8 NumPy golden input, new process, warm best of 15: `mask-rcnn-r50-fpn-3x-coco` fp16 153.4 -> 140.9 ms (fp32 178.4 -> 160.0), `faster-rcnn-r50-fpn-3x-coco` fp16 150.5 -> 137.1 ms, `dfine-n-coco` fp16 11.1 -> 9.3 ms (fp32 13.1 -> 11.8), `rf-detr-n-coco` fp16 17.9 -> 15.9 ms (fp32 19.3 -> 18.2); MLX peak unchanged. PP-OCR's host `crop_quads` (`ocr/_host.py`) runs every crop of a page in one pass with a packed-pixel gather (one uint32 per pixel carries the three channels; the 16 bicubic taps are one gather and one integer `einsum`, same int32 arithmetic): 6.4 -> 3.2 ms for 12 lines, `ppocrv5-mobile` 36.2 -> 33.0 ms, `ppocrv5-server` 110.0 -> 107.2 ms, crops equal as bytes on the golden page and 300 random pages / quads (also with a small chunk size), MLX peak unchanged (123 / 250 MB). The LightGlue / XFeat `resize_long` caches its antialias matrices by `(n, f)` (`_blur_matrix_mx`, 4 entries): a 2000x1500 -> 1024 resize 10.0 -> 6.3 ms warm, output equal to the uncached one; the cache keeps up to about 25 MB of matrices resident.
- Apple MLX MediaPipe landmarkers (`mediapipe-face-landmarker`, `mediapipe-hand-landmarker`): the host crop (`mediapipe_face/host.py` `warp`: the 128 px detector letterbox and the 256 px landmark crops) is cheaper, results bit for bit unchanged. The bilinear taps are row gathers (`np.take`, one row per pixel, channels last) from a window of just the pixels the crop reads (zero outside the image, replacing the in-bounds masks), with one weight per value so the products run over long inner loops, instead of four 3-plane fancy-index gathers from a full float32 copy of the image; the operations and their order are the old ones. Old against new `warp` / `letterbox` on 608 random crops (1-3 crops, 4-256 px outputs, 8-800 px images, rotations, centres far outside the image, `"border"` and `"zeros"`): equal as bytes; and the outputs (keypoints, scores, boxes) of both models on the 512x512 face photo equal as bytes. M1 Pro, float32, uint8 NumPy 512x512, new process, warm best of 15: `mediapipe-face-landmarker` (1 face) 12.66 -> 9.9 ms, `mediapipe-hand-landmarker` (no hand: the letterbox only) 6.76 -> 6.0 ms; MLX peak 26.3 / 49.4 MiB unchanged. The `warp` of a 256 px crop of a 512x512 image alone: 5.4 -> 3.0 ms.
- Apple MLX R-CNN (`faster-rcnn-*`, `mask-rcnn-*`; the shared NumPy `pose._host.nms` also serves YOLOX, RTMDet, RTMO, RetinaFace, YuNet): greedy NMS no longer builds the `n x n` overlap matrix, each kept box is compared only with the boxes still alive after it, so the RPN's 5 x 1000 proposals cost a fraction of it. Kept indices bit for bit unchanged (old against new `np.array_equal` on the 10 NMS calls of a call, 2000 random box sets of 50-3000 boxes at four IoU thresholds, float32 and float64, `eps` 0 and 1e-6, NaN and empty inputs; and on the outputs of `mask-rcnn`, `faster-rcnn`, `yolox-s`, `rtmdet-tiny-coco`, `retinaface-mobilenet0.25`, `yunet-n`, `rtmo-t` on 3 photos x 2-3 thresholds). M1 Pro, `mask-rcnn-r50-fpn-3x-coco`, fp16, uint8 NumPy 400x600 photo (4 detections), new process, warm best of 10: 216.1 -> 151.9 ms (the NMS of one call 82.6 -> 25.8 ms); MLX peak 406 MB unchanged.
- Apple MLX YOLOX (`yolox-*`) and every user of the OpenCV-linear host resize (`yolox`, RTMDet, RTMO, PP-OCR crops): the host side of a call is cheaper, results bit for bit unchanged (new code against the previous one: `np.array_equal` on boxes, scores and labels for `yolox-tiny`, `-s`, `-m` on 7 images x 9 thresholds, 4000 detections; the resize on 168 random size pairs, uint8 and float input). `cv2_linear_host` runs the horizontal pass once per source row either vertical tap reads (an upscale read every row twice) and gathers the rows with `np.take` (4x faster than fancy indexing on that axis): 5.6 -> 3.5 ms for 400x600 -> 426x640. YOLOX takes the sigmoid, argmax and box decode only for the cells whose objectness logit can reach the threshold (a float32 compare on the logits first, then the exact test on the float32 scores of those cells), instead of all 8400 x 80 class logits. M1 Pro, fp16, uint8 NumPy 400x600 photo (6 detections), new process, warm best of 10: `yolox-s` 20.7 -> 16.4-16.6 ms, `yolox-tiny` 10.0 -> 8.9 ms, `ppocrv5-mobile` (132x551, 12 lines) 36.5 -> 34.7 ms; the MLX arrays and so the MLX peak are untouched.
- Apple MLX RTMDet (`rtmdet-*`): the host side of a call is cheaper, results bit for bit unchanged (checked against the previous code on 5 images x 3 thresholds, 607 detections, `np.array_equal` on boxes, scores and labels). The sigmoid runs only on the logits that can reach the threshold (a float32 compare on the logits first, then the exact test on the float32 sigmoid of those), and the boxes are decoded for the kept cells only, instead of the sigmoid of all 8400 x 80 logits and the exponential of all 8400 box distances. M1 Pro, `rtmdet-tiny-coco`, fp16, uint8 NumPy 480x640, new process, warm best of 10: 18.84 -> 16.01-16.16 ms (three runs), MLX peak 66.1 MiB unchanged. Leaving out the NHWC contiguity copy of the input (strided `mx.array`) was 14.77 ms but raised the MLX peak by 2.3 MiB: not done.
- Apple MLX swin-family restoration (`swinir-m-x2`, `swin2sr-x2`, `dat-light-x4`; shared `swin_sr` code, so `hat` and `drct` too): a lower one-pass MLX peak at 1024x1536, outputs bit for bit unchanged. The group and body conv tails run in row bands with a halo (one in flight), the block input is donated to its bands, the band join is its own step, and DAT's blocks are split into several evaluated steps (channel: qkv, normalised q and k, attention, branches, output, FFN; spatial: projection, per-branch window chunks, mixing, FFN). M1 Pro, fp16, uint8 NumPy 1024x1536, new process, warm best of 3: swinir-m-x2 3588 -> 2998 MiB (19.46 -> 19.2-19.3 s), swin2sr-x2 4006 -> 2982 MiB (23.5 -> 23.0 s), dat-light-x4 4213 -> 3148 MiB (6.46 -> 6.07-6.13 s).
- Apple MLX NAFNet with a TLC window (`nafnet-gopro`): a lower one-pass MLX peak on large images, outputs bit for bit unchanged (also with `tile=512`): the float32 running sums of the box-mean attention run in channel bands of about 96 MB, each evaluated before the next, instead of about ten full-size float32 maps alive at once. M1 Pro, fp16, 1024x1536 uint8 NumPy input, new process: MLX peak 3229 -> 2293 MiB, warm 1509-1522 -> 1506-1524 ms (best of 5, interleaved, three rounds). restormer-deblur (5857 MiB) is unchanged: its peak is two full-resolution steps overlapping in the depth-1 pipeline, and waiting for each (peak 3833-4303 MiB) cost 24-36 % warm time.
- `pose.track_poses` and `pose.anonymize` no longer import PyTorch with MLX models (face / person detector, pose model) and `fastforks.set_outputs("numpy")`: the tracks, the One-Euro smoothing (`tracking.filters.HostOneEuroFilter`, the float32 arithmetic of the torch filter), the OpenPose JSON, the face / person cover (blur, pixelate, feathered ellipse, mask dilation) and the downscale for large faces are NumPy, with `PoseVideo` / `Anonymized` holding arrays then (tensors otherwise, as before). `fastforks.shared.torch_cpu_np` is PyTorch's CPU area, bilinear and nearest resizes and stride-1 max-pool in NumPy, bit for bit (fused multiply-adds and reduction order emulated). Keypoints, boxes, ids, images and masks are bit for bit those of the torch path. Fixed: `anonymize` with an MLX face model failed (it built its frames for the model's device object). M1 Pro, `yunet-n`, one 288x512 image, new process, load included: 0.28 s, max RSS 132 MB (294 MB when torch is imported first).
- `volume` TotalSegmentator on MLX (`totalsegmentator-total`, `-total-3mm`, `-total-6mm`: the v2 nnU-Net grid, fold 0, no mirroring) no longer imports PyTorch from a warm conversion cache with `fastforks.set_outputs("numpy")`: bounding box, CT normalisation, padding, the sliding window with the float16 importance map, the label merge and both resamplings are NumPy (`volume/_host.py`, `_host_mlx.py`, `totalsegmentator/mlx.py`); `VolumeModel` calls take and return NumPy arrays on that path. Labels are bit for bit those of the torch glue (the trilinear resample emulates PyTorch's fused multiply-add exactly). The v3 refs (cubic resample, which NumPy cannot reproduce bit for bit), the 839 safetensors refs, `load(weights=...)`, several folds, mirroring and embedded weights fall back to the torch glue as before. M1 Pro, `totalsegmentator-total-3mm`, float16, new process, load and four small CT volumes, median of 3: 2.9 -> 2.3 s (load 1.03 -> 0.37 s), max RSS 430 -> 206 MB. nnInteractive still imports torch. Cache layout tag unchanged.
- Apple MLX antialiased resizes (`shared.mlx_resize`: the input resize of the models that use torch's antialiased
  bicubic / bilinear, such as the multiview and splat families, SAM 2, SeedVR2, `features`): a new input size builds
  its resize taps straight from the filter windows instead of from a dense `[out, in]` weight matrix, bit for bit the
  same taps (7 to 9 times faster: 480 -> 518 0.64 -> 0.23 ms, 1920 -> 1022 3.6 -> 0.37 ms, 4000 -> 1024 9.0 -> 0.54 ms,
  M1 Pro, per axis, median of 7); warm calls and results unchanged.
- MLX SAM 3 `video` (points, boxes or masks on frame 0) no longer imports PyTorch from a warm conversion cache with `fastforks.set_outputs("numpy")`: the frames are resized on MLX (`pixels`, as for image prompts) and the tracker's NumPy arrays are returned as they are; masks, logits and scores are bit for bit those in a process with PyTorch. M1 Pro, `sam3`, new process, load and a 4-frame box video: max RSS 2170 -> 1945 MB, time 7.0 s -> 6.4-8.5 s (the trunk dominates).
- `restoration.remove_objects` no longer imports PyTorch from a warm conversion cache with `fastforks.set_outputs("numpy")` and MLX models (`sea-raft-s`, `big-lama`, SAM 2.1 / Grounding DINO for the prompts): the flow chains, the forward-backward check, the composition and the keyframe passes are NumPy (`restoration/remove_host.py`), and `RemovedVideo` holds NumPy arrays instead of tensors then (tensors for torch outputs, as before). Frames, mask, inpainted pixels and keyframes are bit for bit those of the previous code with its tensors on the CPU; against the previous code on MPS (what an MLX-backed `device="mps"` ran) 0.2 % of the uint8 values differ by one level, none outside the mask, because MPS elementwise arithmetic is not exact. M1 Pro, 12 frames of 240x320 with `masks=`, new process, load included, medians of 3: 2.99 -> 1.72 s, max RSS 643 -> 430 MB. The torch path stays for other backends.
- `promptable_segmentation.segment_instances` (Grounding DINO or another MLX detector, ByteTrack, SAM 2.1 box prompts) no longer imports PyTorch from a warm conversion cache with `fastforks.set_outputs("numpy")`: the bookkeeping is NumPy, `VideoInstances` / `ObjectTracks` / `ByteTracker` hold NumPy arrays instead of tensors, and tensors come back at the end as before otherwise; `detection.ByteTracker` takes NumPy detections. Label maps, ids, boxes, scores and held flags bit for bit those of the torch route. M1 Pro, `grounding-dino-tiny` + `sam2.1-hiera-tiny`, new process, load and 8 frames of 240x320, median of 5: 4.38 -> 3.73 s, max RSS 853 -> 702 MB.
- MLX SAM 2.1 `video` (and `samurai=True`) no longer imports PyTorch from a warm conversion cache with `fastforks.set_outputs("numpy")`; masks, logits and scores are bit for bit those in a process with PyTorch. M1 Pro, `sam2.1-hiera-tiny`, new process, load and a 6-frame 480x640 box video, median of 5: 2.18 -> 1.66 s, peak footprint 895 -> 764 MB, max RSS 525 -> 369 MB. The SAM 2.1 image and video conversion caches are made once more (that conversion needs PyTorch). `segment_instances`, `restoration.remove` and SAM 3 `video` still import it.
- MLX `stereo.from_photos` (calibrated and uncalibrated) no longer imports PyTorch with `fastforks.set_outputs("numpy")`, MLX models and a sparse matcher (`aliked-lightglue`, the default): the downscale and the homography warps run in Metal kernels, rectification and read-back on NumPy; every result is NumPy and bit for bit that of the torch path (101 arrays of 7 uncalibrated / calibrated, swapped, downscaled and 1080p calls with `las2-s`). M1 Pro, `las2-s` + `aliked-lightglue`, 384x640, new process, medians of 3, against the previous code with torch imported by the caller: load 0.84-0.85 -> 0.24 s (first call, new-size first call and MLX peak unchanged), warm 1080p 0.325 -> 0.31 s uncalibrated but 0.27 -> 0.29 s calibrated (array copies between the layouts), process peak 0.79-0.89 -> 0.75-0.76 GB. `rectify_uncalibrated` takes NumPy matches (returning NumPy homographies), and `warp_homography` NumPy images in an MLX process without torch. Fixed: `from_photos` with MLX models failed in a process that had not imported torch; with `outputs="numpy"` it failed on every backend; `VerifiedMatches.inlier_ratio` failed on NumPy results.
- MLX calibrated stereo (`rig=` calls, `views="both"`, `run_many` with and without a rig) no longer imports PyTorch with NumPy outputs: the rectification maps are built in NumPy, the images are rectified in one Metal kernel, and depth, point clouds, `valid` and `unrectify` are NumPy (the public methods of a `Rectification` / `RectifiedRig` too, for NumPy input in an MLX process that has not imported torch). With pinhole, OpenCV, double-sphere, UCM and EUCM cameras the results are bit for bit those with torch; with the KB4, Fisheye624, FOV and thin-prism fisheye cameras float32 `atan2` / `sin` / `cos` round differently by about 1 ulp, so a few pixels of an 8-bit rectified image differ by one level (31-41 of 191k in our test; 16-bit up to 4) and unrectified depth can take a neighbouring pixel at a handful of places. M1 Pro, `las2-s`, 384x640, new process, load excluded, first call: `rig=` 0.9-1.1 -> 0.12-0.15 s, `views="both"` 0.70 -> 0.15, `run_many` with a rig (3 pairs) 0.77-0.79 -> 0.20-0.22, without 0.70 -> 0.15-0.37; process peak 0.66-0.97 -> 0.46-0.77 GB; warm calls, later new sizes and MLX peak unchanged within the noise. Fixed: calibrated calls with `outputs="numpy"` in a process with torch loaded returned torch tensors.
- Apple MLX RetinaFace and YuNet: faster calls, most on large images, results bit-identical: only the anchors / cells above the score threshold are decoded (a 12 MP image has half a million), and YuNet pads its input in one buffer. M1 Pro, uint8 NumPy input, warm, new processes interleaved, medians: `retinaface-mobilenet0.25` 3000x4000 160 -> 104 ms, 720x1280 15.9 -> 11.0; `yunet-n` 3000x4000 125 -> 107 (122 -> 105 in a second series), 720x1280 11.5 -> 10.5; MLX peak unchanged, process peak equal or lower.
- Apple MLX: faster calls on large integer images in the models that take float images (and so for every model on MLX that converts uint8 or uint16 input), results unchanged: the conversion to float32 on the host runs in row bands on up to 4 threads. M1 Pro, 3000x4000 uint8 NumPy input, warm, new processes interleaved, medians: `zipdepth-base` 69 -> 33 ms, `segformer-b0-ade20k` 123 -> 85, `moge-2-vits-normal` 439 -> 407 (451 -> 412 in a second series), `unidepth-v2-vitl14` 1062 -> 1025 (3 runs); MLX peak memory unchanged; 720x1280 about 1 ms faster or unchanged.
- Apple MLX PP-OCRv6: faster calls on large pages, results unchanged: the coordinates of the text-line crops are
  computed on up to 4 threads for large pages and written into one int16 buffer. M1 Pro, `ppocrv6-tiny`, rendered
  pages, warm: 3000x4000 (53 full-width lines) 540 -> 502 ms (the crops 82 -> 41), 2480x3508 (45 lines)
  350 -> 301 ms (75 -> 31); smaller pages and MLX peak memory unchanged, process peak lower (810 -> 620 MB at
  3000x4000).
- Apple MLX MoGe is faster on large images: the output maps are resized per pixel in one kernel and post-processed in
  row bands (moge-2-vits-normal, M1 Pro, 3000x4000: 675 -> 407 ms, MLX peak 792 -> 767 MiB, process peak
  2.35 -> 1.95 GB; 720x1280: 282 -> 274 ms), with the same results.
- MLX segmentation labels (SegFormer, SegNeXt, BiSeNet, the mmseg networks, Mask2Former, EoMT, Sapiens, Sapiens2, DINOv2 linear heads): faster calls, most on large images, labels unchanged: the resize-and-argmax kernel first finds, per 16 x 16 tile of output pixels, the classes that can win there (from the minimum and maximum of the low-resolution scores the tile reads) and walks only those, with the same arithmetic. M1 Pro, `segformer-b0-ade20k`, float16, uint8 NumPy input, new processes interleaved with the old code, medians of 5: warm 3000x4000 265 -> 113 ms, 720x1280 32.3 -> 20.8 ms; MLX peak and process footprint unchanged; first call after load 341 -> 185 ms and 116 -> 101 ms (the kernel's first build on an empty shader cache costs about 5 ms more). Scores without any structure (random noise) gain nothing: up to 10 % slower with two resize steps, about 1 ms with one.
- MLX OCR (PP-OCRv5, PP-OCRv6): faster calls on large pages, results unchanged: the connected components of the text map are found in vectorised NumPy (only rows with text are scanned; no Python loop over the runs). M1 Pro, `ppocrv6-tiny`, rendered text pages as uint8 NumPy, new processes interleaved with the old code, medians of 3: warm call 81 to 75 ms at 1280x720, 437 to 389 ms at 2480x3508 (45 lines), 583 to 532 ms at 3000x4000 (53 lines), 700 to 635 ms at 3000x4000 (82 lines); MLX peak memory unchanged. The components step alone: 49-66 ms to about 2 ms on the large pages, 4.9 s to 0.12 s on a 3000x4000 uint8 noise image with 92000 components (one run each: the whole call 4.9 s to 0.42 s).
- Fixed: `DepthResult.save` of a point cloud (`.ply` / `.las` / `.laz`) failed on NumPy results (`outputs="numpy"`: `'numpy.ndarray' object has no attribute 'masked_fill'`), and MLX depth calls with `intrinsics=` imported PyTorch. Both now run on NumPy; depth maps, intrinsics and cloud files are unchanged. The messages for non-numeric or ragged `intrinsics` on MLX changed wording. M1 Pro, `moge-2-vits-normal` with `intrinsics=` and NumPy outputs, new processes, medians of 5: load plus first call 1.94 s to 0.62 s, peak resident memory 405 to 245 MB; warm call (0.31 s) and MLX peak memory unchanged.
- MLX in a `fork()`ed child of a process that had imported `mlx.core` now raises `BackendUnavailableError` (start workers with `spawn`) instead of segfaulting or failing to create Metal events: Metal does not survive a fork. Model loads and calls with `device="mlx"` (and "mps" / "auto" routed to MLX) are covered; a child of a process that had not imported `mlx.core` runs MLX as before.
- Fixed: a first `fastforks.load` inside an `atexit` handler raised "can't register atexit after shutdown"; the same handler can now also read image files and write TIFF maps (sequentially: Python's thread pools take no new work at shutdown). `import fastforks` imports `concurrent.futures.thread` for this (every load did already).
- MLX SAM 3 image prompts no longer import PyTorch: with NumPy outputs (`outputs="numpy"`) a warm load, `get_image_embeddings` and text / exemplar-box calls run on NumPy and MLX, and results are bit for bit the same (results are torch tensors by default, as before). `video` still needs PyTorch, and so does the first load (conversion, including the position tables) and every `load(weights=...)`. The conversion cache of `sam3` is rebuilt once. With NumPy outputs `ImageEmbeddings.features` are NumPy arrays, and a non-numeric `input_boxes` is reported with other wording. M1 Pro, `sam3`, float16, NumPy outputs, new process to the first result: 5.3 -> 4.3 s, process footprint 4.3 -> 3.2 GB (torch outputs: 5.4 -> 4.8 s, 4.3 -> 3.3 GB); warm calls and MLX peak unchanged.
- MLX nnFoundation (volume encoders) no longer imports PyTorch: a warm load and call run on NumPy arrays (`device="mlx"`, `outputs="numpy"`; results are torch tensors as before by default). Features are bit for bit the same, and a big-endian NumPy volume is now accepted on this route instead of failing. M1 Pro, `nnfoundation-cnn`, 128^3 NumPy volume, new processes (medians): start to first result float16 1.65 -> 0.96 s and float32 2.18 -> 1.19 s, process footprint 1.84 -> 1.68 and 2.70 -> 2.54 GB; `nnfoundation-vit` float16 18.6 -> 17.3 s, 2.43 -> 2.27 GB; warm calls and MLX peak unchanged. The first load after the update converts the weights again. Also fixed: the volume tasks' error for a path argument repeated its hint.
- MLX DepthFM: faster calls on large images, outputs bit-identical: Pillow's bilinear input resize runs in the shared Metal kernel instead of a NumPy loop. M1 Pro, `depthfm-v1`, float16, `long_side=640`, 3000x4000 uint8 NumPy input, warm (separate processes): 5.33 -> 4.96-4.97 s; MLX peak unchanged (5152 MiB). The change is in a conversion source, so cached DepthFM weights are converted once again (they are anyway after 0.4.0, whose shared SD2 network file changed since).
- macOS, models that take uint8 images as they are (`arrays="numpy"` runners such as MLX CLIPSeg and the top-down pose models): an interleaved RGB image becomes planar through Accelerate (on the calling thread) in place of NumPy's strided copy, bit for bit the same: about 1.7 instead of 11.7 ms for 3000x4000. M1 Pro, float16, 3000x4000 uint8 NumPy input, warm (separate processes): `clipseg` 61-64 -> 51-53 ms, `hrnet-w32` 36-41 -> 26-27, `rtmpose-m` 24-25 -> 13-16, `vitpose-base` 31-36 -> 22-27; MLX peak unchanged.
- MLX UniDepth V2 and UniK3D: faster calls and less memory on large images, outputs bit-identical: only the input rows the resize reads are normalised, and the maps go back to the input size in one Metal kernel in place of two gather-and-lerp passes. M1 Pro, float16, 3000x4000 uint8 NumPy input, warm (separate processes): `unidepth-v2-vitl14` 1000-1019 -> 965-987 ms, MLX peak 2001 -> 1562 MiB, process footprint 2.78-2.86 -> 2.28-2.30 GB; `unik3d-vitl` 1051-1061 -> 989-994 ms, 1754 -> 1406 MiB, 2.59 -> 2.26 GB; 720x1280 unchanged. No reconversion.
- MLX IS-Net: lower peak memory on large images, outputs bit-identical: the full-size input upload is freed before the network runs. M1 Pro, `isnet`, float16, 3000x4000 uint8 NumPy input: MLX peak 1188 -> 1051 MiB, process footprint 1.53 -> 1.22-1.24 GB, warm 139-146 -> 138-140 ms (with the one-pass image conversion above); 720x1280 unchanged.
- MLX top-down pose (HRNet, RTMPose, ViTPose, Sapiens2-Pose): faster calls and less memory on large images, outputs bit-identical: uint8 images go to the crop kernels as their 8-bit levels, without a float32 copy of the whole image (other MLX array models convert uint8 images in one pass instead of two). M1 Pro, one person, uint8 NumPy input, 3000x4000 warm (separate processes): `hrnet-w32` 66-67 -> 36 ms, MLX peak 202 -> 99-104 MiB, process footprint 0.71 -> 0.33 GB; `rtmpose-m` 55-56 -> 23-24 ms, 208 -> 105 MiB, 0.8-1.1 -> 0.29 GB; `vitpose-base` 59-60 -> 32 ms, 322 -> 219 MiB, 0.8-1.2 -> 0.42 GB; `sapiens2-pose-0.4b` 1316 -> 1281 ms (one run each), footprint 4.19 -> 3.74 GB. At 720x1280: `hrnet-w32` 22 -> 19-20 ms, `rtmpose-m` 9-12 -> 7 ms, `vitpose-base` 18 -> 16 ms.
- MLX float16: the transformed weights of the Winograd convolutions are rounded once from the exact value; through float32 a few could go to the farther float16 value (11 of 20.8 million in `realplksr-nomoswebphoto-x4`, whose float16 reference test failed on it: p99 error 0.00182 -> 0.00179, bound 0.0018). `efficientvit-sam` converts its weights once again on the first load after the update.
- MLX NMRF: faster first call at a new image size and lower peak memory, outputs bit-identical: the shifted-window masks are copied from their four window types instead of being built from the map. M1 Pro, `nmrf-sceneflow`, float16, 12 new sizes around 480x640 (separate processes, medians): the first call 266 -> 254 ms, its extra over a warm call 28 -> 19 ms (736x1280 in float32: 70 -> 45 ms), MLX peak over the sizes 1416 -> 1328 MB; warm calls unchanged. The first load after the update converts the weights again.
- MLX: faster first call of the Winograd convolutions: the weights of float16 3x3 kernels are transformed in a Metal kernel in place of float64 NumPy, bit for bit the same. M1 Pro, fp16, new processes with warm conversion and shader caches, medians of 7 interleaved: first call `vgg16` 190 -> 92 ms, `raft-stereo-eth3d` 737 -> 666 ms, `codeformer` 421 -> 340 ms; warm calls and MLX peak memory unchanged. `efficientvit-sam` converts its weights once again on the first load after the update.
- MLX Grounding DINO, MM-Grounding-DINO and LLMDet: the input resize runs in the shared Metal kernel instead of one gather per filter tap; outputs bit-identical. M1 Pro, `grounding-dino-tiny` / `mm-grounding-dino-tiny`, 3000x4000 uint8 NumPy input, warm: 350 -> 327-329 ms, MLX peak 1394 -> 700 MiB, process footprint 2.33-2.36 -> 1.75-1.78 GB; 720x1280 312-313 -> 307-310 ms, peak unchanged
- MLX OWLv2: much less memory and faster calls on large images, outputs bit-identical: the processor's Gaussian blur runs as one Metal kernel per pass instead of one slice per filter tap. M1 Pro, `owlv2-b16`, 3000x4000 uint8 NumPy input, warm: 520 -> 356 ms, MLX peak 2265 -> 982 MiB, process footprint 3.18 -> 1.65 GB; 720x1280 291 -> 287 ms. The first load after the update converts the weights again
- MLX RT-DETRv2, D-FINE, DEIM, DETR, Faster / Mask R-CNN and LW-DETR: the input resize (Pillow's bilinear) runs in a Metal kernel, in place of a NumPy loop (DETR, R-CNN, LW-DETR) or one gather per filter tap (the others); outputs are bit for bit the same. M1 Pro, uint8 NumPy input, warm calls, 720x1280 / 3000x4000: `lw-detr-tiny-coco` 52 / 457 -> 23 / 110 ms, `detr-r50-coco` 105 / 493 -> 72 / 116, `faster-rcnn-r50-fpn-3x-coco` 243-250 / 627-632 -> 216 / 258, `mask-rcnn-r50-fpn-3x-coco` 250 / 627-632 -> 222-226 / 258 (process footprint at 3000x4000 0.1-0.3 GB lower in these four), `rtdetrv2-s-coco` 30 / 77 -> 27 / 54 with MLX peak 224 / 862 -> 163 / 191 MiB, `dfine-n-coco` 18 / 62 -> 14 / 36 and 127 / 795 -> 67 / 99 MiB (process footprint at 3000x4000 1.02 -> 0.45 and 0.97 -> 0.34 GB). The first load of an LW-DETR model after the update converts its weights again
- MLX Grounding DINO: less per-size host work (the sine position table is written into one buffer, the weights of the antialiased resize are computed for all pixels of a window length at once); outputs are bit for bit the same. M1 Pro, `grounding-dino-tiny`, 720x1280 and 12 new sizes, extra time of a new size over a repeated one (separate processes, medians): 25-35 -> 5-10 ms; warm calls unchanged (410-431 ms in both). The first load after the update converts the weights again.
- MLX: antialiased bicubic resizes of NumPy arrays (image preprocessing of many classification and feature models, and the ViT position tables built for a new input size) run in the Metal kernel instead of a NumPy loop; outputs are bit for bit the same. M1 Pro, 720x1280 inputs, separate processes, medians over new sizes, warm calls: `siglip2-b16-256` 396 -> 337 ms, `clip-b16-laion2b` 395 -> 335, `pe-spatial-t16-512` 130 -> 68, `convnext_tiny.fb_in1k` 51 -> 10, `dinov2-vits14` 264 -> 208, `eva02_large_patch14_448` 237 -> 202; the first call at a new size loses the same time, and its extra over a warm call fell from 42 to 15 ms (`siglip2-b16-256`) and 39 to 16 (`clip-b16-laion2b`). At those sizes MLX peak is unchanged or lower (`dinov2-vits14` 273 -> 228 MiB; `convnext_tiny` +2 MiB). Large images are filtered in bands: a 3000x4000 image into `convnext_tiny.fb_in1k`, warm 707 -> 88 ms, MLX peak 71 -> 96 MiB, process footprint 622-629 -> 615-618 MB.
- MLX SegFormer: lower peak memory, labels and logits bit-identical. The blocks of the first two encoder stages run in two steps (attention, Mix-FFN). M1 Pro, `segformer-b0-ade20k`, MLX peak of a labels call (separate processes, medians of 15): float32 480x640 131 -> 94-96 MiB, 27.0 -> 26.3-27.0 ms, 1024x2048 208 -> 137-139 MiB, 70.8-71.0 -> 69.9 ms; float16 480x640 73 -> 49-53 MiB, 19.8 -> 19.4-19.7 ms, 1024x2048 122 -> 94-98 MiB, 59.8-60.2 -> 58.6-59.4 ms (interleaved in one process, float16 512x512: 14.91 -> 15.05 ms). B5 checkpoints: equal or slightly lower peak and time. `logits=True` calls keep their peak (the full-resolution logits). No new Metal libraries.
- MLX MonSter, MonSter++ and RT-MonSter++: lower peak memory, outputs bit-identical in the runs below. MonSter / MonSter++ queue the monocular head stage by stage and a mixed update in two parts (float32 from 600k pixels) and wait for the last update before the up-sampling. M1 Pro, `monster-mix-all` (the three variants share the code), MLX peak: float16 480x640 2049 -> 1709-1748 MiB, 1024x1504 3451 -> 2996-3008 MiB; float32 1024x1504 6601 -> 5717-5742 MiB, 480x640 3755 -> 3730 MiB; warm calls within noise or slightly faster (interleaved at 480x640: 1.000-1.002x; 1024x1504 split update against the unsplit one: 0.97x). One size is higher: 736x960, float16 2316 -> 2361 and float32 4459 -> 4549 MiB. `rt-monster-plusplus-mix-all` queues its stages below 600k pixels: float16 480x640 524 -> 366-490 MiB, 134 -> 130 ms, 576x960 886 -> 651-709 MiB, 230 -> 226 ms; float32 480x640 855 -> 575-700 MiB, 166 -> 161 ms, 576x960 1404 -> 966-1164 MiB, 298 -> 287 ms (interleaved medians; the peak depends on how far the queued work has run). Larger inputs are unchanged. No new Metal libraries.
- The MLX conversion cache no longer keeps replaced files: when a load writes a converted file, it deletes the files of the same model, dtype and layout that it replaces (older port code, a lower layout version, a lower model revision, weights the model no longer uses). Files of a higher revision or layout version are kept. If environments with different fastforks versions share one cache, each switch converts again; `FASTFORKS_MLX_CACHE_KEEP=1` keeps all files. `fastforks cache mlx` now also marks files of lower layout versions as stale. Files that are already stale are only deleted when their model converts again, or by `fastforks cache mlx --prune`.
- MLX IGEV++: lower peak memory in float32 and float16 at large inputs, outputs bit-identical. The merged volumes of the medium and large disparity ranges are computed before the hourglasses, and the full volume is dropped after the small range. M1 Pro, `igev-plusplus-sceneflow`, 1024x1504 pair, MLX peak: float32 4838 -> 4336 MB, float16 2883 -> 2615 MB (the update loop now holds it); warm calls unchanged (interleaved medians +0.2 % and +0.7 %). At 480x640 the call peak is unchanged (1980 / 1198 MB, also the update loop). No new Metal libraries.
- OCR, stereo, calibration and multiview no longer import Pillow with the package: array inputs only load it where a model's own resize needs it. M1 Pro, medians of 10 new processes, import time: `ppocrv5-mobile` 0.126 -> 0.117 s, `las2-s` 0.138 -> 0.131 s; to the first result `las2-s` 0.273 -> 0.261 s, `patchmatchnet` 0.282 -> 0.274 s.
- Faster `import fastforks.matching`: reading COLMAP models imports the stereo geometry when a model is read, so the import no longer loads `fastforks.stereo` and Pillow. M1 Pro, `xfeat` on MLX, NumPy outputs, process start to first result, medians of 9 interleaved processes: 312 -> 290 ms.
- Faster first result of a new process on MLX: the first MLX `load` starts the Metal device on a background thread, so most of the first evaluation's one-off 38 ms overlaps the load. M1 Pro, NumPy outputs, warm conversion and shader caches, process start to first result, medians of 9 interleaved processes: `depth-anything-v2-s` 341 -> 308 ms, `rtdetrv2-s-coco` 323 -> 309, `yolox-s` 319 -> 297, `segformer-b0-ade20k` 312 -> 276, `u2netp` 296 -> 274, `dinov2-vits14` 321 -> 288, `rtmpose-t-halpe26` 302 -> 285, `span-x4` 303 -> 286, `xfeat` 338 -> 322. Warm time and MLX peak are unchanged, the process footprint is 1-2 MB higher (`span-x4`). A process that loads and exits without calling the model now waits for that thread: `span-x4` 205 -> 253 ms. The thread is not a daemon, a `fork` waits for it, and it needs MLX 0.31 or newer (older releases are left as before).
- Slightly faster start of a new process: `load` parses only the card file that declares the model id (default tags and unknown ids still parse every card of the task), and `urllib.request` and Pillow are imported only for downloads, URL inputs, files and PIL inputs. M1 Pro, MLX, NumPy outputs, process start to first result, medians of 7: 11-24 ms less for eight small models (`depth-anything-v2-s` 325 -> 314 ms, `rtdetrv2-s-coco` 324 -> 300, `yolox-s` 312 -> 291, `rtmpose-t-halpe26` 284 -> 267); `xfeat` is unchanged (the matching package imports Pillow). With torch outputs the difference is within noise.
- MLX IGEV-Stereo and GREAT-IGEV: lower peak memory, outputs bit-identical. The context encoder runs before the volume and lookups exist, and the update runs as several compiled parts queued one behind the other instead of one. M1 Pro, 1024x1504 pair, MLX peak: `igev-stereo-sceneflow` float32 3851 -> 3142 MB and float16 2114 -> 1616 MB (process footprint 4.63 -> 3.70 and 2.90 -> 2.37 GB; 544x960: 2528 -> 1959 and 1370 -> 987 MB); `great-igev-sceneflow` float32 3859 -> 3224-3301 MB and float16 2118 -> 1648-1671 MB (544x960: 2535 -> 2294 and 1374 -> 1155 MB; one case is higher, 480x640 float32: 1671 -> 1720 MB). Warm calls are within the run-to-run spread (means 0 to +0.8 % IGEV-Stereo, +0.1 to +0.5 % GREAT-IGEV), first calls at new sizes unchanged, and no new Metal libraries. IGEV++, Selective-IGEV and MoCha-Stereo are not changed.
- MLX nnU-Net (TotalSegmentator; M1 Pro 16 GB, float16): lower peak memory and faster warm calls, labels bit-identical in the runs below. The banded 3x3x3 convolutions submit their bands as they go instead of keeping all of them in one evaluation: `totalsegmentator-total-3mm` (200x200x200 noise at 1.5 mm) 523 -> 467 ms, MLX peak 2158 -> 1613 MB, process footprint 2.74 -> 1.89 GB; `totalsegmentator-total` (96x128x128 CT) 2.60 -> 2.23 s, 3342 -> 1914 MB, 5.80 -> 4.23 GB (float32 does not use these convolutions).
- MLX TotalSegmentator 3: each window's logits are weighted and added to the running sums in one fused kernel. Together with the change above: `totalsegmentator-v3-total-3mm` (96x128x128 CT) 514 -> 380 ms, MLX peak 2225 -> 1185 MB, footprint 2.74 -> 1.96 GB; `totalsegmentator-v3-total-small-3mm` (200x200x200 noise) 485 -> 391 ms, 2569 -> 1327 MB, 3.15 -> 2.25 GB. Float32: 607 -> 576 and 490 -> 448 ms, MLX peak unchanged and 2375 -> 1876 MB. One cost: the fused kernel is a new Metal library, so a process that finds it missing from the system's shader cache has a slower first call (`v3-total-small-3mm`, float16, CT input: 0.62 s against 0.46-0.48 s before; with the library cached 0.36 s).
- MLX SeedVR2 with `stream=True` is faster in float16 (the default there): the casts of the streamed blocks run on their own GPU queue, so the transformer blocks compute while the next block is read instead of after it. M1 Pro 16 GB, `seedvr2-3b`, 64x64 input, weights on an external disk (0.83 GB/s), file pages invalidated before each call, new process: first call 6.4 / 5.7 -> 5.0 / 5.0 s, later calls 5.3 -> 4.96 s, which is the disk time of the streamed blocks (bfloat16: 4.94 s, unchanged). Outputs are bit-identical; MLX peak 3.42 -> 3.41 GiB. When the streamed blocks are not in the page cache, a call still takes as long as reading them (3.7 GiB here), and the first call of a new process reads them for the first time. With the reads served by the page cache (timing run in which the 19 streamed blocks reread the bytes of two of them, so that they stay cached): warm calls 0.71 -> 0.51 s, first call 1.78 / 2.43 -> 1.66 / 1.67 s. 7B not measured.
- Fixed: MLX RF-DETR (detection, Seg, keypoint) computes the patch embedding in float32 in float16 too. The hand-written port folds the ImageNet normalization into it, which in float16 put the backbone's features further from float32 than needed (relative error of the first feature level 0.0020-0.0022 -> 0.0010-0.0011, the last 0.0025-0.0027 -> 0.0019-0.0021, seg-n to 2xl, 40 images) and failed the float16 box goldens of `rf-detr-seg-s-coco` and `rf-detr-seg-2xl-coco` (mean box error 0.33 -> 0.14 and 0.55 -> 0.18 px; bounds 0.24 and 0.51). RF-DETR's float16 boxes stay sensitive: over the 40 images the mean box difference to float32 improved only from 0.33 to 0.30 px on average of the six Seg variants (some got worse), within the spread. M1 Pro, float16: warm calls 23.9 ms (seg-n) and 17.9 -> 18.0 ms (n) about unchanged, seg-2xl 132.4-132.9 -> 132.9-133.3 ms; MLX peak 0.8 MB higher for seg-n (115.2 -> 116.0 MB) and 3.5 MB for seg-2xl (378.4 -> 381.9 MB). Float32 outputs are bit-identical (seg-n, seg-2xl). The first load after the update converts the weights again.
- MLX Marigold (depth and normals), Lotus, DepthFM and StableNormal start much faster when the system's Metal shader cache misses: the SD2 networks' group norms pass the channels per group and epsilon to their compiled kernels at run time, so the channel widths share Metal libraries (M1 Pro, float16, `long_side=256`, never-built first call: `marigold-depth-v1-1` 41 -> 21 libraries, 8.1 -> 3.7 s; `marigold-normals-lcm-v0-1` 41 -> 21, 7.8 -> 3.4 s; `lotus-normal-d-v1-1` 43 -> 23, 8.0 -> 3.5 s; `depthfm-v1` 41 -> 21, 8.3 -> 4.0 s; `stablenormal-turbo` 42 -> 22, 8.1 -> 3.9 s). Outputs are bit-identical (float16: those five; float32: `marigold-depth-v1-1`, `lotus-normal-d-v1-1`), warm time and MLX peak unchanged. The first load after the update converts these weights to the MLX cache again (`fastforks cache mlx` lists and prunes the old files).
- The `video` methods (video depth, video features, video segmentation) and `match_pairs` return torch tensors from MLX models by default, like a call, instead of NumPy arrays; every `video` method and `match_pairs` follow `fastforks.set_outputs("numpy")` on other backends too.
- MLX MatAnyone runs without importing torch on a warm conversion cache and computes on NumPy arrays (`video` and image calls; torch outputs stay the default). M1 Pro, NumPy outputs, new process, to the first result: a 6-frame 100x150 video 1.05-1.08 -> 0.47 s, one image 0.99 -> 0.40 s, a 12-frame 432x768 video 2.31 -> 1.75 s in float16 and 2.66 -> 2.07 s in float32. Warm calls and MLX peak (432x768: 334 / 603 MiB) are unchanged; the alpha is bit for bit as before. `example_inputs` of the MLX ViTMatte model no longer fails.
- MLX MapAnything runs without importing torch on a warm conversion cache and computes on NumPy arrays. M1 Pro, `mapanything-apache`, 4 views of 120x160, NumPy outputs, new process, to the first result: 4.6-5.0 -> 3.4 s in float16 with the files cached (7.1 -> 6.2 s when they are read from disk again) and 10.4-10.9 -> 8.5-9.8 s in float32. First and warm calls (2.95 s float16, 3.6 s float32) and MLX peak (3720 / 6116 MiB) are unchanged; all outputs are bit for bit as before.
- MLX TripoSR runs without importing torch on a warm conversion cache and computes on NumPy arrays, including the marching cubes (now on the GPU and NumPy, `stereo.geometry.mesh_mlx`). M1 Pro, one object view, `resolution=256`, NumPy outputs, process start to first result: 2.44-2.45 -> 1.82-1.83 s in float16 and 2.90-2.91 -> 2.27 s in float32; warm calls 1.47 -> 1.45-1.46 s and 1.86-1.87 -> 1.83-1.85 s, MLX peak 3 MiB higher (1272 / 2223 MiB). Triplane, vertices, faces and colours are bit for bit as before. A `Mesh` of NumPy outputs holds NumPy arrays; its `smooth` and `remove_islands` use torch.
- MLX AnySplat runs without importing torch on a warm conversion cache and computes on NumPy arrays. M1 Pro, `anysplat`, 4 views at `long_side=224` (the golden input), voxel size 0.002, NumPy outputs, new process: import, load and first call 5.3-5.4 -> 4.3-4.6 s in float32 and 1.74-1.89 -> 1.08-1.11 s in float16 with the files cached (the first float16 run after a float32 one: 4.6-4.7 -> 3.9 s). The unprojection, voxel fusion and Gaussian decode run in Metal kernels and MLX's sort, so warm calls got faster (float32 0.755-0.762 -> 0.687-0.693 s, float16 0.652-0.665 -> 0.593-0.599 s; 4 views at `long_side=448`, voxel 0.02: float32 3.00 -> 2.85 s, float16 2.50 -> 2.33 s). Without voxel fusion warm time is about unchanged (float32 0.675-0.692 -> 0.680-0.697 s, float16 0.579-0.581 -> 0.587-0.588 s); MLX peak unchanged (5448 / 3069 MiB). Depth, confidence and camera poses are bit for bit as before; focal lengths can differ by one float32 step (NumPy's `tan`, up to 1.2e-4 px) and world points and means by up to 1.8e-7. With voxel fusion the other Gaussian fields differ by up to 2.4e-7 in float32; in float16 a changed focal length moves 2 of 150528 points into another voxel, changing 4 of 53065 Gaussians (harmonics up to 0.062, rotations and opacities up to 0.0041).
- MLX ReSplat runs without importing torch on a warm conversion cache and computes on NumPy arrays (the first load after the update converts the weights again). M1 Pro, 4 views of 120x160, NumPy outputs, new process: import, load and first call 1.3-1.5 -> 0.82-0.88 s (`resplat-small-dl3dv`) and 2.1-2.7 -> 1.57-1.88 s in float32 (`resplat-base-re10k`; float16 2.1-2.9 -> 1.65-2.31 s). First and warm calls are within the run-to-run spread (small warm float32 0.42 -> 0.43 s), the MLX peak is unchanged or up to about 100 MiB lower, and all outputs are bit-identical in float16 and float32.
- MLX DepthSplat runs without importing torch on a warm conversion cache and computes on NumPy arrays. M1 Pro, `depthsplat-small-re10k`, 4 views of 120x160, NumPy outputs, new process: import, load and first call 1.06-1.13 -> 0.57-0.70 s; first call (0.44 s float32, 0.37-0.38 s float16), warm calls (0.32 / 0.24 s) and MLX peak (811 / 477 MiB) unchanged. Gaussian scales differ from before by at most one float32 step in about 11 % of values (at most 1.2e-7; NumPy's softplus against torch's), in float16 a few harmonics by at most 6e-20; everything else is bit-identical.
- MLX MVSplat runs without importing torch on a warm conversion cache and computes on NumPy arrays (the first load after the update converts the weights again). M1 Pro, `mvsplat-re10k`, 4 views of 120x160, NumPy outputs, new process: import, load and first call 1.0-1.2 -> 0.57-0.69 s; warm calls 0.37 s (float32) and 0.26 s (float16) and MLX peak (883 / 452 MiB) unchanged; the first call is 0.01-0.02 s slower. Depth, confidence and Gaussians are bit-identical in float32; in float16 a few harmonics differ by at most 1.5e-11. `Gaussians.save` of NumPy results writes the opacity logits and log scales with NumPy, which differ from torch's by one float32 step in about 0.01 % of the PLY's values.
- MLX LAS2: the activations' leaky slopes are traced inputs, so layers share compiled kernels (las2-s: 36 -> 33 libraries; never-built first call, float16, M1 Pro: 4.9 -> 4.2-4.3 s; outputs bit-identical in float16 and float32, warm time and MLX peak unchanged).
- MLX AANet: size-1 biases, the deformable mask's factor, strides and the upsampling and downscaling factors are traced inputs, so levels share compiled kernels (38 -> 33 libraries; never-built first call, float16, M1 Pro: 6.8-6.9 -> 5.7 s; outputs bit-identical in float16 and float32, warm time unchanged, MLX peak at most 0.3 MiB higher).
- MLX NMRF-Stereo and BridgeDepth: fixed scales (Fourier embedding norms, disparity upsampling, attention scales) are traced inputs and the pooling and correlation means share one kernel (NMRF 43 -> 35 libraries, never-built first call, float16, M1 Pro: 9.0 -> 7.3 s; BridgeDepth 54 -> 47, 10.9 -> 9.2 s; outputs bit-identical, warm time and peak unchanged).
- MLX Monster, Monster++ and RT-Monster++: the disparity heads' size-1 biases and RT-Monster++'s per-stage bin counts, volume depths and upsampling factors are traced inputs (Monster and Monster++ 51 -> 46 libraries including the shared lookup, never-built first call, float16, M1 Pro: 9.2 -> 8.1 s; RT-Monster++ 73 -> 66, 13.5 -> 12.2 s; outputs bit-identical, warm time and peak unchanged).
- MLX IGEV family: the lookup's per-level scales are traced inputs, so all pyramid levels share one kernel (IGEV-Stereo 37 -> 34 libraries, never-built first call, float16, M1 Pro: 5.6 -> 4.9 s; IGEV++ 41 -> 38, 6.4 -> 5.7 s; GREAT-IGEV 64 -> 61, 7.6 -> 7.0 s; DEFOM-Stereo's lookup 51 -> 50, within the timing noise). Outputs bit-identical, warm time and peak unchanged.
- MLX PiDiNet: the four heads' size-1 reduce biases are traced inputs, so the heads share their compiled kernels (17 -> 14 libraries; a first call with never-built kernels, float16, M1 Pro: 3.0 -> 2.3 s; outputs bit-identical, warm time and peak unchanged).
- MLX CFNet: the cascade stages share their search range kernels (shared fused libraries 46 to 42). Never-built first call, float16, M1 Pro: 9.2-9.4 to 8.2-8.4 s. Outputs bit-identical in float16 and float32; warm time and MLX peak unchanged.
- MLX EMA-VFI: the flow scales share their downsampling kernels (shared fused libraries 28 to 24). Never-built first call, float16, M1 Pro: 4.7 to 3.8-3.9 s. Outputs bit-identical in float16 and float32; warm time unchanged, MLX peak 2 MiB higher (float16 555 to 557 MiB, float32 999 to 1001 MiB).
- MLX PSMNet: the pyramid pooling cell sizes share one mean kernel (shared fused libraries 26 to 22). Never-built first call, float16, M1 Pro: 4.1-4.2 to 3.2-3.3 s. Outputs bit-identical in float16 and float32; warm time and MLX peak unchanged.
- MLX RAFT-Stereo and DLNR: the correlation pyramid levels share the lookup coordinate kernel (shared fused libraries 38 to 35 and 33 to 30). Never-built first call, float16, M1 Pro: RAFT-Stereo 6.4-6.5 to 5.7-5.8 s, DLNR 4.2-4.3 to 3.5-3.6 s. Outputs bit-identical in float16 and float32; warm time and MLX peak unchanged.
- MLX Cas-GwcNet: the pyramid pooling cells, the stage scales and the min / max pooling share their compiled kernels (cas-gwcnet-c: shared fused libraries 48 to 42). Never-built first call, float16, M1 Pro: 9.7-9.8 to 8.2 s. Outputs bit-identical in float16 and float32 (also above 1 MP, stage by stage); warm time and MLX peak unchanged.
- MLX S2M2: the five neighbours of the disparity mode are taken with one index array, not one integer offset each (shared fused libraries: 63 to 59). Never-built first call, float16, M1 Pro: 14.9-15.1 to 13.7-14.2 s (every library forced new). Outputs bit-identical in float16 and float32; warm time and MLX peak unchanged.
- MLX ConvNeXt V2, FocalNet, SHViT and EfficientFormer: stage widths and map sizes share their compiled mean and border-count kernels (shared fused libraries: 14 to 11, 11 to 8, 17 to 13, 14 to 12). Never-built first call, float16, M1 Pro: ConvNeXt V2 base 2.16-2.22 to 1.35-1.42 s, FocalNet tiny 2.21-2.26 to 1.36-1.37 s, SHViT-S1 3.31-3.32 to 2.29-2.44 s, EfficientFormer-L1 3.33-3.39 to 2.83-2.84 s. Outputs bit-identical in float16 and float32; warm time and MLX peak unchanged.
- MLX BEN2: instance norm and pooling means take their 1/count factor as an array, so the map sizes share kernels: 45 -> 34 Metal libraries and a first-ever call (M1 Pro, fp16, never-built kernels, two runs each) of 7.68/7.75 -> 5.01/4.98 s. Outputs bit-identical (fp16 and fp32), warm time and MLX peak memory unchanged.
- MLX CodeFormer: the group norm means no longer write their 1/count factor into the kernel source, so the channel widths share kernels: 47 -> 40 Metal libraries and a first-ever call (M1 Pro, fp16, never-built kernels, two runs each) of 9.36/9.21 -> 7.47/7.33 s. Output bit-identical (fp16 and fp32), warm time and MLX peak memory unchanged.
- MLX DRCT: the attention scale is a kernel input, so the layers' growing widths share one kernel: 21 -> 17 Metal libraries and a first-ever call (M1 Pro, drct-x4 fp16, never-built kernels, two runs each) of 4.75/4.73 -> 3.72/3.57 s. Outputs bit-identical (drct-x4, swinir-m-x4-real, hat-s-x4; fp16 and fp32), warm time and MLX peak memory unchanged.
- MLX U2Net (u2netp): the one-channel side convolutions take their bias as a kernel input instead of a constant in the source: 13 -> 8 Metal libraries and a first-ever call (M1 Pro, fp16, never-built kernels, two runs each) of 2.73/2.70 -> 1.41/1.42 s. Outputs bit-identical (u2netp and IS-Net, fp16 and fp32), warm time and MLX peak memory unchanged.
- MLX HED: the projections' scaled bias is computed before the trace, not as a constant kernel per block: 9 -> 4 Metal libraries and a first-ever call (M1 Pro, fp16, never-built kernels, two runs each) of 2.30/2.26 -> 1.01/1.01 s. Outputs bit-identical (fp16 and fp32), warm time and MLX peak memory unchanged.
- MLX MVSplat: the group norm means of the cost volume no longer write their 1/count factor into the kernel source, so the channel widths share kernels: 27 -> 22 Metal libraries and a first-ever call (M1 Pro, fp16, never-built kernels, two runs each) of 5.66/5.68 -> 4.16/4.30 s. Outputs bit-identical (fp16 and fp32), warm time and MLX peak memory unchanged.
- MLX LocoTrack starts slightly faster when the system's Metal shader cache misses: its group norm's mean factor is an array (M1 Pro, `locotrack-s`, float16, never-built first call: 36 -> 34 Metal libraries, 7.6-7.8 -> 6.9-7.4 s; outputs bit-identical, warm time and peak memory unchanged).
- MLX RTMDet, RTMPose and RTMW start faster when the system's Metal shader cache misses: the channel attention's mean factor, RTMPose's ScaleNorm constants and the bias of one-channel 1 x 1 convs are runtime inputs of their compiled kernels (M1 Pro, float16, never-built first call: `rtmdet-nano-person` 26 -> 20 Metal libraries, 4.0 -> 2.5 s; `rtmpose-t` 26 -> 22, 4.9 -> 3.9 s; outputs bit-identical, warm time and peak memory unchanged).
- MLX CoTracker3 starts much faster when the system's Metal shader cache misses: the correlation lookup passes each level's map size to its compiled kernel as arrays (M1 Pro, `cotracker3-online`, float16, never-built first call: 34 -> 21 Metal libraries, 8.3 -> 4.7-5.0 s; outputs bit-identical, warm time and peak memory unchanged).
- MLX AllTracker starts faster when the system's Metal shader cache misses: the encoder's instance norms pass their mean factor as an array, so the levels share compiled Metal libraries (M1 Pro, `alltracker-tiny`, float16, never-built first call: 35 -> 27 libraries, 9.0-9.5 -> 7.2-7.5 s; outputs bit-identical, warm time and peak memory unchanged).
- MLX FlowSeek in float16 stalls much less at the first image size of a process whose feature maps are large enough for MLX's Winograd convolutions (M1 Pro, `flowseek-t`, 384x512 then 720x960, system shader cache missed: extra time of that call over a repeated one about 0.6 to 0.9 s, now under 0.05 s): the float32 casts around those convolutions no longer fuse into new Metal kernels. Outputs are bit for bit unchanged; the price is warm calls up to about 2 % slower and a higher MLX peak on large inputs (720x960: +2 %, 1.43 to 1.46 GB; 1080x1440: +7 %, 2.71 to 2.91 GB).
- MLX `gwcnet-*`, `psmnet-*`, `cfnet-*` and `inspyrenet*` start much faster when the system's Metal shader cache misses: per-disparity masks of the concatenation volume and InSPyReNet's attention gains and thresholds are no longer written into the compiled kernels' source, so they share Metal libraries (M1 Pro, 384x640 input, float16, first call with never-built kernels: `gwcnet-gc-sceneflow` about 11 to 0.6 s, `inspyrenet` 6.6 to 1.7 s; float32 first call of `psmnet-sceneflow` 6.8 to 0.9 s). Outputs are bit for bit unchanged on test pairs, warm time and peak memory the same or lower.
- MLX BiRefNet ports start faster when the system's Metal shader cache misses: the deformable ASPP's size ratios and pooling mean no longer give each decoder level its own compiled Metal library (M1 Pro, `birefnet-lite` float16, first call with never-built kernels: about 2.7 to 1.4 s). Outputs are bit for bit unchanged on a test image in float16 and float32, warm time and peak memory the same.
- MLX HGNetV2 classifiers with learnable affine blocks (`hgnetv2_b0` to `b3`) start much faster when the system's Metal shader cache misses: the blocks' scales and shifts are runtime inputs of the compiled kernels, so they share Metal libraries instead of building one each (M1 Pro, float16, first call of a fresh process with never-built kernels, PyTorch already imported: `hgnetv2_b0` about 7.3 to 0.85 s, `b2` 9.8 to 0.85 s); warm time and peak memory unchanged, logits bit for bit.
- MLX: `patchmatchnet` and `mvsanywhere` run without PyTorch from a warm conversion cache with NumPy outputs (`fastforks.set_outputs("numpy")`), so a cold start no longer pays for importing it (M1 Pro, fresh process, 4 views of 240x320, to the first result: `patchmatchnet` about 0.8 to 0.28 s, `mvsanywhere` 1.25 to 0.75 s). Outputs are bit for bit unchanged, warm time and MLX peak memory the same; conversion caches are not written again. The `InputError` detail for non-numeric or ragged camera inputs is worded differently.
- MLX MVSplat stalls less on a view count it has not seen: above two views the plane-sweep kernel takes the count at run time instead of compiling a new one per count (M1 Pro, shader cache missed: 60 to 80 ms on the first call with a new count, now 0 after the first); outputs are bit for bit unchanged, warm speed and peak memory as before.
- MLX MVSAnywhere stalls less on a number of source views it has not seen: the cost-volume kernel takes the count at run time (one pipeline for 2 to 8 sources, then one per power of two; one source as before) instead of compiling a new one for every count (M1 Pro, shader cache missed: about 0.1 s on the first call with a new count, now 0 within a group); outputs are bit for bit unchanged, warm speed and peak memory as before.
- MLX ports with a DINOv2 backbone stall less on image sizes they have not seen: the bicubic resize of the position table runs in the Metal kernel instead of NumPy, with torch's numbers (M1 Pro, `moge-2-vitl-normal`: extra time of a new size over a repeated one about 55 ms, now about 10 ms); warm speed, peak memory and outputs are unchanged.
- MLX OneFormer and Mask2Former stall less on image sizes they have not seen: the sine position tables are built from their row and column halves (M1 Pro, `oneformer-swinl-ade20k`: building them 40 to 80 ms on a new network input size, now under 15 ms); outputs are bit for bit unchanged, warm speed and peak memory the same. Their conversion caches are written once more.
- MLX LaMa stalls much less on image sizes it has not seen and needs less memory: its Fourier units run as matrix products, because MLX compiles its FFT pipelines for every new length, and the output convolution is evaluated after the upsampling (M1 Pro, `big-lama`, extra time of a new size over a repeated one: images around 350 to 900 px a side, median about 170 to 250 ms, now 10 to 25 ms; 256x256 up to 0.6 s with the system's shader cache missed, now under 20 ms; 2104x2104 0.1 to 0.3 s, now 20 ms). Peak memory is 10 to 17 % lower from about 250 px a side up (float16, 2048x2048: 5.0 to 4.2 GB), no higher below. Warm calls are at most 1.5 % slower and up to 11 % faster. Outputs move by rounding (against the same images through MLX's FFT: float32 at most about 4e-5; float16 mean up to 2e-4, single pixels up to about 0.055 of the 0 to 1 range, which is the size of float16's own error against float32). Images above about 2300 px high, 3840 px wide or 4.7 megapixels still use MLX's FFT, with bit for bit the same output.
- MLX: the point / box / mask prompts of SAM 2.1 and EdgeTAM run without PyTorch from a warm conversion cache with NumPy outputs (`fastforks.set_outputs("numpy")`; M1 Pro, fresh process to the first mask: `sam2.1-hiera-tiny` about 1.5 to 0.8 s, `edgetam` 1.26 to 0.65 s, `sam2.1-hiera-base-plus` 2.0 to 1.1 s, `sam2.1-hiera-large` in float16 3.0 to 2.0 s). Image embeddings are then NumPy arrays; torch-saved `ImageEmbeddings` and tensor prompts still work. Outputs, video included, are bit for bit unchanged, warm time within about 5 ms (images far above 1080p pay more for the antialiased input resize, now run on MLX: about 10 ms at 3000x4000). `video` still imports PyTorch. With NumPy outputs the `InputError` wording for string or complex prompts differs.
- MLX: the point / box / mask prompts of SAM, SAM-HQ, MobileSAM and EfficientViT-SAM run without PyTorch from a warm conversion cache with NumPy outputs (`fastforks.set_outputs("numpy")`; M1 Pro, fresh process to the first mask: `sam-vit-b` about 1.7 to 1.05 s in float32, `mobile-sam` 1.2 to 0.65 s, `efficientvit-sam-xl0` 1.9 to 0.8 s). Image embeddings are then NumPy arrays; torch-saved `ImageEmbeddings` and tensor prompts still work. Outputs are bit for bit unchanged, warm time about the same (MLX peak memory of `mobile-sam` float32 +20 MB: the encoder input is now counted). With NumPy outputs the `InputError` wording for string or complex prompts differs.
- MLX: `insid3-vitl16` runs without PyTorch from a warm conversion cache with NumPy outputs (`fastforks.set_outputs("numpy")`); matching and clustering are NumPy (M1 Pro, fresh process to the first mask: about 4.6 to 4.2 s in float32, 3.6 to 2.8 s in float16). Outputs are bit for bit unchanged (except possible single ulps when the whole target falls into one cluster), warm time and MLX peak memory about the same.
- MLX: `clipseg` runs without PyTorch from a warm conversion cache with NumPy outputs (`fastforks.set_outputs("numpy")`), so a cold start no longer pays for importing it (M1 Pro, fresh process to the first mask: about 1.1 to 0.55 s in float32 and float16). Outputs are bit for bit unchanged (the input resize is PyTorch's antialiased uint8 one, now a Metal kernel), warm time and MLX peak memory about the same.
- MLX: MEMFOF and MegaFlow stall less at the first image size whose feature maps are large enough for MLX's Winograd convolutions after a smaller one (float16, M1 Pro, shader cache missed; extra time of that call over a repeated one: `memfof` 0.18 to 0.1 s at about 1090x1200, `memfof-kitti` 0.5 to 0.06 s at about 560x640, `megaflow` 1.0 to 0.05 s at about 340x450): the float32 casts around those convolutions no longer fuse into new Metal kernels. Outputs are bit for bit unchanged, warm time about the same; MLX peak memory moves by -200 to +100 MiB with the size.
- MLX `totalsegmentator-v3-total-single` could not be loaded (`WeightsError: ... no entry 'network_weights'`): the hand-written U-Net now reads nnU-Net's safetensors checkpoint as the PyTorch path does (M1 Pro, float16, 96x128x128 CT: 2.5 s warm, 7.6 GB MLX peak, 99.98% of voxels as on MPS).
- MLX `foundationstereo-vit-l` in float16 (the default) returned an all-NaN disparity on large pairs (768x1152 and 1024x1536): the two convolutions that take the unnormalised ViT features overflowed in MLX's float16 Winograd convolution. They run in float32 now, saturated to the float16 range (M1 Pro 768x1152: mean difference from the float32 run 0.001 px, max 0.005 px; warm time at 1024x1536 20.6 -> 21.3 s, within run-to-run noise, peak memory unchanged at 4.38 GB; golden size unchanged).
- MLX `monster-plusplus-mix-all` (and the MonSter context convolutions) and `defom-stereo-vitl-sceneflow` in float16 (the default) returned an all-NaN disparity on large pairs (1024x1536; MonSter++ also on a white pair): MLX's float16 Winograd convolution overflows in the context encoder. Those convolutions run in float32 now, saturated to the float16 range (M1 Pro 1024x1536: mean difference from the float32 run 0.002 px DEFOM, 0.004 px MonSter++; warm time 8.31 -> 8.30 s and 9.50 -> 9.45 s, peak memory unchanged at 5.25 and 3.85 GB).
- MLX: the shared graph executor's `torch.var` / `torch.std` form without a correction mode accumulates float16 in float32 (MLX's float16 sum of squares is inf past 65504; a 300x300 map of +-4 gave NaN). No shipped model was seen to reach it in float16.
- MLX PP-OCRv5 mobile in float16 (the default) found no text on larger images: the squeeze-excitation means overflowed
  float16 and the detector map became NaN. They are summed in float32 now (the table page at 1.5x to 8x: 0 -> 12-13
  lines, the counts MPS finds).
- MLX PP-OCRv5 mobile: the learnable affine scales and biases are runtime inputs of the compiled kernels, so the blocks share Metal libraries (first call with detector and recogniser: 62 -> 33 libraries, 10.9 -> 4.3 s when the shader cache misses; M1 Pro; warm time, peak memory and outputs unchanged).
- MLX DEFOM-Stereo: the scale lookups' factors are runtime inputs too (57 -> 50 libraries, 13.1 -> 11.3 s of library compilation on a shader cache miss; warm time and outputs unchanged).
- MLX: DEFOM-Stereo stalls less at the first image size whose feature maps need a second partial sum in its instance norms (M1 Pro, `defom-stereo-vitl-sceneflow` 384x512 then 512x640: extra time of that call over a repeated one about 0.55 s to 0.025 s); outputs are bit for bit unchanged, warm speed and peak memory the same.
- MLX: NeuFlow v2 and MemFlow stall less at the first image size of a process that is large enough for MLX's Winograd convolutions after a smaller one (float16, M1 Pro, 384x512 then 512x640: extra time of that call over a repeated one `neuflow-v2-sintel` up to about 0.7 s to 0.01 s, `memflow-kitti` about 0.5 s to 0.02 s); outputs are bit for bit unchanged, warm speed and peak memory the same.
- MLX: the filter weights of antialiased resizes are computed about 50 times faster on an image size not seen before (M1 Pro, `romav2` in its default `kernels` mode: extra time of a new size over a repeated one 0.09 to 0.15 s, now at most about 0.01 s; the other models that downscale their input this way gain up to some tens of ms); outputs are bit for bit unchanged, warm speed and peak memory the same.
- MLX: OMNI-DC stalls less on an image size it has not seen: its position table is resized over the two taps only instead of through a dense matrix (M1 Pro, `omni-dc`, together with the faster bicubic resize: extra time of a new size over a repeated one about 0.15 s to 0.045 s); outputs are bit for bit unchanged, warm speed and peak memory the same.
- MLX: the position tables of the DINOv2 and DINOv3-style depth, stereo and matching models are resized faster on an image size they have not seen (M1 Pro, extra time of a new size over a repeated one: `lingbot-depth` about 0.15 s to 0.065 s, `unik3d-vitl` 0.12 s to 0.045 s, `bridgedepth-sf` 0.07 to 0.12 s to about 0.05 s); outputs are bit for bit unchanged, warm speed and peak memory the same.
- MLX: DAT, HAT and the other Swin super-resolution models build the masks of their shifted windows much faster on a new image size (M1 Pro, inputs around 450 to 550 x 600 to 780: extra time of a new size over a repeated one, `dat-light-x4` 240 to 470 ms to at most 70 ms, `hat-s-x4` 135 to 200 ms to 25 to 55 ms); outputs are bit for bit unchanged, warm speed and peak memory the same.
- MLX: CREStereo's portable mode no longer builds its correlation kernels again on image sizes it has not seen (M1 Pro, `crestereo-eth3d` in `mode="portable"`: a new size cost 2.3 to 3.7 s over a repeated one, now about 0.02 s); outputs, warm speed and peak memory are unchanged.
- MLX: `vggt`, `vggt-omega`, `pi3` and `lingbot-map` run without PyTorch from a warm conversion cache with NumPy outputs (`fastforks.set_outputs("numpy")`; camera inputs, `example_inputs` and fusion, video and object helpers still use it), so a cold start no longer pays for importing it (M1 Pro, float16, two 480x640 views, fresh process to first result: vggt-1b 2.55 to 2.03 s, vggt-omega-1b-512 2.25 to 1.77 s, pi3 2.58 to 2.09 s, lingbot-map 2.44 to 1.93 s; with the default torch outputs the total is unchanged). The depth, point, confidence and pose maps are bit for bit the same; `intrinsics` can differ in the last place (up to 1.2e-4 px, NumPy's `tan`) and with it what is derived from them, and Pi3's `confidence` by 6e-8. The conversion cache of `vggt`, `pi3` and `lingbot-map` converts once more.
- MLX: the shared antialiased bicubic resize now matches PyTorch bit for bit on all sizes (before, single filter weights could differ by one rounding on some, e.g. 97 to 40 pixels, so ports that use it may move by about 1e-6 towards the PyTorch values).
- MLX: `edgetam` loads without importing timm and torchvision from a warm conversion cache (M1 Pro, cold start to the first mask: 1.5 to 0.82 s), and `mobile-sam` starts about 0.1 s faster (0.92 to 0.82 s): the SAM and SAM 2 heads now replay from the stored network structure instead of rebuilding the PyTorch network (their conversion caches are written once more). Outputs are bit for bit unchanged.
- MLX: the CLIP and SigLIP 2 image-text models (`clip-*-openai-text`, `siglip2-*-text`) no longer import PyTorch on a warm conversion cache with NumPy outputs (M1 Pro, cold start to the first `encode_text`: `clip-b32-openai-text` 0.80 to 0.30 s, `siglip2-b16-256-text` 1.28 to 0.79 s); `encode_text`, `zero_shot`, `search`, `retrieval.top_k` and `retrieval.pairs` take and give NumPy arrays there (before, `encode_text` returned tensors even with NumPy outputs). Descriptors and torch outputs are bit for bit unchanged; NumPy `zero_shot` / `top_k` scores differ from the torch ones by at most about 1e-6.
- MLX: Winograd convolution models load and warm up faster: their transformed weights are computed 3 to 8 times faster (M1 Pro: `raft-stereo` first result about 0.23 s earlier, `cas-gwcnet-gc-sceneflow` 0.1 to 0.3 s); float16 outputs of the three stereo models compared are bit for bit the same (in float32 about 0.6 % of the F(4,3) weights differ by one unit in the last place, now correctly rounded).
- MLX: `gem-x-body` loads faster (M1 Pro, warm file cache: load 1.4 to 0.43 s, cold start to the first result 1.8 to 0.8 s): the body model's joint regressor is solved once and read from the conversion cache.
- MLX: loading `uvdoc` from a warm conversion cache no longer imports PyTorch (M1 Pro cold start to the first result 0.73 to 0.25 s, NumPy outputs); the cache converts once more. Outputs are bit for bit unchanged.
- `import fastforks` is about 10 ms faster (M1 Pro: 87 to 77 ms): the download opener, which loads the system certificates, is built on the first download.
- MLX: `video()` of the video encoders (V-JEPA 2) works again; it failed with an `AttributeError` on the NumPy batch (a list of frames and a `[T, ...]` batch alike).
- MLX: Video Depth Anything no longer builds the kernels of its temporal group norms again on image sizes it has not seen (M1 Pro, `video-depth-anything-s` 1.6 to 2 s to about 0.07 s); outputs are bit for bit the same.
- MLX: ZipDepth no longer builds kernels again for the element counts of its pooled means on image sizes it has not seen (M1 Pro, `zipdepth-base-npu` up to about 0.5 s to a few ms); outputs are bit for bit the same.
- MLX: SegNeXt no longer builds kernels again for its head's group norms on image sizes it has not seen (M1 Pro, `segnext-mscan-t-ade20k` up to about 0.5 s to 0.01 to 0.06 s); outputs are bit for bit the same.
- MLX: Marigold, Lotus, StableNormal and DepthFM, the segmentation label maps (SegFormer, SegNeXt, DINOv2 linear, Mask2Former, OneFormer and the others that share them), the Swin backbones (Grounding DINO, BiRefNet and others), DINOv3 ViTs, PointDiT, MVSplat, ReSplat, MVSAnywhere and Any2Full stall much less on image sizes they have not seen (M1 Pro, extra time of a new size over a repeated one: `marigold-depth-v1-1` 2 to 3 s to 0.01 to 0.06 s, `mask2former-swinl-ade20k` about 0.4 to 0.5 s to 0.02 to 0.3 s, `grounding-dino-tiny` 0.56 s to 0.03 s, `mvsplat-re10k` 0.6 to 0.7 s to 0.1 s at most, `segnext-mscan-t-ade20k` 0.57 s on every new size to the first one only, `any2full-s` 0.2 to 0.3 s to 0.06 to 0.1 s, `resplat-small-dl3dv` 0.23 s to 0.02 s); outputs are bit for bit the same.
- MLX: LoFTR, NAFNet, LaMa, ALIKED (LightGlue and FlexGlue), PP-OCRv5, the ConvNeXt and PE-Spatial backbones, DAT and HAT stall much less on image sizes they have not seen (M1 Pro, extra time of a new size over a repeated one: `loftr-outdoor` about 0.95 s to 0.03 s, `nafnet-gopro` below 384 px 1.2 s to 0.02 s, `ppocrv5-mobile` 0.97 s to 0.01 s, `aliked-lightglue` 0.5 s to nothing, `convnext_tiny.fb_in22k` 0.3 s to 0.03 s, `big-lama` 0.55 to 0.7 s to 0.05 to 0.3 s); outputs are bit for bit the same.
- MLX: the other custom Metal kernels (bilinear and trilinear resizing, grid sampling, cost volumes, pooling, 4x4 Winograd convolution and others) no longer compile anew for every image size, so most stereo models stall far less on a size they have not seen (M1 Pro, extra time of a new size over a repeated one: before about 0.15 to 2.6 s for `raft-stereo-sceneflow` and 1 to 1.4 s for `cas-gwcnet-gc-sceneflow`, `dlnr-sceneflow` and `waft-stereo-s`, now about 0.01 to 0.04 s for all four); outputs are bit for bit the same and repeated sizes are no slower.
- MLX: the stereo models stall much less on image sizes they have not seen, because numbers that depend on the size are no longer written into the compiled Metal code (M1 Pro, extra time of a new size over a repeated one: `las2-s` about 1.1 s to 0.05 s, `igev-plusplus` 5.5 s to 0.3 s, `fast-foundationstereo` 4.3 s to 0.3 s, `rt-monster-plusplus` 3.4 to 5 s to 1 s); outputs are bit for bit the same.
- MLX: HitNet no longer stalls for 1.5 to 4.5 s on every image size it has not seen (M1 Pro: about 5 to 25 ms over a repeated size now), and other convolution models that use the same two Metal kernels (3x3 fused Winograd and direct) compile less on new sizes; outputs are bit for bit the same.
- MLX: XFeat no longer stalls for about 0.6 s on every image size it has not seen (M1 Pro: about 0.06 to 0.17 s over a repeated size now); results are bit for bit the same.
- MLX: MemFlow and FlowFormer no longer stall for about 3 s on every image size they have not seen, NeuFlow v2 and ReCoVEr-MN for 0.3 to 0.9 s (M1 Pro: at most about 0.16 s over a repeated size now); outputs are bit for bit the same.
- MLX: TotalSegmentator 3 runs 2.5 to 6 times faster at 3 and 6 mm on an M1 Pro: the resampled logits are interpolated and decided on the GPU, and the residual-encoder (`-small`) networks are hand-written instead of exported graphs.
- ComfyUI: `fastforks-commercial` is no longer in the Comfy registry (it can still be installed from a clone); with `fastforks`, `FASTFORKS_COMMERCIAL_ONLY=1` refuses models not cleared for commercial use. The registry description of `fastforks` is much shorter.
- ComfyUI registry packs: an icon and a banner (the website's logo and link preview).
- ComfyUI packs on a Mac: `backend` `kernels` now runs the MLX port's Metal kernels for a model without PyTorch Metal ones, so a workflow saved on Linux or Windows (the depth backend comparison) runs there too. CUDA behaves as before, and the PyTorch pipeline nodes never switch to MLX.
- ComfyUI packs: no CUDA-only registry classifier any more (ComfyUI-Manager warned on Macs). The detection, upscale and image-to-3D example workflows use ComfyUI's `example.png`, so they run on a fresh install, and seven example thumbnails that repeated or did not show their result are new.
- New: NLF-L (`nlf-l`, experimental; pose task): the 24 SMPL joints in 2D and in metres per person box, with the expected error of each joint. PyTorch and a hand-written MLX port, float32 and float16. Weights and body constants for noncommercial research only (`FASTFORKS_NONCOMMERCIAL=1`). CUDA is unmeasured.
- New: GEM-X Body Pose (`gem-x-body`, experimental; pose task): body mesh (NVIDIA's SOMA model, 18056 vertices), 77 joints and the pose and shape parameters per person box. PyTorch and a hand-written MLX port, float32 and float16. Weights under the NVIDIA Open Model License with a DINOv3 backbone. On CUDA: a `kernels` mode (the backbone on DINOv3's flash attention and fp16 GEMMs) and the person crop and the SOMA identity fit on the GPU, 21 ms per person on an RTX 5060 Ti (kernels, float16).
- New: SAM 3D Body (`sam-3d-body-dinov3-h`, experimental; pose task): body mesh, 70 keypoints and MHR parameters per person box. PyTorch and a hand-written MLX port, float32 and float16. Gated weights under Meta's SAM License (accept it on Hugging Face, `hf auth login`). CUDA is unmeasured.
- Fixed: weights read from TorchScript archives with `uint32` tensors or a top-level script class were refused.
- A weight download that cannot fit on the disk now fails before fetching, and the message says to free space or move `FASTFORKS_CACHE`.
- Fixed: a person box entirely at negative coordinates warned that boxes look like fractions.
- Fixed: `Mesh.save` failed on a mesh with NumPy arrays (`outputs="numpy"`, `mesh.to("numpy")`).
- Fixed: a person box with coordinates near the float32 limit gave NaN keypoints; boxes beyond +-1e18 are now refused.

## 0.4.0 (2026-12-02)

ComfyUI registry packs only (changed after the `v0.4.0` tag): folders outside `input` / `output` are opened for path
inputs under `fastforks_paths` in `extra_model_paths.yaml`; this replaces `FASTFORKS_COMFYUI_ALLOW_ABSOLUTE_PATHS`.

Two small model families are new (PP-LCNet document orientation and UVDoc, for the document scanner); the other changes are backends, platforms and the ComfyUI packs.

### New models (2026-11-28 batch)

- Detection: RT-DETRv4 (s/m/l/x), MM-Grounding-DINO-large and LLMDet (tiny/base/large) open-vocabulary detectors.
- Depth: ZipDepth (portable only). Segmentation: EdgeTAM (image mode only).
- Features: V-JEPA 2 (ViT-L, ViT-g) with `FeaturesModel.video()` and `FeaturesResult.grid_t`.
- OCR: PP-OCRv6. Classification: Docling DocumentFigureClassifier v2.5. Retrieval: LVFace T/S/B/L (weights non-commercial). Detection: Cellpose-SAM. Pose: MediaPipe face and hand landmarkers, Sapiens2 pose (custom licence). Segmentation, normals: Sapiens2 (custom licence, not in the commercial pack). Multiview: TripoSR (with ComfyUI node and workflow w29). ComfyUI: Video features node (V-JEPA 2). BA is ~20x faster per step; splat .ply export now cuts SH to degree 3 so common viewers load it.
- Each has goldens, speed and memory rows against the original code; see the model cards.
- Retrieval: CLIP (B/32, B/16, L/14) and SigLIP 2 (B/16, L/16, 256 px) with text towers (`*-text` ids): `model.encode_text`, `encode_image`, `zero_shot` and `search` for text search and zero-shot classification; MIT / Apache-2.0 weights.

### Drop-ins for rembg and controlnet_aux

- `fastforks.compat.rembg` (`remove`, `new_session`, `sessions_names`) and `fastforks.compat.controlnet_aux` (`HEDdetector`, `MLSDdetector`, `TEEDdetector`, `AnylineDetector`, `MidasDetector`, `ZoeDetector`, `LineartDetector`, `LineartAnimeDetector`, `PidiNetDetector`, `OpenposeDetector`, `DWposeDetector`) take the calls of the two libraries and run fastforks models; neither library is imported. Speed, memory and agreement against the originals: `docs/dropins.md`.

### Apple silicon

- MLX backend: `load(..., device="mlx")` runs the families that have a port through Apple's MLX
  (`pip install "fastforks-core[mlx]"`; `mode="portable"` or `"kernels"`, float32 or float16). A family without a port
  raises `BackendUnavailableError`, a missing `mlx` package `MissingDependencyError`; nothing falls back.
- `device="mps"` with `mode="auto"` now takes the MLX port where it was measured faster or leaner and its first call
  is cheap (logged at INFO). Such a model reports what runs: `backend.device == "mlx"`, and `backend.mode` is
  `"portable"` or `"kernels"` with the kernel names in `backend.kernels`. Inference results, including `video()` and
  `match_pairs()`, come back on `model.device` (`mps`). `FASTFORKS_MLX=0` keeps `auto` on PyTorch MPS. See "What auto picks on a Mac" in
  `docs/usage.md`.
- Fixed: some MLX ports (RAFT-Stereo among them) failed with "There is no Stream(gpu, N) in current thread" when called
  from another thread than the one that loaded them (a web server, ComfyUI), and stereo `run_many` /
  `fastforks stereo run` did not run with `device="mlx"`.
- Fixed: the GwcNet family (PSMNet, CFNet, CAS-GwcNet), BEN2, BiRefNet and InSPyReNet on MLX failed the same way on a
  second calling thread: constants derived during a thread's first call are now cached per thread.
- Fixed: MLX models that resize the image or a map in a Metal kernel (depth, segmentation, matting and RF-DETR heads
  among them) failed on a 1x1 image with a Metal compile error.
- Fixed: a very thin image (say 8x4000) given to a model that scales the shorter side up to its input size (Depth
  Anything V2, Any2Full, ZipDepth, features with `size=`, EoMT and other shorter-side segmentation rules, the edge
  detectors, the controlnet_aux drop-in) asked for hundreds of megapixels and swapped the machine; above 17 Mpx of
  upscaled network input it is now an `InputError`, as are Video Depth Anything frames beyond what its aspect-ratio
  cap can express.
- Changed: LoFTR's "image too small" error is an `InputError` (still a `ValueError`).
- Fixed: a damaged file in the MLX conversion cache (cut short, overwritten) made every later load of that model
  fail with a `RuntimeError`; it is now converted again, with a warning. A cache that cannot be written (read-only,
  full disk) no longer fails the load either.
- Fixed: `fastforks bench --device mlx` could not make its inputs for detection, OCR, tracking, inpainting and
  trimap matting models.
- Fixed: stereo `run_many` with MPS image tensors on a model that `auto` runs on MLX could fail with "float
  images must be finite" (the tensors were read before their copy to the CPU had finished).
- Explicit modes are strict, as in 0.2.0: `mode="portable"` and `mode="kernels"` on `device="mps"` never run MLX.
  `mode="kernels"` runs the family's Metal kernels or raises `BackendUnavailableError`, naming `mode="auto"` and
  `device="mlx"`. `device="mlx"` is the explicit choice of MLX.
- NumPy results: `model(..., outputs="numpy")`, `fastforks.set_outputs("numpy")` or `FASTFORKS_OUTPUTS=numpy` give
  the same result types with NumPy arrays; the default stays torch tensors. `import fastforks` no longer imports
  torch, and an MLX run of a port that computes on arrays (Depth Anything V2 and its fine-tunes so far) with NumPy
  results and a warm conversion cache never imports it. Torch is still a dependency.
  The same holds now for nearly every family (depth, detection, segmentation, pose, flow, stereo, matching, tracking,
  restoration incl. SeedVR2 and Marigold v2, OCR, calibration, features); families whose public result types are
  torch tensors (volume, multiview, promptable segmentation, retrieval image-text, MatAnyone video, dense
  `matches` / `verify`) still import it. The first converting load of a model imports torch once.
- Every validated MLX port is hand-written and, on Apple silicon, runs in float16 by default for `auto` (with an INFO
  message naming the engine and dtype); `dtype="float32"` keeps float32.
- Pose solvers on MLX: `estimate_pose`, `estimate_fundamental` and `estimate_absolute_pose` take `mode="mlx"`
  (Metal kernels for the minimal solvers, MSAC scoring and the LM polish, float32, batched like the other modes; no
  torch needed). On Apple silicon `mode="auto"` picks it for CPU and MPS tensors and NumPy inputs (logged at INFO):
  on synthetic pairs the relative pose is 5-10x faster per pair than one CPU core and 7-12x faster batched than
  MPS, at the same or better AUC; absolute pose is 1.4x / 5x faster than OpenCV. `FASTFORKS_MLX=0` keeps `auto` on the portable solvers. The portable solvers also run on MPS (float32).
- WAFT, FlowFormer Small and MegaFlow run as hand-written MLX networks instead of the exported graph: at 1080 x 1920
  on an M1 Pro, 8-31 % faster in float16 and 15-46 % in float32, with a much cheaper first call (MegaFlow 6.4 s
  instead of 33 s) and a lower or equal peak, except FlowFormer float32 (up to 21 % higher, still a third of MPS's). FlowSeek
  no longer imports `torch._dynamo` when it loads.
- Grounding DINO (tiny, base and the mm variants) runs as a hand-written MLX network instead of the exported graph.
  At 800 x 1344 on an M1 Pro it is 1.5-2x faster (tiny float16 0.39 s instead of 0.75 s), and the first call takes
  1.4-1.6 s instead of 5.6-9.2 s. `mode="auto"` now picks it in float16. The float32 peak is 28-41 % higher (the
  weights are resident), still below MPS's.

### Windows

- The `kernels` backend runs on Windows x86-64 with an NVIDIA GPU: the kernel DLLs download like the weights and need
  no C++ toolchain. A library without a Windows build makes `kernels` raise and `auto` run portable, with a warning.

### CUDA and export

- CoEx removed: GPL-3.0 code.

- CUDA AANet supports dynamic FP16 ONNX export and TensorRT profiles. Eager CUDA keeps the optimized correlation.
- CAS-GwcNet TensorRT export is gated after accuracy checks on rectified KITTI pairs. ONNX export remains available.
- NeuFlow v2 uses less CUDA memory for dense flow upsampling while preserving portable and kernels parity.
- CUDA calibrated stereo accepts NumPy calibration data when building point clouds. Dropping a Depth Anything V2
  or Any2Full kernels model releases its CUDA graph allocations when the last reference goes away.
- CUDA graph caches run a new shape's first inference request eagerly, even when a request repeats an internal
  stage. OMNI-DC also defers solver capture until the same solve shape recurs.
- CUDA graph replay is available for 37 more model variants. Eligible shapes capture after repeated requests
  and use bounded caches. Fifteen variants reuse those eager calls to shorten capture on the native CUDA
  allocator. WAFT keeps fewer intermediate tensors live and applies its graph limit to the padded input size.
- TAPNext resets and updates its recurrent state in one graph per query count. ALIKED-LightGlue captures the
  feature extractor and leaves the score workspace available to the eager allocator.
- SAM prompt graphs share compatible embedding buffers. SAM 2.1 captures the prompt decoder by default and
  supports opt-in encoder capture with `cuda_graphs_encoder=True`. BEN2 and FlexGlue opt in with `cuda_graphs=True`.

### ComfyUI

- Two node packs in `integrations/`: `comfyui` (every model) and `comfyui-commercial` (only models cleared for
  commercial use): 24 nodes, one per task, with a model dropdown and automatic weight download
  (`docs/comfyui.md`); fastforks-commercial has 22 (no Parse or Video matte, whose models are non-commercial).
  Both require fastforks 0.3.0; on Apple silicon their requirements also install `mlx`.
- The `backend` dropdown has the same four entries on every platform: `auto`, `portable`, `kernels`, `mlx` (the model's
  MLX port, Apple silicon only), so a saved workflow validates everywhere. An entry the machine or the model cannot run
  fails with a message. A workflow saved with the earlier `mlx portable` entry loads as `mlx`.
- Weight and kernel downloads show a progress bar on the node; Cancel stops a download (nothing is cached).
- Upscaler and face-restore checkpoints already in `models/upscale_models`, `facerestore_models` or `facedetection` (e.g.
  `RealESRGAN_x4plus.pth`) are used in place when their SHA-256 matches, instead of being downloaded again.
- Calibrate camera from a chessboard, Merge photos (HDR / focus / burst / clean plate), Mosaic flat scenes and
  Register point clouds nodes.
- Fourteen example workflows, listed under the pack's templates in ComfyUI's workflow browser (fastforks-commercial:
  thirteen, without video matting).

### Geometry and pipelines

- `matching.estimate_homography(points1, points2, model="homography" | "affine" | "similarity")`: batched
  RANSAC of planar transforms (OpenCV `findHomography` / `estimateAffine2D` / `estimateAffinePartial2D` protocol).
- `stereo.geometry`: `umeyama` (Sim(3) / rigid alignment of point sets), `fit_scale_shift` (robust scale and shift,
  e.g. relative to metric depth), `fit_plane` (RANSAC + PCA), `oriented_box` (PCA box; standing on a plane: the
  smallest rectangle on the floor) and `triangulate` (multi-view DLT).
- `stereo.from_photos(first, second, k1=None, baseline=1.0)` -> `PhotoStereo`: depth (with intrinsics) or projective
  disparity (without) from two ordinary photos: matching, pose or fundamental matrix, Bouguet or Hartley rectification
  (`stereo.geometry.rectify_uncalibrated`, `warp_homography`) and a stereo network.
- `depth.measure(source, mask, between=None, plane="auto")` -> `Measurement`: length, width, height above the
  fitted floor, area, volume and pixel-pair distances from a photo (MoGe-2 metric points), a depth or stereo result.
- `matching.stitch(images)` -> `Panorama`: panoramas from photos taken from one standpoint (homographies, ray
  bundle adjustment of rotations and focal lengths, horizon straightening, spherical / cylindrical / planar
  projection, exposure gains, multi-band blending).
- `flow.stabilize(frames)` -> `StabilizedVideo`: video stabilisation from optical flow (similarity / affine /
  homography RANSAC per frame pair, Gaussian smoothing of the camera path, one zoom within a crop budget).
- `tracking.smooth_path` (offline Gaussian smoothing over time, gaps filled) and `tracking.OneEuroFilter` (online).
- `stereo.geometry.marching_cubes(field, level)` -> `Mesh` (plain PyTorch, any device; closed surfaces, anisotropic
  spacing, mask and colours) with `Mesh.save` to PLY / OBJ / STL / GLB, `Mesh.smooth` (Taubin) and
  `Mesh.remove_islands`.
- `volume.clean` (small islands, largest part, holes), `volume.statistics` (ml, bbox, centroid, intensity; JSON like
  TotalSegmentator's `--statistics`), `volume.meshes` (one closed STL / GLB / PLY / OBJ surface per class, scanner RAS
  mm) and `volume.connected_components` (6 / 18 / 26) for any label volume. `VolumeResult.spacing` keeps the voxel size.
- `multiview.fuse(result)` -> coloured `Mesh` from posed depth: multi-view consistency filter, chunked TSDF fusion
  (any device) and marching cubes; takes a `MultiViewResult` or depth + cameras.
- `multiview.keyframes(frames)` (sharp frames at a set image motion) and `multiview.video_scene(model, frames)`:
  a feed-forward multi-view model in overlapping windows, chained by Sim(3) fits, for videos of any length; export with
  `save_scene` (COLMAP / nerfstudio). Frames folders or lists; video files are not decoded.
- `matching.localize` / `matching.Localizer`: the pose of a new photo in a COLMAP model (retrieval, matching, 2D-3D
  matches from the tracks, P3P RANSAC); `matching.read_colmap_model` reads `.bin` / `.txt` models without pycolmap.
- `matching.detect_changes(before, after)`: change mask, scores and boxes between two photos (homography or dense
  warp alignment, DINOv2 feature + photometric difference, Otsu threshold); JSON via `to_dict`.
- `features.anomaly.fit(reference_images)`: training-free anomaly inspector (PatchCore / AnomalyDINO style memory bank of DINOv2 patch features, greedy k-center coreset on the GPU, plain-torch nearest neighbour); `.score(image)` gives a heat map and an image score, `.save` / `load`. ComfyUI node `Anomaly inspector`. VisA (CC BY 4.0) image / pixel AUROC with 4 normal shots per object: 86.5 / 97.6 (dinov2-vits14, 4.5 ms per photo, 0.76 GB peak), 88.2 / 97.1 (vitb14); 16 shots, vits14: 90.2 / 98.2 (`results/anomaly_visa_*.json`).
- `retrieval.curate(folder)`: near-duplicate groups and outliers of an image folder (DINOv2 embeddings), JSON report
  and keep / duplicate / outlier lists; never deletes files.
- Tracked video pipelines (detector + ByteTrack): `promptable_segmentation.segment_instances(frames, "person, dog")`
  -> `VideoInstances` (SAM 2 mask per track and frame, id label maps), `pose.track_poses(frames)` -> `PoseVideo`
  (top-down poses per track, One-Euro smoothed, OpenPose JSON with `person_id`) and `pose.anonymize(images)` ->
  `Anonymized` (faces and optionally people blurred or pixelated; `video=True` covers missed faces).
  `ByteTracker.lost_tracks(max_age)` gives the lost tracks at their predicted boxes.
- Depth effects (plain PyTorch): `depth.refocus(image, focus=, aperture=, subject=)` -> `Refocused` (depth-of-field
  blur by depth layers in linear light, a matting alpha keeps the subject sharp), `depth.relight(image, light)` ->
  `Relit` (Lambert / soft shading of MoGe-2 normals, no shadows) and `depth.parallax(image, "orbit" | "dolly" |
  "dolly_zoom" | poses)` -> `ParallaxClip` (a 3D camera move from one photo; gaps stretched or filled by LaMa).
- `restoration.remove_objects(frames, masks | text= | boxes= | points=)` -> `RemovedVideo`: video object removal;
  background other frames show is copied along bidirectional optical flow chains (forward-backward checked), the rest
  is filled by LaMa on a few keyframes and carried along, so it does not flicker.
- Chessboard calibration (no model, plain PyTorch on any device): `calibration.calibrate_board(images, board=(9, 6),
  square=0.025)` -> `BoardCalibration` and `calibration.calibrate_rig([cam0, cam1, ...])` -> `RigCalibration`
  (`opencv` / `radtan` / `pinhole` / `kb4` fisheye; corner detection, Zhang + Levenberg-Marquardt, outlier views left
  out), `.save()` to OpenCV / ROS / Kalibr files (`stereo.geometry.write_calib`) and `fastforks calibrate`. On
  synthetic boards and the OpenCV stereo samples it is at least as accurate as `cv2.calibrateCamera` with
  `findChessboardCorners` + `cornerSubPix` (hold-out RMS 0.262 vs 0.290 px); batched detection on the GPU is 2.4x
  faster, on the CPU 1.6-2.8x slower (`dev-repo results 2026-11-28_classical_pipelines.md` in the development repo).
- ChArUco boards: `calibration.Charuco((11, 8), square=0.03, marker=0.022, dictionary="5x5_100")` works wherever a
  chessboard does (`find_board`, `calibrate_board`, `calibrate_rig`, `fastforks calibrate --charuco MARKER
  --dictionary`, the ComfyUI node's `board` input); OpenCV's layout and all 22 predefined ArUco / AprilTag
  dictionaries (`Charuco.image(px)` is pixel-equal to `cv2.aruco.CharucoBoard.generateImage`), boards partly outside
  the photo count (unseen corners are NaN; the solver masks them). Corner refinement now samples gradients on the
  pixel grid (no sub-pixel phase bias, +-0.002 vs +-0.024 px for OpenCV's `cornerSubPix`); the chessboard corner
  error drops from 0.040 to 0.032 px. Rendered ChArUco views vs `cv2.aruco.CharucoDetector` (6 seeds x 15 views):
  98.3 vs 97.0 % of the corners found, no wrong ids, median error 0.029 vs 0.039 px, p95 0.078 vs 0.126, camera error
  0.045 vs 0.065 px (`dev-repo results 2026-11-27_charuco_vs_opencv.md` in the development repo).
- Photo stacks (aligned with a matcher, or `align="none"`): `restoration.merge_exposures` (Mertens fusion or a
  Debevec HDR merge, `.hdr` writer), `restoration.focus_stack` (all-in-focus + depth from focus),
  `restoration.merge_burst` (burst denoising) and `restoration.clean_plate` (the scene without passers-by);
  `matching.mosaic` for overlapping photos of flat scenes (joint homography refinement, gains, multi-band blend).
  Against OpenCV 5.0 on rendered scenes with ground truth (GPU vs OpenCV on 16 CPU threads): exposure fusion
  MEF-SSIM 0.963 vs 0.959 (Mertens), handheld 0.954 vs 0.748 (MTB align), 5x faster; HDR radiance error 0.027 vs
  0.062 stops (Debevec); focus stack 38.0 vs 36.3 dB (Laplacian argmax), 2.7x faster; mosaic 36.8 vs 28.4 dB (SIFT +
  MAGSAC++ + multi-band; `cv2.Stitcher` 13.7 dB) in 0.58 vs 0.81 s; panorama rotation error 0.045 vs 0.097 degrees
  (`cv2.Stitcher`). On the CPU the stacks and the matcher-based mosaic are 10-35x slower than OpenCV.
  Focus stacks use a diagonal-Laplacian focus measure with soft selection weights (+1-2 dB), alignment resamples
  bicubic, pyramids use a polyphase Burt-Adelson expand (`dev-repo results 2026-11-27_photo_stacks_vs_opencv.md` in the
  development repo).
- Hand-eye calibration: `calibration.hand_eye(robot_poses, board_poses, mode=...)` solves AX = XB for a camera on the
  gripper (`eye_in_hand`) or fixed (`eye_to_hand`): Park and Martin closed form, then a robust pose refinement, or a
  reprojection fit of the board corners (`object_points`, `image_points`, `intrinsics`) that also corrects the robot
  poses. On synthetic data (100 trials per cell, no real data) the reprojection fit has 1.5-2.5x lower rotation and
  translation error than OpenCV 4.11 `calibrateHandEye` (Park) at 0.5-1 px corner noise; it takes 12-156 ms against
  OpenCV's 0.14-3.7 ms. Also the Hand-eye calibration ComfyUI node (a JSON of poses).
- RGB-D visual odometry: `matching.visual_odometry(model, images, depths, intrinsics)` matches every frame to a
  keyframe with any keypoint matcher, lifts the keypoints with the depth and solves P3P RANSAC (CUDA kernels), chained
  over keyframes; returns a `Trajectory` (metric camera -> world poses). On TUM freiburg1_room (all 1362 frames,
  parameters tuned on the first 400) with xfeat: ATE RMSE 0.204 m in 17.0 s against 0.280 m in 22.6 s for ORB +
  `solvePnPRansac` with the same keyframe rules (OpenCV 4.11); ORB + essential matrix with depth scale 0.975 m.
  aliked-lightglue 0.274 m in 61 s. Also the Track camera ComfyUI node
  (`dev-repo results 2026-11-27_visual_odometry_vs_opencv.md` in the development repo).
- GPU bundle adjustment: `matching.bundle_adjust(cameras, points, camera_index, point_index, pixels)` refines cameras
  (pose, focal length, k1, k2 as in Bundle Adjustment in the Large) and points with Levenberg-Marquardt and the Schur
  complement in float64 (dense reduced camera system, up to 2500 cameras), Huber loss; `matching.read_bal` reads BAL
  files. On synthetic BAL-like problems (no BAL data on the machine) it reaches the same reprojection error as GTSAM
  4.x (BSD) and scipy `least_squares` (BSD): 49 cameras / 43k observations 1.75 s vs 6.0 s (GTSAM) and 60 s (scipy,
  not converged after 200 evaluations), 257 cameras / 220k observations 8.0 s vs 46.9 s (GTSAM)
  (`dev-repo results 2026-11-27_bundle_adjustment_vs_scipy_gtsam.md` in the development repo). Also the Bundle adjustment
  ComfyUI node (a BAL file).
- Point-cloud registration: `geometry.register` (global, any start pose: FPFH features on a voxel grid, mutual
  matches, second-order spatial-compatibility consensus, point-to-plane ICP with Tukey weights; all on the GPU) and
  `geometry.icp` (local refinement); `geometry.read_ply` reads ascii and binary PLY points and colours. On 159 ETH3D
  scan pairs (3DMatch-like and low-overlap 3DLoMatch-like) against Open3D 0.20 RANSAC (4M iterations) + ICP:
  recall 0.950 vs 0.931 (low overlap 0.917 vs 0.867), median translation error 0.009 vs 0.022 voxels, 0.16 vs
  1.01 s per pair (6.4x faster). On the CPU (8 threads) it is 2.9x slower than Open3D (2.17 vs 0.75 s)
  (`dev-repo results 2026-11-27_registration_vs_open3d.md` in the development repo).
- `tools/eval_pose_eth3d.py`: relative and absolute pose on real ETH3D photos (216 wide-baseline pairs, RoMa v2
  matches, 3D points from the laser scans). `matching.estimate_pose` vs PoseLib 2.0.5: AUC@1/5 88.3 / 97.1 vs
  88.9 / 97.3 (OpenCV RANSAC 72.9 / 93.3, MAGSAC++ 77.9 / 94.2), 0.056 ms per pair batched and 1.7 ms single vs
  22.8 ms; `estimate_absolute_pose` 93.0 / 98.6 vs 93.5 / 98.7 (OpenCV 92.3 / 98.5), 0.016 vs 5.3 ms
  (`dev-repo results 2026-11-27_pose_eth3d.md` in the development repo).

### Document scanner and codes

- `ocr.scan(image)` -> `ScannedPage`: finds the page (BiRefNet lite), rectifies it, optionally flattens it (`dewarp`,
  UVDoc), turns it upright (PP-LCNet document orientation), optionally denoises (NAFNet) or binarises it and reads it
  (PP-OCRv5); `page.save` writes the page, its text, JSON or a PDF with a text layer (own minimal writer).
- `ocr.scan_codes(image)` decodes barcodes and 2D codes with tapirscan (the optional `codes` extra); `scan(...,
  codes=True)` adds them to the page.
- New families: `pplcnet-doc-ori` (classification, Apache-2.0) and `uvdoc` (restoration, MIT).
- ComfyUI: Scan document and Scan codes nodes, example workflow w25.

### API changes

- `fastforks --version` prints the installed version; `fastforks list <task>` with no match now points to
  `--task <task>` (the pattern is matched on model ids).
- `Model.warmup(sizes)` runs the first call of each input size ahead of time (compiles, MLX graphs).
- `registry.allow_noncommercial()` lets a front end with its own opt-in allow non-commercial weights.
- `files.download_progress(callback)` reports the bytes of each download in a block to a front end; downloads
  without one log their progress every 10 s (INFO).
- ReSplat's option `refine` is renamed `iters`, as in the other models with refinement steps; `refine=` keeps
  working with a `FutureWarning` until 2026-12-15. `VolumeSession.add_point(point)`: `zyx=` likewise.
- A result's `repr` leaves out fields that are None (`StereoResult` now prints tensor shapes like the others).
- `fastforks download` shows each file's progress: one rewritten line on a terminal, a line every 10 s in a log.
- `detection.track_objects(batch_size=)`; `example_inputs()` on concept segmentation and the volume models.
- New options `cuda_graphs` and `stream` on the families that list them; `FASTFORKS_SDPA` selects the attention
  backend of CUDA calls.
- Six more whole-body CT checkpoints for TotalSegmentator.

## 0.2.0

### API changes

- Features known not to work in this release are gated: a card's `planned = { onnx = "reason" }` (also `load`,
  `kernels`, `compile`, `tensorrt`) makes that call raise `BackendUnavailableError: ... not available in 0.2.0,
  planned for 0.2.1: <reason>` before any work; `mode="auto"` skips gated kernels. The model pages list them.
Renames in the tasks and models added since 0.1.1 (0.1.1 names change only as listed under "Renamed 0.1.1 names",
with a warning; `tests/api_snapshot.txt` freezes the public API from now on):

- Edges option `resolution` -> `short_side` (`resolution` and `detect_resolution` stay accepted as aliases).
- Matching: `SparseMatchingResult.matches(threshold=)` -> `matches(score_threshold=)` (keyword-only).
- Lists in, lists out (all single-image and pair tasks, also the 0.1.1 ones, where lists were rejected): a list of
  images gives a list of results; arguments that come one per image (`intrinsics`, `boxes`, prompts, masks) are then
  lists of the same length.
- Results: `save(path)` on restoration / interpolation (`.png` / `.jpg` / `.npy`), flow (`.flo` / `.npy`), volume
  (`.nii.gz` / `.npy`) results and on `Instances` (detection, concept segmentation, pose: `to_list()` as `.json`); a
  batch takes `{i}` in the path. `PoseResult` is an `Instances` (indexing selects people with their keypoints).
  `fastforks.matting.VideoMattingResult` is exported.
- Pose: `model(image, boxes)` -> `model(image, boxes=...)` (keyword-only).
- Volume: `model(volume, spacing)` -> `model(volume, spacing=...)` or `model(volume, meta=...)` (keyword-only, one of
  the two; with `meta` from `read_nifti`, `result.save("x.nii.gz")` writes the labels on the file's grid).
- One video verb: SAM 2 / SAM 3 / MatAnyone `track(video, ...)` -> `video(frames, ...)`; Video Depth Anything
  `model(frames)` (the batch was one video) -> `model.video(frames)`, and a batch is now independent images.
- Object tracking moved to detection: `tracking.ByteTracker` / `tracking.ObjectTracks` /
  `tracking.track_objects(labels=)` -> `detection.ByteTracker` / `detection.ObjectTracks` /
  `detection.track_objects(classes=)` (class names or ids).
- Loaders: one `load` per task. `restoration.load_file(path)` -> `restoration.load(path)` (`checkpoint_family` is
  private); `volume.load_nnunet(path, ...)` -> `volume.load(path, folds=, step=, mirror=, checkpoint=)`. A model
  argument is a path iff it is a `PathLike`, contains `/` or `\`, or ends in `.pth .pt .safetensors .ckpt .bin .onnx`.

### Renamed 0.1.1 names (the old names keep working with a `FutureWarning` until 2026-12-15, then they are removed)

- `load(model, options={"iters": 16})` -> `load(model, iters=16)` (every task and `fastforks.load`). `mode`, `device`,
  `dtype`, `weights` (and the task's own arguments) stay explicit; no card option may use one of these names.
- Stereo: one result type, `StereoResult`, for a plain call, a calibrated call (`rig=`, `views=`) and each pair of
  `run_many`: `stereo.StereoPairResult` / `stereo.PairResult` -> `stereo.StereoResult` (`r.left` / `r.right` are the
  `StereoView`s, `r.disparity`, `r.depth()`, ... the main view's). `disparity` / `confidence` / `extras` are
  properties now, not constructor fields; the 0.1.1 constructor `StereoResult(disparity, confidence, extras, model,
  backend, options)` still works with a `FutureWarning`. `stereo.pipeline.PairViews` is
  `stereo.calibrated.PairViews`. The fields of the old types (`rectification`, `views`, `backend`,
  `options`, `calibrated`, `index`, `left_path`, `right_path`, `path`, `error`, `existing`) are `StereoResult`
  fields (the `run_many` ones None / False for a call).
- `stereo.write_disparity` (`write_disparity(path, d)`) -> `result.save(path)` (`StereoResult` / `StereoView`; a `.png` is the
  KITTI uint16 format, as before).
- Classification: `labels` (`load(model, labels=[...])`) -> `load(model, class_names=[...])`
  (`classification.load` and `fastforks.load`; the name of the model and result attribute).
- Promptable segmentation (SAM 3 concept prompts): `threshold` (`model(image, text=..., threshold=0.3)`) ->
  `score_threshold=` (as detection); `result.options["score_threshold"]` records the one used (was `"threshold"`).
- The shared types are only top level: `fastforks.depth.ModelCard` (and `Backend`, `ImageLike`, `SizeRange`,
  `TensorRTEngine` in every task package) -> `fastforks.ModelCard` etc.
- Lists in, lists out: an argument that comes one per image (`boxes`, `intrinsics`, `mask`, prompts) is split only when it
  is a `list`; a tuple, array or tensor is one value shared by every image (before, a tuple of the same length was split).
- One error class for a typo among the `load` keywords: `UnknownOptionError` (an `OptionsError` and an `ArgumentError`).
  A model argument that is a bare name of a local file or folder, or a missing path, says how a path is written.
- `export_size` (`model.export_size()`) -> `model.size_range().export_size` (a `SizeRange` field).

### Models and fixes

- YuNet face detection (`yunet-n`, `yunet-s`, pose with RetinaFace; BSD-3-Clause code and weights): boxes, scores
  and five landmarks for the whole image at its own size (padded to 32), decoding and NMS on the GPU (RetinaFace's
  NMS), the kernels runner through `optimize` (fused conv kernels). 1080x1920 incl. upload and NMS: yunet-n 2.22 ms kernels, 2.95 ms
  portable (0.79 ms TensorRT network) vs 7.9 ms original fp32 (6.04 ms autocast), peak allocated 84 MB vs 181 MB
  (134 MB); yunet-s 2.00 / 2.67 ms vs 6.56 ms (5.55 ms), 84 MB vs 149 MB (118 MB). WIDER FACE val every 4th image
  (807) AP easy / medium / hard as the original fp32: yunet-n 0.894 / 0.884 / 0.810, yunet-s 0.885 / 0.868 / 0.764
  (`tools/eval_widerface.py`). RetinaFace's NMS builds the pair IoUs in 256-row blocks (low eval thresholds made
  the n x n matrix hundreds of MB).

- Restormer deblurring / deraining / denoising (`restormer-deblur`, `restormer-derain`, `restormer-sidd`, restoration;
  MIT code and weights): the transposed (channel) attention of all heads as one block-masked float32 Gram matrix and
  softmax (upstream normalises q and k in the input dtype, which overflows in float16), float32 LayerNorms. 512x512:
  225 ms kernels, 228 ms portable (143 ms compile) vs 528 ms original fp32 (234 ms `.half()`; SIDD 495 / 218 ms),
  peak allocated 850 MB vs 2400 MB (1221 MB `.half()`). PSNR / SSIM as the original fp32: GoPro test every 15th
  32.85 / 0.9405 (RGB), SIDD validation every 2nd 39.98 / 0.9226 (RGB), Rain100L 39.08 / 0.9785 and Rain100H 31.48 /
  0.9054 (Y). Rain13K training data: no stated terms (labelled).

- NAFNet deblurring / denoising (`nafnet-gopro`, `nafnet-sidd`, restoration; MIT code and weights): any size (the
  network pads to 16 itself), GoPro with the TLC local-mean pooling (`NAFNetLocal`, one float32 buffer instead of the
  four upstream integral images). float16 overflows in the residual stream and the channel attention, so they carry
  1 / 16 and 1 / 64 (exact: weights and norm epsilons scaled at load). 512x512: GoPro 55.3 ms kernels, 60.4 ms
  portable (35.4 ms compile) vs 118.3 ms original fp32 (63.7 ms `.half()`), peak allocated 451 MB vs 834 MB (484 MB
  `.half()`); SIDD 56.9 / 60.6 ms vs 145.7 ms (71.6 ms), 575 MB vs 1081 MB (608 MB). PSNR / SSIM (RGB) as the
  original fp32: GoPro test every 4th 33.73 / 0.9468, SIDD validation 40.21 / 0.9243.

- Swin2SR super-resolution (`swin2sr-x4`, `swin2sr-x2`, `swin2sr-x4-real`, restoration; Apache-2.0 code and weights):
  the Swin V2 cosine window attention as one SDPA call, the shifted-window masks made on the GPU once per size, the
  last group's output scaled by 1 / 32 before the final norm (float16 overflows there; exact in the weights). The
  shared shifted-window mask (also SwinIR, HAT, DRCT) is now cached in the attention's dtype. 512x512 x4: 745 ms
  kernels, 932 ms portable vs 3304 ms original fp32 (2922 ms `.half()`), peak allocated 1459 MB vs 2798 MB (1488 MB
  `.half()`); x2: 720 / 909 ms (482 ms compile) vs 3407 ms (2565 ms); x4-real: 752 / 958 ms (508 ms compile) vs
  3316 ms (2527 ms), 1459 MB vs 4596 MB (2321 MB). DIV2K validation PSNR / SSIM (Y) as the original fp32: x4 30.89 /
  0.842 (every 2nd), x2 36.43 / 0.9423 (every 4th), x4-real 29.04 / 0.8021. torch.compile of x4 runs over 290 s.

- PP-OCRv5 text detection + recognition (`ppocrv5-server`, `ppocrv5-mobile`, new `fastforks.ocr` task; Apache-2.0
  code and weights): image -> text-line quads, texts and scores, as PaddleOCR 3's `PaddleOCR` pipeline without the
  document and line orientation steps; the Paddle inference weights read without Paddle, DB boxes and CTC decoding
  exact (OpenCV resizes, contours and pyclipper re-done in NumPy / torch), connected components on the GPU. 1080x1920
  text page: server 277 ms portable fp16 vs 762 ms original fp32 (PaddlePaddle's float16 server detector overflows and
  reads nothing), peak 1.4 / 1.5 GB vs 2.4 / 2.9 GB; mobile 153 ms (115 ms compile) vs 418 ms original fp16 (619 ms
  fp32), 289 / 448 MB vs 393 / 1005 MB; TensorRT of the detector alone 25 / 2.7 ms. 13 PaddleOCR sample images:
  CPU float32 texts and boxes identical to PaddleOCR (526 / 474 lines); GPU float16 character error 0.13 % / 0.43 %
  (PaddleOCR's own GPU vs CPU difference: 0.65 % / 0.12 %). No kernels runner.

- PARSeq scene-text recognition (`parseq`, `parseq-tiny`, ocr; Apache-2.0 code and weights): one word crop -> text and
  confidence, as upstream `read` (32x128 PIL bicubic resize, autoregressive decoding with refinement). 32x128 crop:
  12.6 ms portable fp16 vs 15.9 ms original fp32 / 19.6 ms fp16, peak 79 / 98 MB vs 125 / 144 MB; tiny 11.6 ms vs
  14.6 / 18.0 ms, 44 / 54 MB vs 56 / 58 MB; compile 8.8 / 8.1 ms, TensorRT 1.67 / 1.68 ms. 204 crops (6 upstream demo
  images + 198 PP-OCRv5 line crops): float32 texts identical to upstream on CPU and GPU; float16 199 / 204 and 195 / 204
  identical (the misses are out-of-domain lines). No kernels runner.

- MatAnyone video matting (`matanyone`, matting; NTU S-Lab License 1.0 code and weights: non-commercial): one object
  from a mask on the first frame (`video`; an image is a one-frame video), the `process_video` loop with its memory,
  options `warmup` / `dilate` / `erode`. 1080x1920 video: 161 ms per frame portable vs 198 ms original fp16 (261 ms
  fp32), peak 2.8 GB vs 6.2 GB (readout chunked, top-k over the last dim); one image 1204 ms vs 1220 ms. YouTubeMatte 512x288 (every 2nd clip: 32 x 100 frames,
  the authors' settings) MAD x 1000 2.64, MSE x 1000 1.00, dtSSD x 100 1.65, the same as the original in fp16 and
  fp32; parity on CPU exact. No kernels runner.

- DRCT super-resolution (`drct-x4`, `drct-l-x4`, restoration; MIT code and weights): window attention as one SDPA
  call, the shifted-window masks made on the GPU once per size (original: on the CPU in every call), the
  relative-position biases gathered at load. 512x512 DRCT x4: 730 ms kernels, 830 ms portable (618 ms compile) vs 8044
  ms original fp32 (7492 ms `.half()`), peak 2.6 GB vs 6.1 GB; DRCT-L: 1422 / 1607 ms (1210 ms compile) vs 14847 ms,
  2.7 GB vs 6.3 GB. DIV2K validation (every 2nd image: 50) PSNR 30.76 / SSIM 0.8388 (L: 31.00 / 0.8434) in every tier;
  the original fp32 runs out of memory on these image sizes (16 GB), parity on CPU within 2e-6. TensorRT fails at
  512x512 (engine build out of memory / over 290 s).

- BiSeNet face parsing (`bisenet-face-parsing`, segmentation; MIT code and weights): face-parsing.PyTorch's
  19-class model from facexlib, BatchNorms folded, auxiliary heads skipped. 512x512: 2.41 ms portable vs 5.21 ms
  original fp32, peak 51 / 72 MB vs 128 / 152 MB; labels agree with the original on 99.97 % of the pixels (24 faces).

- GFPGAN v1.4 face restoration (`gfpgan-v1.4`, restoration; Apache-2.0 code and weights): one aligned 512 x 512
  face; the checkpoint's stored noise instead of new random noise per call, cheaper skip convolutions. 18.0 ms
  kernels, 21.2 ms portable (12.5 ms compile) vs 41.1 ms original fp32 (21.9 ms `.half()`), peak 473 / 530 MB vs
  1084 / 1208 MB. On 24 real faces 57.7 dB PSNR (portable float32) / 53.7 dB (fp16) to the original with the same
  noise; the original's own random noise gives 47.4 dB.

- RealPLKSR super-resolution (`realplksr-nomoswebphoto-x4`, restoration; Apache-2.0 code, CC-BY-4.0 weights):
  neosr's large-kernel CNN; GroupNorm from per-channel statistics (PyTorch's channels-last GroupNorm is slow).
  512x512: 130 ms kernels, 182 ms portable vs 444 ms original fp32 (267 ms `.half()`), peak 179 / 216 MB vs
  480 / 630 MB. DIV2K validation (50 images) PSNR 26.99 / SSIM 0.7481 in every tier, as the original. `load_file`
  reads other RealPLKSR checkpoints (pixel-shuffle upsampler).

- Real-ESRGAN Compact super-resolution (`realesr-general-x4v3`, restoration; BSD-3-Clause code and weights):
  SRVGGNetCompact, `load_file` reads other Compact checkpoints (any scale, width and depth). 512x512: 24.0 ms kernels,
  30.1 ms portable vs 77.6 ms original fp32 (42.1 ms fp16), peak 125 / 164 MB vs 313 / 366 MB. DIV2K validation
  (every 2nd image: 50) PSNR 26.70 / SSIM 0.7701 in every tier, as the original.

- Restoration `load_file`: RRDBNet (ESRGAN) checkpoints of any width, growth channels and depth (e.g. 32-block
  community models) and x1 models (pixel-unshuffled by 4) load; before, only 64 / 32 channels at x4 / x2.

- RMBG-2.0 (`rmbg-2.0`, matting; BiRefNet Swin-L with BRIA's weights, MIT code, CC BY-NC 4.0 weights, gated): a
  variant of `birefnet`. 1080x1920: 121 ms kernels, 132 ms portable (TensorRT 88 ms) vs 384 ms original fp32 (149 ms
  fp16), peak 1.7 / 1.9 GB vs 3.3 / 3.8 GB (fp16 1.7 / 2.0). DIS-VD (235 images) MAE 0.0205 in every tier, as the
  original.

- Shared Swin v1 (BiRefNet, BEN2, InSPyReNet): the window-attention bias mask is contiguous, so SDPA uses its fused
  kernels instead of the math path. 1080x1920 kernels: BiRefNet 214 -> 121 ms, BiRefNet-lite 59 -> 48 ms, BEN2
  173 -> 104 ms; portable InSPyReNet 159 -> 109 ms; peak memory unchanged.

- RetinaFace face detection (`retinaface-resnet50`, `retinaface-mobilenet0.25`, pose task; MIT code and weights):
  `model(image)` finds faces with a box and five landmarks (eyes, nose, mouth corners), facexlib's `detect_faces`
  at the image's own size. 1080x1920: ResNet-50 11.7 ms kernels, 24.3 ms portable vs 81.0 ms original fp32
  (79.4 ms autocast), peak 379 / 464 MB vs 545 / 648 MB; MobileNet-0.25 2.7 ms kernels, 3.4 ms portable vs 75.9 ms.

- CodeFormer: the load option `fidelity` (alias `fidelity_weight`, 0..1) replaces the fixed 0.5.

- Restoration `load_file`: HAT and DAT checkpoints are recognised by their keys, as SwinIR's.

- MVSplat feed-forward Gaussian splatting (`mvsplat-re10k`, multiview; MIT code and weights): posed, calibrated views
  with a depth range to depth and `result.gaussians`, the scene scaled to near = 1 as DepthSplat. Window attention as
  one SDPA call, the cost volume in fp16 chunks of depth candidates. 8 views 336x518: 178 ms kernels, 186 ms portable
  vs 349 ms original fp32 (279 ms fp16), peak 1.9 GB vs 3.0 GB. DTU (5 scans, calibrated) AbsRel 0.0438 in every tier,
  as the original.

- π3 (`pi3`, multiview; BSD code, non-commercial weights): cameras, depth and points from unposed views with no
  reference view. 8 views 336x518: 560 ms kernels, 821 ms portable vs 3610 ms original fp32 (1057 ms bf16), peak
  2.5 GB vs 4.4 GB. DTU (5 scans, median-scaled) AbsRel 0.0070 kernels and portable vs 0.0070 original fp32.

- Prompt Depth Anything (`prompt-depth-anything-s`, `-l`, depth; Apache-2.0 code, S weights Apache-2.0, L
  non-commercial): metric depth from an image and a low-resolution depth prompt (`prompt=`). 756x1008: S 11.4 ms
  kernels, 18.4 ms portable vs 77.3 ms original fp16; L 69.3 / 125 vs 438 ms; peak 0.35x of the original. Accuracy:
  GPU goldens against upstream (no prompt-depth benchmark data here).

- CodeFormer face restoration (`codeformer`, restoration; non-commercial, S-Lab License 1.0): an aligned 512x512
  face crop in, `fidelity` w = 0.5. 48.6 ms portable fp16 (30.8 ms compile, 16.3 ms TensorRT) vs 85.7 ms original
  fp32 (its `.half()` fails), peak 0.51 GB vs 0.96 GB. Output PSNR vs the original fp32: 50.5 dB (fp16 portable;
  the original under fp16 autocast: 49.8 dB). Face detection / alignment is not included; no kernels runner.

- SegFormer fine-tunes (`segformer-b2-clothes`, 18 clothes / body classes, licence not stated;
  `segformer-b5-face-parsing`, 19 face classes, non-commercial; segmentation): the checkpoints' processor (fixed
  512x512 resize, card `resize = ["fixed", 512, 512]`). 512x512: B2 3.6 ms kernels, 8.1 ms portable (2.7 ms
  TensorRT) vs 18.9 ms original fp32, peak 0.13 GB vs 0.83 GB; B5 face 9.2 ms vs 38.8 ms. Label maps agree with the
  original fp32 on 99.72 % (B2) / 99.97 % (B5) of the pixels (20 images).

- Tests: no float16 model keeps a batch norm whose running statistics overflow float16 (up to 3e10 in some
  checkpoints: inf, then zeros or NaN). Every golden ref with a float16 CUDA path is checked, portable and kernels
  (`tests/test_fp16_batchnorm.py`).

- Falconsai NSFW detector (`falconsai-nsfw-vit`, classification; Apache-2.0 weights): a Hugging Face ViT-B/16 on
  timm's `vit_base_patch16_224`. 224x224: 1.6 ms kernels, 2.8 ms portable (1.1 ms TensorRT) vs 6.8 ms original fp32,
  peak 0.20 GB vs 0.37 GB. Top-1 equal to the original fp32 on 200 of 200 images.

- WD v3 anime taggers (`wd-vit-tagger-v3`, `wd-convnext-tagger-v3`, `wd-vit-large-tagger-v3`,
  `wd-eva02-large-tagger-v3`, classification; Apache-2.0 weights): multi-label (`result.probs` is the sigmoid), white
  square padding (card `[io] pad_square`), BGR swapped into the first convolution at load. 448x448: ViT 4.0 ms
  portable vs 19.0 ms original fp32 (5.8 ms fp16); EVA-02 large 14.1 ms kernels vs 84.4 ms, peak 0.67 GB vs 1.3 GB.
  Tags at the reference threshold (0.35) agree with the original fp32 at F1 0.998 to 0.999 (200 images).

- DAT super-resolution (`dat-x4`, `dat-2-x4`, `dat-light-x4`, restoration; Apache-2.0 code and weights): attention
  as one SDPA call (head size padded to 32). 512x512 DAT x4: 1421 ms kernels, 1565 ms portable (1063 ms compile) vs
  5633 ms original fp32 (9564 ms `.half()`), peak 2.7 GB vs 4.3 GB; DAT-light: 268 ms vs 2246 ms, 1.5 GB vs 2.7 GB.
  DIV2K validation (every 4th image: 25) PSNR 31.03 / 30.99 (DAT-2) / 30.48 (light) portable, as the original;
  kernels 0.02 dB lower. The kernels runner routes only convolutions with >= 64 channels through `cudnn_hacc`
  (narrower ones were slower).

- HAT super-resolution (`hat-x4`, `hat-s-x4`, `real-hat-gan-x4`, restoration; Apache-2.0 code and weights): window
  attention and overlapping cross-attention as one SDPA call each, biases gathered at load; in float16 the last
  group's residual sum is scaled down (overflow). 512x512 HAT x4: 1445 ms kernels, 1596 ms portable (1185 ms compile)
  vs 5152 ms original fp32 (3038 ms `.half()`), peak 2.6 GB vs 10.1 GB; HAT-S: 974 / 1072 ms vs 3872 ms, 2.0 GB vs
  9.5 GB. DIV2K validation (every 4th image: 25) PSNR 31.01 / 30.90 (S, kernels; portable 30.91) / 27.13 (GAN) in
  every tier, as the original. TensorRT fails at 512x512.

- Swin super-resolution (SwinIR, HAT, DAT): `PatchEmbed` returns contiguous tokens (upstream: a transposed view
  that made every residual add strided), and attention inputs with a strided head dimension are copied before SDPA
  (else it fell back to the unfused math path).

- InSPyReNet background removal (`inspyrenet`, `inspyrenet-fast`, matting; MIT code and weights): transparent-
  background's `Remover` (static resize, no LR/HR blending). 1080x1920 image, size 1024: 159 ms portable (86 ms
  compile, 51 ms TensorRT) vs 241 ms original fp32, peak 1.9 GB vs 3.3 GB; fast (384): 45 ms vs 71 ms. DIS5K
  validation (235 images) max F-beta 0.970 / 0.895 (fast) in every tier, as the original. The attention context
  sums and their key / value convolutions stay float32. No kernels runner: `cudnn_hacc` convolutions were slower.

- IS-Net dichotomous segmentation (`isnet-general-use`, `isnet`, matting; Apache-2.0 code and weights): 1080x1920
  image (1024x1024 net): 12.1 ms kernels, 21.0 ms portable (13.1 ms compile, 6.7 ms TensorRT) vs 38.5 ms original
  fp32, peak 0.52 GB vs 1.04 GB. DIS5K validation (235 images) max F-beta 0.962 (general use) / 0.782 in every tier,
  as the original.

- U²-Net salient object segmentation (`u2net`, `u2netp`, `u2net-human-seg`, matting; Apache-2.0 code and weights):
  batch norms folded into the convolutions (float16 range). 1080x1920 image (320x320 net): 8.8 ms kernels, 14.9 ms
  portable (6.2 ms compile, 3.1 ms TensorRT) vs 16.0 ms original fp32, peak 0.26 GB vs 0.50 GB. DIS5K validation
  (every 2nd image: 235) max F-beta 0.527 kernels / portable vs 0.528 original, MAE 0.149 vs 0.148.

- SwinIR super-resolution (`swinir-m-x4`, `swinir-m-x2`, `swinir-m-x4-real`, `swinir-l-x4-real`, restoration;
  Apache-2.0 code and weights): window attention as one SDPA call with the bias gathered at load; in float16 the last
  group's residual sum is scaled down (overflow). 512x512 M x4: 580 ms kernels, 767 ms portable (795 ms compile, 727
  ms TensorRT) vs 3086 ms original fp32 (3497 ms `.half()`), peak 1.4 GB vs 2.8 GB allocated. DIV2K validation (every
  2nd image: 50) PSNR M x4 30.89 kernels / 30.90 portable vs 30.90, M x4 real 26.71 vs 26.71, L x4 real 27.05 / 27.04
  vs 27.04. M x2 has no eval: a whole x2 DIV2K image needs more than 16 GB in every tier.

- SPAN efficient super-resolution (`span-x4`, `span-x2`, restoration; Apache-2.0 code and weights): Conv3XC
  re-parameterised at load. 512x512 x4: 14.6 ms kernels, 24.2 ms portable (13.2 ms compile, 8.3 ms TensorRT) vs
  47.0 ms original fp32 (27.0 ms `.half()`), peak 0.5 GB vs 1.0 GB. DIV2K validation PSNR 30.47 (x4) / 36.20 (x2)
  in every tier, as the original.

- Real-ESRGAN super-resolution (`realesrgan-x4plus`, `realesrgan-x2plus`, `realesrgan-x4plus-anime-6b`; new task
  `restoration`; BSD-3-Clause code and weights): RRDBNet as `RealESRGANer.enhance` (no tiles). 512x512 x4plus:
  402 ms kernels, 632 ms portable (354 ms compile, 273 ms TensorRT) vs 1209 ms original fp32 (631 ms fp16), peak
  1.4 GB vs 5.0 GB. DIV2K validation (100 images, bicubic LR) PSNR 26.64 in every tier, as the original.

- Track-On2 online point tracking (`track-on2`, `track-on-r`, tracking; MIT code and weights, DINOv3 License for the
  ViT-S+ backbone weights): one frame at a time, a transformer decoder over the frame features with a memory of the
  past ones; `track-on-r` is fine-tuned on real videos. 24-frame 480x854 video, 256 queries: `track-on2` 1120 ms
  kernels, 1238 ms portable (compile times out, the TensorRT export fails) vs 2861 ms original fp32 (1953 ms fp16),
  peak 1.6 GB vs 1.3 GB (reserved). TAP-Vid DAVIS (first, 10 videos) AJ 69.65 kernels, 69.69 portable vs 69.60
  original fp32 (69.64 fp16).

- LocoTrack point tracking (`locotrack-b`, `locotrack-s`, tracking; Apache-2.0 code and weights): offline over the
  whole clip, a per-frame match from a cost volume refined with local 4-D correlation and a transformer over the
  frames. 24-frame 480x854 video, 256 queries: `locotrack-b` 178 ms kernels, 190 ms portable (83 ms compile, the
  TensorRT export fails) vs 274 ms original fp32 (203 ms fp16), peak 840 MB vs 1018 MB (reserved). TAP-Vid DAVIS
  (first, 10 videos) AJ 67.29 kernels, 67.31 portable vs 67.19 original fp32 (67.31 fp16).

- YOLOX object detection (`yolox-tiny`, `yolox-s`, `yolox-m`, `yolox-l`, `yolox-x`, detection; Apache-2.0 code and
  weights): anchor-free one-stage CNN with a decoupled head and NMS, 640 x 640 letterbox as upstream. 800x1344 image:
  `yolox-x` 7.82 ms kernels, 11.8 ms portable (11.3 ms compile, 5.28 ms TensorRT) vs 29.8 ms original fp32 (17.2 ms
  fp16), peak 358 MB vs 562 MB (reserved). COCO val2017 (200 images) box mAP 54.60 kernels, 54.62 portable vs 54.64
  original fp32 (54.61 fp16); `yolox-tiny` to `yolox-l` within 0.1 of the original.

- MemFlow optical flow (`memflow`, `memflow-sintel`, `memflow-kitti`, flow; Apache-2.0 code and weights): RAFT-style
  all-pairs correlation with a motion-memory attention in each of its 15 updates; a pair is upstream's first step of a
  video (empty memory). 1080x1920 pair: 865 ms kernels (no correlation volume, 1.0 GB), 964 ms portable (1.6 s
  compile; TensorRT export fails) vs 3.1 s original fp16 (fp32 runs out of memory), peak 1.0 GB kernels and 8.4 GB
  portable vs 15.6 GB (reserved); 375x1242: 141 ms kernels, 144 ms portable vs 314 ms fp32 (256 ms fp16). KITTI 2015
  train (200 pairs) EPE / Fl-all `memflow-kitti` 0.600 / 1.21 % in every tier as the original; `memflow` 4.10 kernels,
  4.11 portable vs 4.11 original.

- RIFE frame interpolation (`rife-4.25`, `rife-4.26`, `rife-4.25-lite`; new task `interpolation`; MIT code and
  weights): Practical-RIFE `IFNet_HDv3`, any timestep in [0, 1], frames zero-padded to a multiple of 128 as upstream.
  1080x1920 pair: 31.4 ms kernels, 36.0 ms portable (44.5 ms compile, 17.6 ms TensorRT) vs 45.3 ms original fp32
  (24.5 ms fp16), peak 1.0 GB vs 1.9 GB. DAVIS 2017 (180 triplets) PSNR 27.13 kernels / portable vs 27.13 original
  fp32 (27.03 fp16); the warps sample in float32.

- GIMM-VFI frame interpolation (`gimm-vfi-r`, `gimm-vfi-r-p`, interpolation; nc: S-Lab License 1.0 code and weights):
  RAFT flow, a continuous motion field and the softsplat synthesis of upstream `GIMMVFI_R`, any timestep in [0, 1],
  frames replicate-padded to a multiple of 32 as upstream. 1080x1920 pair: 1.63 s kernels (the correlation windows on
  the fly, fp16-accumulate decoder convs), 2.62 s portable; the original runs out of memory in fp32 and fp16 (16 GB);
  peak 5.4 GB kernels, 10.4 GB portable (reserved). 480x854: 289 ms kernels, 468 ms portable vs 657 ms original fp32
  (498 ms fp16), peak 1.6 GB vs 4.8 GB. DAVIS 2017 (180 triplets) PSNR 28.94 (`-p` 28.81) in every tier as the
  original.

- EMA-VFI frame interpolation (`ema-vfi`, `ema-vfi-small`, `ema-vfi-t`, `ema-vfi-small-t`, interpolation; Apache-2.0):
  upstream `MultiScaleFlow` with the inter-frame attention backbone, the `-t` checkpoints for any timestep, frames
  replicate-padded to a multiple of 32 as upstream; `tta` option as upstream `fast_TTA`. 1080x1920 pair (`ema-vfi`):
  207 ms kernels, 234 ms portable vs 502 ms original fp32 (296 ms fp16); peak 3.2 GB portable vs 6.4 GB (reserved).
  DAVIS 2017 (180 triplets) PSNR 27.67 / 27.44 / 29.07 / 28.65 in every tier as the original.

- FILM frame interpolation (`film`, interpolation; Apache-2.0): the Style `film_net` as dajes/frame-interpolation-pytorch
  ports it (the release TorchScript weights load into plain modules), frames zero-padded to a multiple of 64 as
  upstream; both directions run in one batch, the flows and warps in float32 (warps as row gathers). 1080x1920 pair:
  444 ms kernels (fp16-accumulate convs, CUDA graph), 528 ms portable vs 872 ms original fp32 (464 ms fp16, whose
  float16 warp grid costs 0.17 dB); peak 5.1 GB portable vs 7.2 GB fp32 (reserved). DAVIS 2017 (180 triplets) PSNR
  27.63 portable / kernels vs 27.63 original fp32 (27.46 fp16).

- New task `fastforks.retrieval` (image retrieval / visual place recognition): one unit-length global descriptor per
  image, `top_k` (exact cosine top-k on the GPU, chunked) and `pairs` (image pairs for 3-D reconstruction).

- MegaLoc place recognition (`megaloc`, retrieval; MIT code and weights): DINOv2 ViT-B with optimal-transport
  (Sinkhorn) pooling, an 8448-d descriptor. 480x640 image: 4.26 ms kernels, 5.29 ms portable (4.27 ms compile, 3.21 ms
  TensorRT) vs 14.6 ms original fp32 (9.68 ms autocast; `half()` fails in the authors' code), peak 508 MB vs 944 MB.
  St Lucia recall@1 100.0 for all modes and the original.

- BoQ, Bag-of-Queries place recognition (`boq-dinov2`, retrieval; MIT code and weights): DINOv2 ViT-B with learned
  queries, a 12288-d descriptor. 480x640 image: 2.84 ms kernels, 5.73 ms portable (3.89 ms compile, 2.73 ms TensorRT)
  vs 13.5 ms original fp32 (7.44 ms `half()`), peak 256 MB vs 430 MB. St Lucia recall@1 99.86 for all modes and the
  original. The ResNet-50 variant is not ported.

- SAMURAI motion-aware tracking (`samurai` option of the `sam2.1-hiera-*` cards, `video`; Apache-2.0 code, the SAM 2.1
  weights): a Kalman filter on each object's mask box picks among the multimask outputs once stable (weighted with the
  predicted IoU, `kf_score_weight` 0.25, 0.15 for large) and the memory bank keeps the confident frames; several
  objects at once. LaSOT subset (6 videos, 10.5k frames, base-plus fp16): AUC 73.58 kernels / 76.93 portable vs 73.73
  original SAMURAI (portable recovers the target on mouse-8; without it 81.20 / 81.19 vs 81.37), 52.5 ms per frame
  kernels, 59.2 ms portable vs 90.9 ms original.

- Multi-object tracking (`detection.ByteTracker`, `detection.track_objects(classes=)`; MIT, after ByteTrack): ByteTrack's two-stage
  association of per-frame detections (D-FINE / RT-DETR / RF-DETR results or `[N, 5]` arrays), batched Kalman filter
  (`shared/box_kalman`, also for SAMURAI) and an exact linear assignment without scipy. MOT17 train with D-FINE-X
  person detections: identical tracks to the official ByteTrack (0 id differences in 5316 frames, boxes within
  1.2e-4 px; HOTA 39.40 / MOTA 33.05 / IDF1 46.23 both), 1.10 ms per frame on the CPU (official 1.27 ms); with the
  detector 11.5 ms per 1080p frame kernels (20.0 ms portable).
- New task `fastforks.calibration` (single-image camera calibration): the pinhole intrinsics `[3, 3]` and the
  vertical field of view, plus gravity, roll and pitch where the model estimates them.

- GeoCalib (`geocalib-pinhole`, calibration; Apache-2.0 code, CC-BY-4.0 weights): MSCAN-L encoder with up / latitude field
  heads and a Levenberg-Marquardt fit of the camera and gravity. 1080x1920 image: 82.5 ms kernels, 82.3 ms portable
  (73.1 ms compile; TensorRT export fails on the LM fit) vs 124.9 ms original fp32 (106.2 ms autocast), peak 342 MB vs
  658 MB. LaMAR2k AUC@5 roll / pitch / vFoV 92.6 / 76.8 / 41.6 for all modes and the original. The Hamburger heads'
  NMF starts from fixed bases (upstream: new random ones per call); no uncertainty estimate.

- AnyCalib (`anycalib-pinhole`, calibration; Apache-2.0 code and weights): DINOv2 ViT-L/14 with a light DPT decoder
  predicting one ray per pixel, then a linear pinhole fit and 10 Gauss-Newton steps. 1080x1920 image: 21.3 ms kernels,
  29.4 ms portable (25.5 ms compile; TensorRT export fails on the fit) vs 58.5 ms original fp32 (38.4 ms autocast), peak
  816 MB vs 1372 MB. LaMAR2k vFoV AUC@5 51.5 for all modes and the original. The fit runs batched in float32; a failed
  fit gives NaN (no RANSAC); pinhole only, intrinsics and vertical FoV (no gravity).

- LW-DETR real-time detection (`lw-detr-tiny-coco` ... `lw-detr-xlarge-coco`, detection; Apache-2.0 code and
  weights): ViT encoder with a multi-level projector and a deformable DETR decoder, the authors' PostProcess.
  800x1344 image, tiny: 2.2 ms kernels, 7.4 ms portable (3.0 ms compile, 1.0 ms TensorRT) vs 20.4 ms original fp32
  (16.4 ms fp16); xlarge 9.4 ms kernels vs 45.7 ms. COCO val2017 (every 20th) box mAP tiny 49.0 kernels / 48.8
  portable vs 49.1 original, large 60.7 / 61.0 vs 60.7. BatchNorms are folded before float16 (some overflow it).

- MM-Grounding-DINO open-vocabulary detection (`mm-grounding-dino-tiny`, `mm-grounding-dino-base`, detection;
  Apache-2.0 code and weights): the Grounding DINO family with a scaled, biased class head and unshared decoder heads.
  800x1344 image: base 160 ms portable (132 ms compile) vs 345 ms original fp32 (233 ms fp16), peak 1.6 GB vs 2.7 GB;
  COCO val2017 (every 20th, zero-shot) box mAP tiny 54.9 vs 55.2, base 56.9 vs 57.1 original. TensorRT export fails.

- Checkpoint loads keep the checkpoint's value of every weight a model class ties (`untie_to_checkpoint` in
  `shared/seginfer`): transformers 5.19 ties MM-Grounding-DINO's per-layer decoder heads to layer 0 and silently
  dropped the trained heads of layers 1-5. A load now raises if any loaded value still differs from the checkpoint.

- RoMa dense matching (`romav1`, matching task; MIT code and weights, Apache-2.0 DINOv2 weights): RoMa outdoor,
  one direction per call, DINOv2 ViT-L/14 coarse features + VGG19 fine features, 560 / 864 squares as upstream's
  defaults. 768x1024 pair: 356 ms kernels, 376 ms portable (float16) vs 583 ms original fp32 (386 ms fp16), peak 1.7
  GB vs 4.5 GB; compile times out, the TensorRT export fails. MegaDepth-1500 (672 / 1344, upstream's benchmark)
  AUC@5/10/20 62.36/76.42/86.21 kernels, 62.61/76.63/86.37 portable vs 62.59/76.61/86.28 original fp16.

- StableNormal turbo surface normals (`stablenormal-turbo`, depth task, normals only; Apache-2.0 code and weights):
  one-step YOSO v0.3 on a Stable Diffusion 2 UNet with a ControlNet image encoder, seeded noise. 994x1482 image:
  180 ms kernels, 289 ms portable (238 ms compile) vs 613 ms original fp32 (299 ms fp16), peak 3.0 GB vs 7.9 GB;
  iBims-1 normals mean angle 17.46 deg for all modes and the original. TensorRT build times out.

- LoFTR semi-dense matching (`loftr-outdoor`, `loftr-indoor`, matching; Apache-2.0 code, the authors' weights
  inherit it): grayscale coarse-to-fine transformer matching, matches as keypoints plus index pairs. 768x1024 pair:
  242 ms portable (176 ms compile) vs 242 ms original fp32 (no fp16 in upstream), peak 1.7 GB vs 1.9 GB;
  MegaDepth-1500 (every 10th) AUC@5/10/20 52.1/71.0/83.3 vs 53.8/71.8/83.7 original. TensorRT export fails.

- DeDoDe v2 sparse matching (`dedode-v2-b`, `dedode-v2-g`, matching; MIT code and weights, DINOv2 of -G
  Apache-2.0): detector v2 + descriptor B or G, 10000 keypoints on a 784 x 784 square, dual-softmax matches as
  keypoints plus index pairs. 768x1024 pair: `dedode-v2-b` 247 ms portable (164 ms compile) vs 561 ms original fp32
  (318 ms fp16), peak 1.8 GB vs 3.3 GB; MegaDepth-1500 (every 10th) AUC@5/10/20 54.6/71.8/83.1 vs 57.3/71.6/82.5
  original fp16. TensorRT export fails (data-dependent match counts).

- AllTracker dense point tracking (`alltracker`, `alltracker-tiny`, tracking task; MIT code and weights): every pixel
  of a query frame tracked offline through the video as long-range flow (384 x 512 internally, as upstream's
  evaluation). 24-frame 480x854 video, 256 queries: `alltracker` 221 ms kernels, 391 ms portable (284 ms
  compile; the TensorRT export fails) vs 788 ms original fp32 (485 ms fp16), peak 1.1 GB vs 2.5 GB; TAP-Vid DAVIS
  (first) AJ 64.15 kernels, 64.14 portable vs 64.17 original.

- AnySplat feed-forward Gaussian splatting (`anysplat`, multiview; MIT code and weights, VGGT License for the VGGT
  copy): unposed, uncalibrated views to cameras, depth and `result.gaussians` (`.save("scene.ply")`), voxel-fused as
  upstream. 8 views 336x518: 364 ms kernels, 504 ms portable (427 ms compile, 314 ms TensorRT) vs 1769 ms original
  fp32 (741 ms bf16), peak 5.2 GB vs 7.6 GB. DTU (5 scans, median-scaled) AbsRel 0.0108 for kernels, portable and the original.

- DepthSplat feed-forward Gaussian splatting (`depthsplat-small-re10k`, multiview; MIT code and weights): posed,
  calibrated views with a depth range to depth and `result.gaussians`. The network is not scale invariant; the scene
  is scaled to near = 1 (upstream's RealEstate10K bounds) and back. 8 views 336x518: 120 ms kernels, 119 ms portable,
  82 ms compile, 86 ms TensorRT vs 177 ms original fp32 (127 ms fp16), peak 5.7 GB vs 5.8 GB. DTU (5 scans,
  calibrated) AbsRel 0.0974 kernels vs 0.0992 original fp32 (0.0974 fp16).

- TAPIR and BootsTAPIR point tracking (`bootstapir`, `tapir`, tracking task; Apache-2.0 code and weights): offline,
  the whole video per call (256 x 256 internally, as upstream). 24-frame 480x854 video, 256 queries: `bootstapir`
  191 ms kernels, 240 ms portable (float16) vs 396 ms original fp32 (243 ms fp16), peak 0.77 GB vs 0.83 GB;
  TAP-Vid DAVIS (first) AJ 62.27 kernels, 62.29 portable vs 62.27 original. Shared fused-conv ops now reject
  non-float16 operands instead of reading them as float16.

- TAPNext point tracking (`tapnext`, `tapnext-pp`, new `tracking` task; Apache-2.0 code and weights): `model(video,
  queries)` returns `tracks` `[T, Q, 2]` and `visible` `[T, Q]` for `(t, x, y)` queries, online one frame at a time
  as upstream. 24-frame 480x854 video, 256 queries: 382 ms kernels, 529 ms portable vs 1541 ms original fp32;
  TAP-Vid DAVIS (first) AJ 66.56 kernels vs 66.55 original.

- SAM 2.1 video (`video` of `sam2.1-hiera-*`; Apache-2.0 code and weights): objects prompted on the first frame
  (points, boxes or masks) are followed through a video with the original memory attention / memory encoder.
  Tiny on DAVIS 2017 val (480p): 59 ms/frame portable, 63 ms kernels vs 282 ms original fp32 (90 ms fp16), peak
  1.3 GB vs 2.1 GB; J&F 87.53 portable, 87.54 kernels and original.

- ViTMatte trimap matting (`vitmatte-s`, `vitmatte-b`; Apache-2.0 code and weights): `model(image, trimap=...)`
  returns the alpha; ViTDet backbone on image + trimap, conv detail-capture decoder. 1080x1920: `vitmatte-s` 84 ms
  kernels, 102 ms portable (55 ms TensorRT) vs 274 ms original fp32 (140 ms fp16), peak 1.4 GB vs 5.0 GB; `vitmatte-b`
  147 ms kernels (108 ms TensorRT) vs 552 ms (257 ms). AIM-500 SAD 13.72 / MSE 12.18 (`vitmatte-b` kernels, 500
  images), every 5th image equal to the original for all tiers.
- BEN2 matting / background removal (`ben2`; MIT code and weights): Swin v1 Base on the whole image plus four
  full-resolution patches, merged by multi-view cross-attention. 1080x1920: 173 ms kernels, 184 ms portable (58 ms
  TensorRT, 103 ms compile) vs 318 ms original fp32 (201 ms fp16). DIS-VD MAE 0.0403 / max F-beta 0.900 (kernels,
  470 images), every 2nd image equal to the original for all tiers.
- BiRefNet matting / background removal (`birefnet`, `birefnet-lite`, new `fastforks.matting` task; MIT code and
  weights): alpha `[H, W]` in [0, 1] at the input size; shared Swin v1 encoder (`fastforks.shared.swin_v1`). 1080x1920:
  `birefnet` 214 ms kernels (88 ms TensorRT) vs 382 ms original fp32 (234 ms fp16); `birefnet-lite` 59 ms vs 123 ms
  (75 ms). DIS-VD MAE 0.0325 / max F-beta 0.9074 (`birefnet` kernels, 470 images), every 2nd image equal to the
  original for all tiers.
- Video Depth Anything (`video-depth-anything-s`, `video-depth-anything-metric-s`, depth task; Apache-2.0 code and
  weights, Small only): a whole video per call (`[L, 3, H, W]`), windows of 32 frames with the upstream keyframe
  alignment. 88-frame 480x640 video: 9.9 ms per frame kernels vs 57.5 ms original fp32 (43.0 ms fp16); TUM RGB-D
  (3 sequences, first 110 frames) AbsRel 0.0549 kernels and original.

- Grounding DINO open-vocabulary detection (`grounding-dino-tiny`, `grounding-dino-base`; Apache-2.0 code and
  weights): class names as `text`, shared BERT tokenizer. Portable only. Tiny at 800x1344: 138 ms vs 274 ms original
  fp32 (199 ms fp16); COCO val2017 (every 10th) box mAP 51.14 vs 51.08 original.

- OWLv2 open-vocabulary detection (`owlv2-b16`, `owlv2-l14`; Apache-2.0 code and weights): `model(image,
  text=[...])` detects the given class names (default: the 80 COCO names; `model.open_vocabulary`); shared CLIP
  tokenizer. B/16 at 800x1344: 23.8 ms kernels vs 190 ms original fp32 (92 ms fp16); COCO val2017 (every 10th) box
  mAP 46.14 kernels and original.

- DEIM detection (`deim-{n,s,m,l,x}-coco`, in the `dfine` family; Apache-2.0 code and weights): the D-FINE
  network with SiLU decoder MLPs and the authors' checkpoints, on `portable` and `kernels`. L at 800x1344: 8.7 ms
  kernels vs 30.5 ms original fp32; COCO val2017 (every 10th) box mAP 54.67 kernels and original.

- Lotus normals (`lotus-normal-g-v1-1`, `lotus-normal-d-v1-1`, depth task, `normals` output; Apache-2.0): one step
  on the shared Stable Diffusion 2 UNet / VAE. 994x1482: 164 ms kernels vs 552 ms original fp32 (344 ms fp16);
  NYUv2 normals mean angular error 16.61 deg (Lotus-G kernels), first 100 images 16.815 kernels vs 16.815 original.
- Marigold normals LCM (`marigold-normals-lcm-v0-1`, depth task, `normals` output; Apache-2.0): one LCM step on the
  shared Stable Diffusion 2 UNet / VAE (`fastforks.shared.sd2`, also used by Marigold depth). 994x1482: 167 ms kernels vs
  557 ms original fp32 (280 ms fp16); NYUv2 normals mean angular error 18.46 deg kernels vs 18.45 original fp32.
- LightGlue sparse matching (`aliked-lightglue`, `disk-lightglue`; Apache-2.0, ALIKED BSD-3-Clause):
  `model(image1, image2)` returns `keypoints1`, `keypoints2`, index `pairs` and `scores` (the form
  `pycolmap.match_from_pairs` takes). Portable only (data-dependent keypoint counts). 768x1024: ALIKED 48.4 ms
  (29.5 ms with torch.compile) vs 41.2 ms original; DISK 116 vs 117 ms. MegaDepth-1500 AUC@5 50.7 (ALIKED).
- XFeat sparse matching (`xfeat`, `xfeat-lighterglue`; Apache-2.0): mutual nearest neighbours or LighterGlue
  (shared LightGlue). Portable only. 768x1024: 8.4 ms (5.7 ms compiled) vs 8.2 ms original; LighterGlue 22.5 vs
  22.4 ms. MegaDepth-1500 AUC@5 26.2 (`xfeat`), 39.7 (`xfeat-lighterglue`).

- MEMFOF optical flow (`memfof`, `memfof-kitti`, `memfof-sintel`, `memfof-spring`; BSD-3-Clause): portable and kernels (a 1024-channel
  `raft_flow` correlation lookup). 1080p: 427 ms kernels vs 1035 ms original fp32 (531 ms fp16); KITTI 2015 train
  EPE 10.89 / Fl 27.07 %. Two-frame API: the first frame is repeated as MEMFOF's previous frame.

- RF-DETR detection (N, S, M, L) and RF-DETR Seg (N, S, M, L, XL, 2XL; Apache-2.0 code and weights): boxes,
  labels, scores and instance masks without NMS, on `portable` and `kernels` (fastbb backbone). M at 800x1344:
  4.4 ms kernels vs 13.5 ms original fp32; COCO val2017 box mAP 54.51 kernels vs 54.53 original.

- New task `fastforks.matching`: dense matching. `model(image1, image2)` returns `warp` `[B, 2, H1, W1]` (each
  pixel of image1 in pixels of image2) and `certainty` `[B, H1, W1]`. RoMa v2 (`romav2`) on `portable` (bf16 on
  CUDA, as upstream) and `kernels` (one-pass local correlation): 412 ms kernels, 552 ms portable vs 741 ms original
  bf16 at 768x1024, with 2.9 instead of 10.1 GiB reserved.

- TensorRT export: bf16 transposed convolutions with stride == kernel (TensorRT has no bf16 deconvolution tactic)
  are rewritten as a 1x1 convolution plus DepthToSpace.

- Add FlowFormer Small optical flow: Chairs, Things and Sintel checkpoints with permissive code notices.

- Add FlowSeek-T optical flow: mixed-data, FlyingThings and FlyingThings without TartanAir checkpoints.

- Add GMFlow optical flow: nine scale-one, scale-two and recurrent-refinement checkpoints.

- Add NeuFlow v2 optical flow: mixed-data, Sintel and FlyingThings checkpoints with portable inference.

- RTMO bottom-up pose (t, s, m, l; Apache-2.0): `model(image)` finds people and their 17 COCO keypoints
  without person boxes, on `portable` and `kernels`. Includes measured original fp32/fp16, compile and TensorRT
  timings, GPU goldens, and full COCO val2017 accuracy with a matched original-code subset comparison.

- New task `fastforks.flow`: optical flow. `model(image1, image2)` returns `flow` `[2, H, W]` float32 (dx, dy in
  pixels of the input, from image1 to image2). RAFT (torchvision's weights: `raft-large`, `raft-large-things`,
  `raft-large-kitti`, `raft-small`) on `portable` and `kernels`, with the load option `iters` (refinement steps,
  default 12). RAFT on `kernels` builds no correlation volume (the lookup computes it on the fly from a pooled
  feature pyramid, O(HW) memory): about 2x portable fp16 at KITTI size, 3.6x at 1080p with 370 instead of 8400 MiB.
- New task `fastforks.pose`: top-down 2D human pose. `model(image, boxes=person_boxes)` returns the keypoints with
  scores per person (boxes from `fastforks.detection` or ground truth): 17 COCO body keypoints, or 133 whole-body
  ones (body, feet, face, hands) for DWPose.
- ViTPose and ViTPose++ (6 variants: base-simple, base, plus-small, plus-base, plus-large, plus-huge) and RTMPose
  (t, s, m, l at 256x192; m and l at 384x288), plus the DWPose whole-body weights for RTMPose (t, s, m, l at
  256x192; l at 384x288).
- Pose on `kernels` runs under CUDA graphs. RTMPose has the load option `flip_test` (average with the mirrored crop,
  two network passes).
- New detector RTMDet (OpenMMLab, Apache-2.0): `rtmdet-tiny-coco`, `-s-`, `-m-`, `-l-`, `-x-coco` (80 COCO classes,
  640 x 640) and the person detectors of the RTMPose project, `rtmdet-nano-person` (320 x 320) and `rtmdet-m-person`,
  on `portable` and `kernels`. Their boxes feed `fastforks.pose` directly.
- New classifier ConvNeXt (Meta's V1 weights from timm, Apache-2.0): tiny, small, base and large, each trained on
  ImageNet-1k (`convnext_base.fb_in1k`) and on ImageNet-22k fine-tuned on ImageNet-1k at 224
  (`convnext_base.fb_in22k_ft_in1k`) and 384 (`..._384`), on `portable` and `kernels`.
- New classifier RepViT (the authors' distilled ImageNet-1k weights from timm, Apache-2.0): `repvit_m0_9`, `m1_0`,
  `m1_1`, `m1_5` and `m2_3`, each with the 300- and the 450-epoch weights (`repvit_m1_1.dist_450e_in1k`), on
  `portable` and `kernels`. The re-parameterisable branches are fused at load.
- New classifier TinyViT (Microsoft's weights from timm, Apache-2.0): `tiny_vit_5m_224`, `tiny_vit_11m_224` and
  `tiny_vit_21m_224` (`.dist_in22k_ft_in1k`), the 21M one also at 384 and 512, on `portable` and `kernels`.
- New classifier SHViT (the authors' weights from timm, MIT): `shvit_s1.in1k` to `shvit_s4.in1k` (S4 at 256), on
  `portable`.
- New classifier HGNetV2 (PaddleClas' SSLD weights from timm, Apache-2.0): `hgnetv2_b0.ssld_stage2_ft_in1k` to
  `hgnetv2_b6.ssld_stage2_ft_in1k`, on `portable`.
- New classifier StarNet (the authors' weights from timm, Apache-2.0): `starnet_s1.in1k` to `starnet_s4.in1k`, on
  `portable` and `kernels`; explicit CNN dispatch folds BatchNorm despite timm naming its blocks `Block`.
- New classifier EfficientFormerV2 (Snap Research's weights from timm, Apache-2.0): `efficientformerv2_s0`, `_s1`,
  `_s2` and `_l` (`.snap_dist_in1k`), on `portable`.
- New classifier EfficientFormer (Snap Research's weights from timm, Apache-2.0): `efficientformer_l1`, `_l3` and
  `_l7` (`.snap_dist_in1k`), on `portable`.
- New classifier CoAtNet (timm's own `rw` weights, Apache-2.0): `coatnet_nano_rw_224.sw_in1k` to
  `coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k` (10 checkpoints), on `portable`.
- New classifier FocalNet (the authors' weights from timm, MIT): `focalnet_tiny_srf.ms_in1k` to
  `focalnet_base_lrf.ms_in1k` (6 checkpoints), on `portable`.
- New classifier DaViT (the authors' weights from timm, Apache-2.0): `davit_tiny.msft_in1k`, `davit_small.msft_in1k` and
  `davit_base.msft_in1k`, on `portable`.
- New segmentation family SegNeXt (the MMSegmentation ADE20K checkpoints, Apache-2.0): `segnext-mscan-t-ade20k`, `-s`,
  `-b`, `-l`, on `portable`. The head's matrix factorisation starts from fixed bases, so results repeat (upstream
  draws random ones per call).
- New feature backbones: SigLIP 2, CLIP / OpenCLIP, Perception Encoder and C-RADIOv3.
- New feature backbone: TIPSv2 (B/14, L/14 image encoders; the DINOv2 kernel path).
- New feature backbone ConvNeXt (Meta's V1 ImageNet-22k weights from timm, Apache-2.0): `convnext_tiny.fb_in22k`,
  `convnext_small.fb_in22k`, `convnext_base.fb_in22k`, `convnext_large.fb_in22k`, on `portable` and `kernels`.
  `last_hidden_state` is the stride-32 map of the last stage as tokens (no prefix token), `pooler_output` the
  normalised mean. The maps of the earlier stages are not returned.
- New depth models: Depth Anything V2 Metric (Hypersim indoor, max 20 m; Virtual KITTI outdoor, max 80 m; each S, B,
  L), which return metric `depth` in metres, and Distill-Any-Depth (S, B, L; relative `inverse_depth`, Apache-2.0
  weights), on `portable` and `kernels`.
- New promptable-segmentation family EfficientViT-SAM (MIT Han lab, Apache-2.0 code and weights):
  `efficientvit-sam-l0`, `-l1`, `-l2` (512 input) and `-xl0`, `-xl1` (1024 input), on `portable` and `kernels`.
  Same call and prompts as SAM (points, boxes, masks). On the RTX 5060 Ti the full call with one point takes
  4.4 ms (L0) to 15.3 ms (XL1) on `kernels`, against 26.9 and 72.6 ms for the original in float32.
- Fix: the `kernels` conv optimizer no longer hands a depthwise convolution followed by GELU to the `fvm_r3`
  kernel, which has no GELU (EfficientViT-SAM is the first model with the pattern in its fused graph).
- New promptable-segmentation family HQ-SAM (ETH Zurich, Apache-2.0 code and weights): `sam-hq-vit-b`, `-l`, `-h`,
  on `portable` and `kernels`. SAM's ViT encoder and decoder plus a small HQ head; one call returns one mask per
  prompt (SAM's best mask plus the HQ mask, as upstream's default). Same call and prompts as SAM. On the RTX 5060 Ti
  the full call with one point takes 36.8 ms (B) to 143.5 ms (H) on `kernels`, against 172 and 738 ms for the
  original in float32.
- New promptable-segmentation family MobileSAM (Kyung Hee University, Apache-2.0 code and weights): `mobile-sam`, on
  `portable` and `kernels`. SAM's prompt encoder and mask decoder with a small TinyViT image encoder (1024 input).
  Same call and prompts as SAM. On the RTX 5060 Ti the full call with one point takes 6.9 ms on `kernels`, against
  30.3 ms for the original in float32; COCO mIoU is the original's (51.53 best of 3).
- Fix: the ONNX export of EfficientViT-SAM no longer produces NaN. The exporter dropped the `+ 1e-15` of the linear
  attention's division as a no-op, so zero sums gave 0 / 0 in ONNX Runtime and TensorRT; the epsilon is now a tensor
  the exporter keeps. Torch results are unchanged. The fp16 TensorRT engine is finite but misses the golden
  tolerance (fp16 sums in the wide 1x1 convolutions); an engine of the model loaded with `dtype="float32"` matches.

## 0.1.1

Fixes and faster kernels. No new models.

- `kernels` is faster on GPUs that run fp16 tensor-core math with fp32 accumulation at full rate (NVIDIA L4, A10,
  A10G, L40S, A100, RTX PRO 6000): the DPT kernels (new `dpt_fused` build) use larger tiles for the deep layers and
  a tanh GELU there. Depth Pro and UniK3D keep the exact GELU. GeForce cards run as before.
- Marigold on `kernels` runs GroupNorm and SiLU on the channels-last map, without layout copies. The MoGe-3 refiner
  runs in fp16 on CUDA. RT-MonSter++ and CFNet on `kernels` no longer fall into slow paths on datacenter cards.
- TensorRT: the FoundationStereo cost volumes export without per-disparity loops. `c-fast-foundationstereo` at
  994 x 1482 on the RTX 5060 Ti takes 156 ms instead of 449 ms; the output is within fp16 rounding of `portable`.
- The fp16 overflow guard of the attention kernels syncs with the host once per model call instead of once per
  launch, which shortens the first calls of every guarded model. It also checks the warm-up before a CUDA graph is
  captured, so a graph never records a variant that overflows.
- Fix: in models with several attention launchers (`vggt-1b`, `depth-pro`), a launcher could run out of checked
  launches after reruns and stay unchecked.
- Fix: `Model.compile()` on segmentation models compiled the resize into the class maximum, three times slower than
  eager (SegFormer). The label step now runs eagerly inside the compiled model.
- Fix on Apple MPS: `unproject` and the stereo cameras move points to the CPU before float64 maths, and `save()` /
  `save_scene()` apply the `max_depth` and mask filters on the points' device.
- SAM 3, DINOv3, DINOv3 ConvNeXt and VGGT-Omega are validated on Apple MPS in fp32 and fp16 (`portable`).
- `fastforks download` no longer stops at the first model or file it cannot fetch (a gated repo without access, a
  host that is down). It fetches everything else, lists the failures as `MISSING` lines and exits with code 1.
- Changed: the weight files of Depth Anything 3 and MoGe have unique names (`DA3-LARGE-1.1/model.safetensors`,
  `moge-3-vitl/model.pt`) instead of `model.safetensors` / `model.pt` for every variant. A local weights folder
  (`FASTFORKS_WEIGHTS_PATH`) can now hold all variants; files placed there by hand under the old names must be moved.
- Docs: speed surveys per device (Apple M1 Pro, NVIDIA L4, A10, A10G, L40S, A100, RTX PRO 6000) and accuracy
  against the original code for depth, stereo, segmentation, detection, promptable segmentation, features,
  classification and multi-view depth.

## 0.1.0

First release.

- 174 models in eight tasks: stereo, depth, classification, segmentation, features, promptable segmentation,
  detection and multi-view depth.
- Two backends per model: `portable` (plain PyTorch, runs on CPU, any CUDA GPU and Apple MPS) and `kernels` (custom CUDA kernels
  for NVIDIA GPUs of compute capability 8.0 or newer; Metal kernels for some families on Apple silicon). `mode="auto"` picks kernels where they run and the recorded measurements prefer them.
- Typical speed-up of kernels over portable: median 1.9x across the models and sizes measured, a quarter at 2.5x or more, best 10x (small classifiers at batch 1). Speed and memory per model are in the
  [benchmarks](docs/benchmarks.md) and the [overview](docs/overview.md).
- Weights are downloaded from the authors' hosts at pinned revisions and checked by SHA-256; every model carries its
  code licence, weights licence and commercial-use status.
- `pip install fastforks` installs everything (every model, timm, torchvision, transformers, ONNX export).
  `pip install fastforks-core` is the lean install with every model whose code is permissive; `[nc]` adds the models
  with non-commercial or GPL code, `[libs]` the optional libraries. Non-commercial weights are downloaded only with
  `FASTFORKS_NONCOMMERCIAL=1`, in every install.
- ONNX and TensorRT export of the portable backend, stereo geometry (rectification, point clouds), command line
  (`list`, `info`, `bench`, `export`, `download`, `doctor`, `env`, `stereo run`).
