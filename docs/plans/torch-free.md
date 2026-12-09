# Torch-free MLX runs

2026-11-27. Goal: a Mac install that runs MLX without PyTorch. Step 1 (this plan, done for the first family):
torch stays a dependency, but an MLX run on a warm conversion cache never imports it and can return NumPy arrays.
Step 2 (later): torch an optional extra on macOS, NumPy results the default without it, a torch-free `.pth` reader.

## Design (step 1)

- **Lazy torch** (`fastforks._core.lazy`): the modules on the path `fastforks.<task>` / `load` -> mode selection ->
  MLX port -> result refer to torch through `lazy("torch")` (a module stand-in that imports torch on first attribute
  use) under `if TYPE_CHECKING: import torch`. Torch modes pay the import where they used to (at load); module-level
  torch constants became dtype names, deferred class factories (`Forward`, result `nn.Module`s made on first use via a
  module `__getattr__`) or string aliases. `after_import("torch", step)` runs the `add_safe_globals` registrations of
  the result types when someone imports torch. Packages whose `__init__` re-exported torch modules (e.g.
  `fastforks.shared.depth_anything_v2`) are PEP 562 lazy: the torch half moved to `_torch.py`, the MLX half imports
  without it.
- **Array runners** (`Runner.arrays = "numpy"`): a runner that computes on NumPy arrays. Its load runs with
  `Context.device = fastforks._core.arrays.HOST`: no torch device, no `deferred_init` / default-dtype guard, no MLX
  plan cache (`mlx_plan_cache` is for exported graphs), and `Model._arrays` set. The task API then decodes inputs
  with `to_rgb_batch(image, HOST)` (float32 `[B, 3, H, W]` NumPy; torch tensors are accepted when torch is in
  `sys.modules`, never imported to check), and the shared helpers (`_check_size`, `_batched` via `arrays.cat`,
  `_check_outputs`, the result types) work on either container.
- **Outputs** (`fastforks._core.arrays`): `model(..., outputs="numpy" | "torch")` per call,
  `fastforks.set_outputs(...)` / `get_outputs()` process-wide, `FASTFORKS_OUTPUTS` at start-up. Every result type
  (`MapOutputs`, `NumpyOutputs`, instances, boxes, tracks, ...) converts field by field with `arrays.convert`; NumPy
  from an MLX array is `np.asarray(mx)` (zero copy). The default is `outputs_default()`, which returns `"torch"`;
  step 2 changes its one line to `"numpy" if imported/installed torch is missing else "torch"`.
  An array runner with torch outputs gives CPU tensors via `torch.from_numpy` (zero copy) or MPS tensors where the
  MLX port stands in for `device="mps"`, as before.
- **Bit-exact torch maths without torch** (`fastforks.shared.mlx_resize`): the ports that resized with torch's CPU
  `F.interpolate` around the MLX network now run the same arithmetic in Metal kernels (`metal::precise::fma`, taps
  and weights computed on the host in float32 as torch does): bicubic (`align_corners=False`, optionally fused with
  the mean / std normalisation) and bilinear `align_corners=True` (torch's generic kernel, and its channels-last
  kernel for outputs with `OH + OW <= 128`). `bicubic_host` covers tables (DINOv2's position embedding by scale
  factor). Checked bit for bit against torch on random inputs (C = 1, 3, 4, 5; up- and down-sampling; tables) and on
  the DAv2 input sizes. The cubic weights follow torch's rounding step by step: the fourth weight takes `1 - t`, then
  adds 1 (computing `2 - t` directly differs in the last bit for some `t`, which changed DAv2 inputs at 320 x 240).
  Not covered: torch's single-thread 3-channel bilinear case (`torch.get_num_threads() == 1`).
- **Guards** (`tests/test_torch_free.py`): a meta-path finder that fails and records every torch / torchvision /
  triton import (so an `except ImportError` cannot hide one). Fast, no GPU: importing `fastforks` and every task
  package; the load API (`set_outputs`, `list_models`, `model_card`); each registered ref's model module, whose MLX
  runners must all be array runners. GPU (`-m mlx`): each registered ref per MLX mode and dtype, warm cache, NumPy
  outputs, in a subprocess that cannot import torch, against its golden (`test_golden._check`). The registry
  `TORCH_FREE` (task -> refs) grows as families are ported.

## Families

Torch-free (warm cache, NumPy or torch outputs):

| Family | Refs | MLX modes | Notes |
|---|---|---|---|
| D-FINE / DEIM / RT-DETRv2 (`detection/models/{dfine,rtdetrv2}`) | all variants | portable, kernels | built from the cached skeleton (`mlx_skeleton`: `freeze` stores the module structure with the cache, `thaw` rebuilds it as `Node` / `Shape`); `deim-s-coco` warm first result 0.33 s, 165 MB (was 1.1-1.4 s, 362-408 MB) |
| Depth Anything V2 (`depth/models/depth_anything_v2`) | all 12 variants (relative, metric Hypersim / VKITTI, Distill-Any-Depth) | portable, kernels | input bicubic + normalisation and output bilinear in `mlx_resize`, bit-identical to the torch-CPU resizes it replaced |
| Optical flow: RAFT, FlowFormer, FlowSeek, MegaFlow, WAFT, MEMFOF, MEMFlow, NeuFlow v2, ReCoVEr, SEA-RAFT, GMFlow (`flow/models/*`) | one ref each (`TORCH_FREE["flow"]`) | portable | `flow/_mlx.py` (`MlxFlow`, `twin_context`) builds the net from the skeleton, `Params` in `params.py`, weights through `mlx_port.tensor`; core pads/scales on NumPy (`scale_host`, `pad_to_host`); every flow family is done (GMFlow's window gathers are NumPy in `windows.py`) |
| Stereo: all families (GREAT-IGEV, BridgeDepth, CAS-GWCNet, CFNet, GWCNet, HITNet, NMRF, PSMNet, MonSter and ++, DEFOM, WAFT, FoundationStereo, IGEV / selective / ++, AANet, DLNR, RAFT-Stereo, CREStereo) (`stereo/models/*`) | one ref each (`TORCH_FREE["stereo"]`) | portable (+ kernels where the family has them) | `stereo/_mlx.py` (`MlxStereo`, `twin_context`) builds the net from the skeleton, `Params` live in `params.py`, weights go through `mlx_port.tensor`; calibrated (`rig`) calls and `run_many`: see "Done 2026-12-06" |
| Interpolation: RIFE, FILM, EMA-VFI, GIMM-VFI (`interpolation/models/*`) | one ref each (`TORCH_FREE["interpolation"]`) | portable | `mlx.py` array runners (`batch` as before), `Params` in `params.py`; the task scales and pads in NumPy (`scale_host`, `pad_to_host`); EMA-VFI's window constants in `_host.py` (bit-exact to the torch ones) |
| Restoration: NAFNet, Compact, SPAN, Real-ESRGAN, Restormer, RealPLKSR, CodeFormer, GFPGAN, LaMa, DAT, DRCT, HAT, Swin2SR, SwinIR, UVDoc (`restoration/models/*`) | one ref each (`TORCH_FREE["restoration"]`) | portable (+ kernels where the family has them) | `mlx.py` array runners, `Params` in `params.py`; the task pads in NumPy (`restoration/_host.py`: reflect / mirror to a multiple); position biases and the Swin V2 logit scale computed once through `swin.derived` / `swin.relative_bias`; module types checked with `mlx_skeleton.is_a`. LaMa's mask goes through the NumPy call. SeedVR2 (`params.py`, `mlx.py`, `mlx_net.py` moved out of `net/`; NumPy plans and RoPE, `shared/torch_rng` emulates torch's CPU `randn`, bit-exact bicubic-antialias resize) |
| Promptable segmentation: CLIPSeg (`promptable_segmentation/models/clipseg`) | `clipseg` | portable | `mlx.py` array runner, `params.py`; the processor's uint8 antialiased resize is `mlx_pil.torch_u8_bilinear`; `_api.py` has the NumPy path for text prompts (embeddings stay tensors with torch outputs) |
| Promptable segmentation: InsID3 (`promptable_segmentation/models/insid3`) | `insid3-vitl16` | portable | `mlx.py` array runner, `params.py`; `match.py` is the matching and clustering in NumPy, in the summation order of PyTorch's CPU kernels; `_api.py` has the NumPy path for reference images and masks |
| Promptable segmentation: SAM, SAM-HQ, MobileSAM, EfficientViT-SAM (`promptable_segmentation/models/{sam,sam_hq,mobile_sam,efficientvit_sam}`) | `sam-vit-b`, `sam-hq-vit-b`, `mobile-sam`, `efficientvit-sam-l0` | portable | `mlx.py` array runners on `_sam_mlx.SamArrays`, `params.py`; point / box / mask prompts; preprocessing and prompt scaling in NumPy; `mlx_sam_heads.Twins` finds the encoder maps again by their NumPy memory |
| Promptable segmentation: SAM 2.1, EdgeTAM (`promptable_segmentation/models/{sam2,edgetam}`) | `sam2.1-hiera-tiny`, `edgetam` | portable | `mlx.py` array runners, `params.py`; point / box / mask prompts; antialiased input resize in `mlx_resize.antialias_bilinear`; weight-derived arrays (folded neck, position map, padded attention) cached through `sam2.mlx_net.Later`; `sam2` `video` (and SAMURAI) too (2026-12-06; EdgeTAM has none on MLX); `segment_instances` too (2026-12-06, below) |

Not yet, by kind of MLX port (`fastforks.shared.mlx_port`, `mlx_wrap`):

- **`converted` hand ports** (the weights come from the conversion cache without torch; what remains is task-side
  torch pre/post-processing): Depth Anything 3, Depth Pro, R-CNN detection, DINOv2 / DINOv3 / C-RADIO / TIPSv2
  features (the features task resizes and normalises in torch before the runner, and `dinov2/mlx_net` imports the
  torch `model.py` for its position table: `mlx_vit.dinov2_table` already has the NumPy path), GIMM-VFI with `ds_factor != 1` (runs the graph translation, torch)
  interpolation, libnet `mlx_features` /
  `mlx_vit_cls` users, volume (`_mlx`). Each needs its pre/post-processing in NumPy or MLX (as `mlx_resize` did for
  DAv2), `arrays = "numpy"` on its MLX runners, a lazy-torch model module, and a ref in `TORCH_FREE`. These are the
  next step-1 candidates, most-used first: features DINOv2 (shared with many depth ports), Depth Pro / DA3,
  RIFE.
- **`recorded` hand ports** (DETR, OWLv2, RTMDet, YOLOX, Lineart, FlowSeek, MemFlow, MemFOF, NeuFlow v2, ReCoVEr,
  HRNet, RetinaFace, ViTPose, YuNet, SAM 2, EoMT, libnet `mlx_cnn`): on a cache hit `mlx_port.recorded` still builds the
  torch network on the meta device to replay the builder's tape, so torch is imported. Needs the builders to build
  from the stored `config` JSON alone (no torch skeleton), then the same task-side work as above.
- **`mlx_graph` / `mlx_wrap.port` graph runners** (151 model modules, plus every `GRAPH_RUNNERS` entry rebuilt under
  `FASTFORKS_MLX_GRAPH=1`): the network is an exported torch graph (`torch.export`, run op by op in MLX), torch is
  inherent. They become torch-free only by being replaced by hand ports (`docs/plans/mlx-coverage-gaps.md`).
- **Real-PLKSR** is done (`recorded` cache, in `TORCH_FREE`).
- **FastViT**, the WD tagger ConvNeXt and `inception_v3` now use the recorded cache (builders fold the weight arithmetic into lazy makers).

## Numbers

Start-up to first result (a fresh process: `import fastforks`, `load(device="mlx")` on a warm cache, one 320 x 240
call) and peak RSS, Apple M1 Pro 16 GB, default mode (kernels, float16), median of 3:

| Ref | before (0fc5353d^): torch outputs | after: NumPy outputs, no torch | after: torch outputs | difference (NumPy vs before) |
|---|---|---|---|---|
| `depth-anything-v2-s@1` | 0.99 s, 376 MB | 0.40 s, 230 MB | 0.98 s, 351 MB | -0.59 s, -146 MB |
| `depth-anything-v2-metric-hypersim-s@1` | 1.01 s, 375 MB | 0.39 s, 230 MB | 0.97 s, 354 MB | -0.61 s, -145 MB |
| `depth-anything-v2-b@1` | 1.12 s, 625 MB | 0.55 s, 471 MB | 1.15 s, 472 MB | -0.57 s, -154 MB |
| `depth-anything-v2-l@1` | 1.55 s, 1541 MB | 1.01 s, 1390 MB | 1.62 s, 1389 MB | -0.54 s, -151 MB |

The saving is torch's import (about 0.6 s with a warm OS file cache, more from a cold one) and its resident memory
(about 150 MB), below the 1.2 s / 200 MB first estimated (measured here with a warm file cache). With torch outputs the start-up is
unchanged; RSS is lower for B / L because the input and output resizes no longer allocate torch CPU buffers.
Warm calls are unchanged (5-call means, ms, before / after NumPy / after torch: S 66 / 64 / 68, B 168 / 165 / 167,
L 494 / 486 / 494; the same MLX engine, NumPy results are a zero-copy `np.asarray`).

## Step 2: what it needs

1. Done: `outputs_default()` is `"numpy"` when the package metadata says torch is not installed (`fastforks._core.arrays`).
2. Reader done, conversions moving: `fastforks._core.np_checkpoint` reads safetensors and torch zip files as NumPy
   (restricted unpickler, memory-mapped, bfloat16 widened; `Parameter` rebuilds are plain arrays), behind
   `Context.state_arrays`. A file with a global it does not know, a legacy pickle or a TorchScript archive falls back
   to `state_dict` (torch's own `weights_only` loader decides). On it so far, with cold-cache arrays bit-identical to
   the torch path: Depth Anything 3 and V2, MiDaS BEiT, ZoeDepth, Metric3D, UniDepth V2, OmniDC, Video Depth Anything,
   Any2Full, LingBot-Depth, PARSeq, AnyCalib, RoMa v1, LoFTR, Prompt Depth Anything, PointDiT, GeoCalib, PiDiNet (`f64` in `_core.np_checkpoint` accepts either container). Still
   on torch tensors: the `prepare` functions of the other families. GeoCalib is converted too; its NMF bases are torch's seed-0 draws reproduced from the same MT19937 stream in NumPy (within 1e-8 of torch's normalisation).
3. `recorded` ports built from the cached `config` alone (no meta-device torch skeleton).
4. Task-side pre/post-processing in NumPy / MLX for the families above (resizes, padding, prompt encoding, box and
   mask post-processing, flow warps), with bit-exact kernels where torch's arithmetic must be matched.
5. Packaging (started: a stand-in whose module is missing raises an `ImportError` that says so; torch is still a hard dependency): torch as an extra on macOS (`fastforks[torch]`), a clear error naming the extra when a torch mode or a
   non-ported family is loaded without it (never a silent fallback), and the guard tests run in an environment
   without torch installed.
6. The graph runners stay torch-only until replaced by hand ports.

## Audit 2026-12-01: what still imports torch (importing each family's `model.py` in a fresh process)

212 of 220 families import torch when their model module is imported; only DAv2, SD2 (marigold, marigold-normals,
lotus, stablenormal, depthfm) and BoQ / MegaLoc do not. By the first file that imports it:

| First importer | Families | What it takes |
|---|---|---|
| their own `model.py` / `net.py` (`from torch ... import`, runner classes that subclass a torch `Portable`) | 166 | the MLX runner moves to its own torch-free module (an array runner), the torch runners stay where they are, `RUNNERS["portable_mlx"]` resolves to the former |
| `shared/libnet/__init__.py` | 29 (classification, timm/torchvision) | split `libnet` into a torch half and an MLX half (`mlx_features`, `mlx_vit_cls`, `mlx_cnn`) |
| `shared/mlx_wrap.py` | 8 | `import torch` at the top of the graph-translation wrapper; the hand ports of these (clip, siglip2, perception-encoder, bridgedepth, dlnr, monster, nmrf, mediapipe-face) use it only for `twin_dtype` / `run_dtype`: move those two helpers out |
| `kernels/cudnn_hacc/__init__.py` | 6 (CREStereo, IGEV, GREAT-IGEV, Selective-IGEV, RT-MONSTER++) | the CUDA kernel library imports torch at load; import it inside the CUDA runners |

Per family, three more things are needed (the first is shared by a task):

1. The task API accepts array runners (`Runner.arrays = "numpy"`, `to_rgb_batch(..., HOST)`, results converted by
   `arrays.convert`). Done for depth and retrieval; detection, segmentation, pose, flow, stereo, matching, restoration,
   multiview, ... still decode, batch and post-process with torch.
2. The family's pre/post-processing in NumPy / MLX (PIL-exact resize exists in `mlx_resize` / `pil_resize`; box
   decoding, NMS, mask paste, flow warps and padding do not).
3. The network built from the conversion cache without the torch twin. RT-DETR / D-FINE (`_rtdetr_mlx.build(net)`) read
   `layer.weight` from the folded torch modules; the builder has to read a stored name -> array table plus the config
   instead.

Torch tensors keep working as inputs: `to_rgb_batch` accepts them when `torch` is in `sys.modules` and never imports
torch to check. First families to port: D-FINE / DEIM / RT-DETRv2 (the first-call cold rule), then the `libnet` split
(29 refs for one change), the `mlx_wrap` and `cudnn_hacc` import fixes (14), then features DINOv2 (shared by many).

## Done 2026-12-01: detection pilot

D-FINE / DEIM / RT-DETRv2 run torch-free on a warm cache (guard: `tests/test_torch_free.py`, golden checked for
`deim-s-coco`, `dfine-n-coco`, `rtdetrv2-s-coco`). What it took beyond the task side (NumPy I/O, `arrays.float32` /
`int64` / `bool_` in results): the conv dispatch moved to the torch-free `shared/mlx_convcore` (`mlx_graph` re-exports
it), `shared/cspnext` is a lazy package (torch half in `_torch.py`), the skeleton records each module's class name
(`mlx_skeleton.class_name`), and the RT-DETR builder reads scale / bias through `mlx_port.tensor`. The first converting
load still imports torch. Next: the `libnet` split, `mlx_wrap` helpers, `cudnn_hacc` lazy import, DINOv2 features.

## Done 2026-12-01: classification (ViT and CNN families)

The `libnet` package is lazy (PEP 562): `libnet.mlx_runner.Mlx` is the torch-free runner, `libnet._torch.Mlx` the legacy
one. All 20 CNN / hybrid classification refs of `TORCH_FREE` plus deit and the NSFW ViT run torch-free on a warm cache,
golden-checked per mode and dtype. What it took: `mlx_cnn` and the builders read structure through
`mlx_skeleton.is_a` / `class_name` (MRO names, no `isinstance`), `fuse_conv_bn`, `Shape.flatten` / `unsqueeze` /
`sqrt`, `Node.children` / `named_children` / slices, and containers recognised by MRO (torchvision's stages subclass
`Sequential`); builders that do torch maths on weights (TinyViT's bias gather, SHViT's `NormLinear.fuse`) go through
`mlx_cnn._mx_lazy` or a shape-only twin. The cache key is `skeleton3` (older files get the new skeleton on their next
hit). Any builder error on the thawed skeleton still falls back to the torch skeleton, so a gap degrades to the old
speed, never to a failure. The guard test also lets `importlib.util.find_spec("torch*")` through (an install check
imports nothing).

Still on torch: coatnet-style families whose builders were not in the reference list, the `GraphNet` fallback, and every
first (converting) load. Next: DINOv2 features, `cudnn_hacc` lazy import, stereo / matting / matching families.

## Done 2026-12-01: features (DINOv2, DINOv3)

Array runners (`Runner.arrays = "numpy"`): `features/models/{dinov2,dinov3}/mlx.py` hold the torch-free
`portable_mlx` runner; `params.py` (and DINOv3's `config.py`: sizes and a NumPy `rope_table_host`) are torch-free, and
`model.py` keeps the torch runners. `features._api.prepare` resizes and scales NumPy input on the host
(`mlx_resize.antialias_host` / `bicubic_host`, `preprocess.scale_host`); `mlx_vit.DinoEngine` is the NumPy-in / out
engine with `dinov2_table`'s host branch (the register variant's antialiased table included). DINOv3's `Engine.rope`,
`p`, `cfg`, `scale` are unchanged, so pointdit and insid3 (which drive the blocks themselves) keep working.
Golden-checked in a torch-blocked child: `dinov2-vitb14`, `dinov2-vitb14-reg`, `dinov3-vitb16`. Still on the old
tensor engine: `mlx_vit.DinoFeatureEngine` (tipsv2). Next: `cudnn_hacc` lazy import, then clip / siglip2 /
perception_encoder / tipsv2, stereo, matting, matching.

TIPSv2 follows the same idiom (`params.py`, `mlx_net.py` on `mlx_vit.DinoEngine` with bilinear tables, array-runner `mlx.py`). The lazy `cudnn_hacc` import is moot: families that import it keep it in `model.py`, which the MLX path never loads.
CLIP, SigLIP 2 and Perception Encoder: `libnet/features_mlx.MlxPortable` is the array runner (per family `mlx.py`; Perception Encoder subclasses it for its `params.Params`). `mlx_features.Engine` reads its `Config` (activations by name, RoPE settings) and the RoPE bands from the conversion cache (`vit-v2`), and computes the per-grid tables in NumPy: `_resample` (`mlx_resize.antialias_host`, bicubic) and `rope_host` (`RotaryEmbeddingCat.get_embed`). `features.MlxPortable` is gone from the torch module; `Params` moved to `libnet/features_params.py`.


## Done 2026-12-01: matching (LoFTR, XFeat, DeDoDe, LoMa, RoMa v1/v2, FlexGlue) and matting

Matting runs torch-free for every ref but MatAnyone (video; ported 2026-12-05, below). Matching: `loftr`, `xfeat`,
`dedode`, `loma`, `romav1`, `romav2` and `aliked-flexglue` have array runners (`<family>/mlx.py`, `params.py`
torch-free, `model.py` keeps the torch runners). FlexGlue joins ALIKED (`shared/aliked/mlx.py`, now reading through
`mlx_port.tensor`; the package exports `ALIKED` lazily) and the glue in one `mlx_port.recorded` build.
`shared/mlx_flow` uses `mlx_convcore` instead of `mlx_graph`, so every user of it (lightglue, mvsanywhere, ...)
imports no torch from there.

`lightglue` (ALIKED and DISK extractors) is done too: `lightglue/mlx.py` is an array runner, and the extractor and
glue weights come from one recorded build.

Pose has an array path now: `pose._runner.HostTopDown` (NumPy crops from `shared/topdown/host.py`, the SimCC decode,
person batching), the API takes and returns arrays, and `rtmpose` is the pilot (`rtmpose/mlx.py`, `params.py`;
`cspnext` dispatches on `mlx_skeleton.class_name`, which a thawed skeleton keeps).

`marigold_v2` (`params.py`, `mlx.py`, `mlx_net.py`: NumPy emulation of torch's CPU `randn` (MT19937, Box-Muller; 99.97% bit-identical), RoPE tables and a bit-exact bicubic-antialias `prepare` (`shared.mlx_resize.antialias_host`: torch's FMA-contracted weights and column/row passes); the denoiser is chaotic, so host pieces must match torch to the last bit to stay within the golden), `moge` (`params.py`, `mlx_convert.py`, `mlx.py`: the heads' folded top levels and the MoGe-3 refiner arrays live in the conversion cache; NumPy focal/shift fit, camera check and finish), `hrnet`, `vitpose`, `sapiens2_pose` and `yunet`, `retinaface`, `rtmo` and `rfdetr_keypoint` and the detection `rfdetr` (box and Seg: NumPy top-k and bilinear mask upsampling; `shared/rfdetr/mlx_net` is conversion-cache capable) `detr` (r50 / r101; `params.py`, `mlx.py`: NumPy Pillow resize, softmax, class map) and `rcnn` (Faster / Mask; `params.py`, `mlx.py`: NumPy proposal selection, class-wise NMS, bilinear mask pasting; `mlx_net` takes and returns NumPy) and `cellpose_sam` (`params.py`, `host.py`, `mlx.py`: NumPy normalisation, tiling, mask clustering, flow check, hole filling; flow following as MLX gathers; the tile `Engine` takes and returns NumPy) and `grounding_dino` (`params.py`, `mlx.py`: MLX resize, NumPy BERT tokenizer, phrase masks and thresholding) and `owlv2` (`params.py`, `mlx.py`: MLX pad / blur / resize, NumPy tokenizer and thresholding) and `rtmdet` (all variants; `params.py`, `mlx.py`) and `yolox` (all variants: `detection/_cv2_host.py` is OpenCV's 8-bit linear resize in NumPy, class-wise NMS `detection/_nms_host.py`) and `lwdetr` (NumPy Pillow-bilinear square resize, top-k; ViT position table resized by torch on the first conversion only; the rtmo runner is the first one-stage runner: NumPy decoding and greedy NMS in `pose/_host.py`) follow (`shared/swin_sr` imports torch lazily; `segmentation/sapiens2/params.py` is torch-free). and the edges families `hed`, `lineart` (and coarse), `lineart_anime`, `pidinet`, `teed`, `anyline` and `mlsd` (the last decodes and draws its lines in NumPy, `_decode.py`; `lineart_anime` and `teed` read thawed nodes through `mlx_skeleton.is_a`) (shared: `edges/_mlx.py`: MLX detect-size area / cubic resize, `safe_step` and bilinear back-resize; `edges/_runner.py` imports without torch, its torch helpers moved to `edges/_ops.py`; `shared/mlx_conv` now reads the translation flags from `mlx_convcore`, so the hand-written CNN ports import no torch) and `mediapipe_face` / `hand` (`shared/tflite_parse` reads the `.task` bundle's flatbuffers in NumPy, `MlxTfliteNet.arrays`, `mediapipe_face/host.py` has the NumPy letterbox, crop warp, SSD decoding, weighted NMS and projection; no conversion cache needed). and the segmentation families `bisenet`, `segformer`, `segnext`, `mmseg`, `sapiens2`, `sapiens`, `eomt` and `dinov2_linear` (NumPy / MLX resize and normalisation, `shared/seg_size.py`, `mlx_seg.steps_scores_np` / `resize_argmax_np`, torch-free `slide_scores`; `shared/cv2_resize_np.py` is OpenCV's cubic / area resize) and the classification `dinov2_linear_cls`. `match_pairs` runs torch-free on MLX (`matching/_pairs.nbytes` counts NumPy arrays without torch). and `ppocrv6` (`prog.py` reads the Paddle program in NumPy, `mlx_net` runs it; no conversion cache, the checkpoints are read on every load). and the calibration `anycalib` (`params.py`, `host.py`, `mlx.py`: NumPy antialiased-bicubic resize matrices, ray map, linear pinhole fit and Gauss-Newton steps; matches the torch fit to float32 rounding) and `geocalib` (`params.py`, `host.py`, `mlx.py`: NumPy resize matrices, pinhole LM fit with analytic Jacobians; focal length and gravity match the torch fit to about 1e-5). and the depth families `midas` (`params.py`, `mlx.py`; `shared/midas_beit` loads its torch network lazily), `depthfm`, `lotus`, `marigold`, `marigold_normals` and `stablenormal` (their MLX runners were NumPy already; now covered by `TORCH_FREE`). and the classification `wd_tagger` ViT variants (`params.py`, `mlx.py`; `libnet.mlx_runner` now lets `wd_tagger` through the ViT cache). and the features family `convnext_features` (`mlx.py`; `mlx_cnn.convnext_forward` through the `recorded` cache). and `dinov3_convnext` (`params.py`, `mlx.py`, `recorded` cache). and `mask2former` / `oneformer` (`shared/mlx_maskformer.py`, `params.py`, `mlx.py`; `recorded` cache; warm load 7.1 s to 1.0 s and 4.5 s to 0.9 s, RSS 1632 to 761 MB and 1706 to 925 MB, warm call unchanged) and `fastvit`, the WD tagger ConvNeXt and `inception_v3` (recorded caches). and `lvface` (`params.py`, `mlx.py`, `recorded` cache; no golden on this Mac, so checked by hand: descriptors match the torch runner to 1.3e-6, no torch after load). and `c_radio` (`params.py`, `mlx.py`; the position table is resized by `mlx_bilinear`; `converted` cache). and `vjepa2` (`params.py`, `mlx.py`; images and clips as NumPy arrays through the runner; no golden here, checked by hand against the torch runner: max difference 1.3e-3 on values up to 36, no torch after load; the `video()` API still hands the runner torch-built clips) and `zoedepth` (`params.py` has the pads and the minimal-resize rule, `mlx.py`; `converted` cache) and the depth `metric3d`, `lingbot_depth` and `prompt_depth_anything` (`params.py`, `mlx.py`; `depth/_api._prompt_host` checks and broadcasts the depth prompt in NumPy; `TORCH_FREE` hands the prompted models their prompt) and the depth `pointdit`, `unidepth_v2` (the aspect and pixel-count geometry), `omni_dc`, `any2full` and `video_depth_anything` (`params.py` has the window schedule; `mlx.py`) (all `params.py` + `mlx.py`, `converted` cache). and `zipdepth` (`params.py`, `mlx.py`, `recorded` cache; no golden here, checked by hand against the CPU runner: max difference 8e-6 on values up to 0.095; `shared/swin_sr` and zipdepth import `conv1x1` from `mlx_convcore`, not the torch graph translator). and `sapiens2_normal` (`params.py` holds the network shape and the input fit, `mlx.py`; `recorded` cache; no golden here, checked by hand against the CPU runner: max difference 6e-4 on unit normals). and `depth_anything_3` (`params.py`, `mlx.py`; the RoPE and position tables and the sky / quantile / nested-alignment post-processing in NumPy; `converted` cache; checked against the goldens for large, metric and mono). and the classification `pplcnet` and `document_figure` (`mlx.py`; `recorded` cache through `libnet.mlx_runner`; no golden here, checked by hand against the CPU runner: max difference 1.3e-6 and 3e-6, no torch after load). and `depth_pro` (`params.py` holds the sizes and the window index tables in NumPy, `mlx.py`; `converted` cache; checked against the golden). and `unik3d` (`params.py` has the options, the paddings and the SH terms, `mlx.py`; the host tap / ray helpers it shares with `unidepth_v2` moved to `shared/mlx_resample.py`; `converted` cache; checked against the golden and the torch network). Not done: every first converting load.

## Left on torch, and why (surveyed 2026-12-01)

- Dense matching `matches` / `verify` (RoMa, LoMa, DeDoDe-style warps): the warp sampling (torch Generator Gumbel top-k, `cdist` density) and the estimators take and return torch tensors by design; the plain `__call__` of every matcher is torch-free (2026-12-02). Re-checked 2026-12-06: not bit-reproducible in NumPy: float32 `log(-log(u))` differs in the last bit for 1.8% of values (changes the top-k picks), and `cdist` density goes through torch sgemm plus its own reduction order (18,672 of 20,000 densities differed in a rough emulation). Only `balanced=False` or a different (non-identical) sampler would be torch-free: a maintainer decision.
- Volume (nnfoundation, nninteractive, totalsegmentator): the task API, resampling, nnU-Net sliding-window engine and
  post-processing (~3,000 lines) are torch and the results are torch tensors. A torch-free path would save ~0.9 s on
  calls that take seconds to minutes: skipped as poor value (2026-12-01).
- First converting load: imports torch once (the converters and checkpoint readers use torch tensors). Only a machine
  without torch installed would gain from porting it; the cached warm path is already torch-free.
- Tracking: `TrackingResult`, the `frames(t)` callable and the queries are torch tensors through the whole API layer
  (`tracking/_api.py`), so an array runner there changes the public result type. Needs a design decision first.
- MoGe (2 and 3): the trunk, the folded heads (`_FoldedTop`, built from the torch neck and heads) and the MoGe-3
  refiner are all converted from torch modules, and the shift solver and `finish` run on torch tensors. A torch-free
  path means a conversion cache for three pieces plus array post-processing: poor value for the install-only gain.

## Done 2026-12-04: retrieval `image_text` (CLIP / SigLIP 2)

`mlx.py` is the array runner, `common.py` (`Params`, tokenizer, token rows) is shared with the torch `model.py`; `encode_text`, `zero_shot`, `search`, `top_k` and `pairs` work on NumPy arrays (a tensor on either side of a search keeps it in torch). M1 Pro cold start to the first `encode_text`: 0.80 to 0.30 s (CLIP B/32), 1.28 to 0.79 s (SigLIP 2 B/16). No goldens on this Mac: checked old against new on all five checkpoints, both dtypes.

## Done 2026-12-05: multi-view `patchmatchnet`, `mvsanywhere`

Posed models as array runners: `multiview/_api._host_camera` / `_host_depth_range` and `_core/cameras.host_problem` are the camera checks in NumPy (no torch for `device="mlx"`); `params.py` + `mlx.py` per family, shared host steps in `multiview/_mlx.py`. M1 Pro cold start with NumPy outputs to the first result (4 views, 240x320): 0.8 to 0.28 s (PatchmatchNet), 1.25 to 0.75 s (MVSAnywhere); outputs bit for bit as before. Still on torch in `multiview` then: `mvsplat`, `depthsplat`, `resplat` (torch host resize and Gaussian decode), `anysplat`, `mapanything`, `triposr`.

MVSplat followed (2026-12-05): `params.py`, `harmonics.py` and `mlx.py`; the splat families' NumPy host steps are in `multiview/_splat.py` (cameras, sigmoids and 3-vector norms with torch's CPU arithmetic, the decode run view by view on threads so warm calls stay at the torch decode's time), the antialiased bicubic resize is `mlx_resize.antialias_bicubic`, and `Gaussians.save` works on NumPy fields. M1 Pro, 4 views of 120x160, process start to first NumPy result 1.0-1.2 -> 0.57-0.69 s; float32 outputs bit for bit.

DepthSplat followed (2026-12-05) in the same way (`params.py`, `harmonics.py`, `mlx.py`): process start to first NumPy result 1.06-1.13 -> 0.57-0.70 s. Its Gaussian scales go through softplus, which torch evaluates with its own vectorised routine even on slices; NumPy's is within one float32 step (about 11 % of the values), everything else float32 is bit for bit. `Gaussians` is converted with its result from NumPy fields too (`_holds_outputs`), so torch results of array runners hold tensors.

ReSplat followed (2026-12-05; `params.py`, `harmonics.py`, `mlx.py`): process start to first NumPy result 1.3-1.5 -> 0.82-0.88 s (small) and 2.1-2.7 -> 1.6-1.9 s (base, float32), outputs bit for bit on the golden inputs. The middle-frame cameras and the world rotation run in NumPy float64; against torch's batched matmul only entries that should be zero differ (below 5e-13).

AnySplat followed (2026-12-05; `params.py`, `mlx.py` on `UnposedRunner`, which takes a `keys` function for the checkpoint names): process start to first NumPy result 5.3-5.4 -> 4.3-4.6 s (float32) and 1.74-1.89 -> 1.08-1.11 s (float16, files cached). The first version fused voxels and decoded in NumPy and was 10-25 ms slower warm; `mlx_host.py` now does unprojection, quaternion normalisation and the per-voxel sums as Metal kernels (`metal::precise`, additions in the order of torch's CPU `index_add_`) and groups points with MLX's GPU sort (int64 keys: 600k in 2 ms against 17-33 ms for NumPy's argsort), with the same outputs bit for bit; warm calls on the golden input are about 65 ms faster than with the torch boundary. Strided NumPy column arithmetic was the other slow part (rotations: 48 ms for 600k). Differences come from NumPy's `tan` (focal lengths) and `exp` (fusion weights); in float16 with voxel fusion a changed focal length moves 2 of 150528 points into another voxel (4 of 53065 Gaussians, harmonics up to 0.062). The torch CPU golden `anysplat@1` fails on this Mac on `confidence` and `intrinsics`, with the same numbers before the change.

TripoSR followed (2026-12-05; `params.py`, `mlx.py`): the antialiased resize is `mlx_resize.antialias_bilinear`, and `stereo/geometry/mesh_mlx.py` is `marching_cubes` for an MLX field (cube cases in a Metal kernel, edge numbering with MLX's GPU sort, faces and interpolation in NumPy; vertices and faces bit for bit, about twice as fast as torch's CPU one on a 256^3 field: 41-42 -> 22 ms; GPU scatter has no int64, hence NumPy after the sort). `Mesh` holds NumPy fields under NumPy outputs (`smooth` / `remove_islands` go through torch). Process start to first NumPy result 2.44-2.45 -> 1.82-1.83 s (float16) and 2.90-2.91 -> 2.27 s (float32); warm 1.47 -> 1.45-1.46 s and 1.86-1.87 -> 1.83-1.85 s, peak +3 MiB; outputs bit for bit. No `triposr@1` golden on this Mac.

MapAnything followed (2026-12-05; `params.py`, `mlx.py` on `UnposedRunner`; `mlx_net` already had no torch): the host steps are the shared resizes plus a NumPy nearest resize of the mask with torch's pixel choice. All outputs bit for bit (float16 and float32; 4 views of 120x160, 2 at the network size 392x518, 3 of 480x640, 1 of 301x203); warm time and MLX peak unchanged. Process start to first NumPy result on the golden input 4.6-5.0 -> 3.4 s (float16, files cached; 7.1 -> 6.2 s when they are read again) and 10.4-10.9 -> 8.5-9.8 s (float32, mostly reading the weights).

MatAnyone followed (2026-12-05; `params.py`, `mlx.py`; the hand-written `mlx_net` already held the memory bank and the loop, so the 2026-12-01 reason to leave it no longer applied): the `frames(t)` callable hands the array runner NumPy frames, and `video` returns its NumPy alpha in the chosen container (torch tensors by default, as before; `matting/_api.py`). `example_inputs` of an array runner with a trimap or mask (also ViTMatte) makes the guide on the CPU instead of failing. Alpha bit for bit (float16 and float32; the golden clip and image and a 12-frame 432x768 clip); warm time and MLX peak unchanged. Process start to the first NumPy result: 1.05-1.08 -> 0.47 s (golden clip, 6 frames of 100x150), 0.99 -> 0.40 s (one image), 2.31 -> 1.75 s float16 and 2.66 -> 2.07 s float32 (12 frames of 432x768).

## Done 2026-12-06: calibrated stereo (`rig=`, `run_many`)

NumPy images with NumPy outputs stay NumPy through `run_views`, `run_many` and the result: `geometry/xp.ops` gives the
camera math torch's functions for tensors and NumPy's for arrays (`norm3` emulates torch's fused add), `geometry/host.py`
holds the NumPy maps, depth, clouds and unrectification, `geometry/remap_mlx.py` the bilinear `grid_sample` (align
corners, zeros, no FP contraction). Bit for bit with torch for the polynomial, UCM, EUCM and double-sphere cameras; the
angle-based fisheye models differ by about 1 ulp in float32 `atan2` / `sin` / `cos`. `Result.to` / `outputs="torch"`
convert at the end (torch is imported then).

## Done 2026-12-06: `stereo.from_photos`

With NumPy outputs, MLX array runners, a sparse matcher and MLX verification (`photos._without_torch`) the images are
`HOST` arrays: `mlx_resize.antialias_bilinear` downscales, `geometry/homography.{warp_host,warp_and_cover_host,
grid_of_host}` warp through `remap_mlx` (`align_corners=False`; taps outside the image are not read), `matching.verify`
runs on `mlx_pose`. Bit for bit with the torch path on finite grids (a pixel exactly on a homography's line at infinity
may be 0 instead of NaN). Every other combination keeps the torch path and converts at the end (`photos._finish`).
Not checked end to end: the confidence of an uncalibrated call (only `s2m2` returns one, no weights on this machine; the
read-back is the one tested against torch for the disparity).

## Done 2026-12-05: volume, nnFoundation

`volume/_plan.py` (plans and sliding steps, torch-free) plus `nnfoundation/{params,mlx}.py`; `VolumeEncoder` takes NumPy
volumes on the host path. nnInteractive still runs on the torch volume glue: judged infeasible bit-exact on 2026-12-06 (torch float32 mean/std depends on thread count; adaptive_avg_pool3d "area" differs by one ulp for 3-wide windows; trilinear is reproducible with fma index math).

## Done 2026-12-06: volume, TotalSegmentator (v2 grid)

`volume/_host.py` (gaussian, nonzero box, CT normalise, pad, `fma`, `zoom_linear`, `zoom_nearest` in NumPy, checked by
`tests/test_volume_host.py`), `volume/_host_mlx.py` (windowed accumulation on an `MlxUNet`; `MlxPredictor` now calls it),
`_nnunet_params.py`, `totalsegmentator/{params,mlx}.py`. `RunnerFallback` (`_core/runner.py`) lets an array runner decline a
load; `_build_mlx` then builds `MLX_FALLBACK["portable_mlx"]` (the torch `mlx_port(Portable)`). Covered: the catalogue v2
refs (spacing > 0, `input_resampling == "plans"`), fold 0, CT norms. Falls back: v3 (cubic: LAPACK and sgemm round
differently in NumPy), 839 safetensors, user weights, folds > 1, mirroring, embedded, non-CT norms, regions, spacing not
equal to the plan's. Test: `test_totalsegmentator_without_torch` (blocked child vs torch process with `_covered` forced
False, bit for bit). Still torch: the `FASTFORKS_MLX_GRAPH` switch, a first conversion.

## Status 2026-12-01: what is left

Every task whose API takes images or arrays has torch-free MLX runners in `TORCH_FREE` except: `multiview`, `volume`,
`tracking` and `promptable_segmentation` (results or inputs are torch-typed: Gaussians, meshes, masks as tensors,
video state; `totalsegmentator` is still in development) and the families listed under "Not done" above. These are
deliberately left on torch: they interoperate with torch objects, so a torch-free path would save little.

## Done 2026-12-01: tracking (all tracking families)

The tracking API takes array runners: `_queries` validates on NumPy, `_frame` leaves host frames alone on `HOST`, the
runner gets NumPy queries. `tracking/models/tapir/mlx.py` is the torch-free runner (conversion through
`ctx.state_arrays`). TAPNext, LocoTrack, CoTracker, Track-On and AllTracker follow the same way (`mlx.py`,
`params.py`; TAPNext's JAX/Lightning conversion imports torch on a cache miss only). The exported-graph ports stay as
GRAPH_RUNNERS diagnostics.

## Done 2026-12-04: multiview without camera inputs (VGGT, VGGT-Omega, Pi3, LingBot-Map)

`multiview/_mlx.py` holds the shared array runner (`UnposedRunner`: resize to the network size with the bit-exact
`mlx_resize.antialias_bicubic`, pose decoding in NumPy); each family has `params.py` (shared with the torch
`model.py`) and `mlx.py`. The task API, `unproject`, `extrinsics`, `save`, `save_scene` and point clouds take NumPy
results. Still torch: `intrinsics` / `cam_to_world` / `depth_range` inputs, `example_inputs` / `bench_inputs`, and the
`_video`, `_fuse`, `_gaussians` and `_object` helpers. Against the previous torch-output route the maps are bit for bit
the same except `intrinsics` (NumPy's `tan` differs by one rounding: up to 1.2e-4 px) and what is derived from them,
and Pi3's `confidence` (6e-8).

Left in multiview: `anysplat`, `depthsplat`, `mapanything`, `mvsanywhere`, `mvsplat`, `patchmatchnet`, `resplat` and
`triposr`. All but the image-to-3D `triposr` take or require cameras, so the camera checks of `_api.py` have to move to
NumPy first; the splatting families also need `Gaussians` as arrays.

## Done 2026-12-04: promptable segmentation, CLIPSeg

The text-prompt path of the task API takes array runners (`Runner.select_concepts`, `ConceptSegmentationModel`,
`ImageEmbeddings`); video still computes in torch. M1 Pro cold start
to the first mask: about 1.1 to 0.55 s; outputs bit for bit those of the torch-boundary runner.

## Done 2026-12-04: promptable segmentation, InsID3

The in-context call (`InContextSegmentationModel`) takes array runners. The matching and clustering moved to NumPy
(`match.py`): the matrix products are the same Accelerate calls, but torch's CPU reductions (normalisation, means,
quantile) had to be reproduced in their own summation order to keep the outputs bit for bit. The cluster merge rounds
update the distance matrix in blocks of rows on four threads (torch ran them multi-threaded). One case differs by single
ulps: a 1-row matrix times a vector when the whole target falls into one cluster.

## Done 2026-12-04: promptable segmentation, SAM v1 families

Point / box / mask prompts of SAM, SAM-HQ, MobileSAM and EfficientViT-SAM: `_api.py` checks and holds the prompts as
NumPy arrays for an array runner (`ImageEmbeddings.features` are then NumPy with NumPy outputs, tensors with torch
outputs; torch-saved embeddings still work). Outputs are bit for bit those of the torch-boundary runners. Cold start to
the first mask (M1 Pro): about 1.7 to 1.05 s (`sam-vit-b` float32), 1.2 to 0.65 s (`mobile-sam`), 1.9 to 0.8 s
(`efficientvit-sam-xl0`). Wording of two `InputError`s for non-numeric prompts (string, complex) differs with NumPy
outputs. SAM 2.1 and EdgeTAM followed (below), then SAM 3 image prompts, SAM 2.1 video and SAM 3 video (below).

## Done 2026-12-04: promptable segmentation, SAM 2.1 and EdgeTAM

Image prompts as for the SAM v1 families (`sam2/mlx.py`, `edgetam/mlx.py`). The encoder input is upstream's
antialiased bilinear resize, reproduced bit for bit on MLX (`mlx_resize.antialias_bilinear`; PyTorch sums the weights
in order). It is about as fast as PyTorch's CPU resize up to 1080x1920 and slower on large images (input stage about
20 vs 10 ms at 3000x4000, 110 vs 23 ms at 4501x9001, M1 Pro). Everything computed from weight values goes through `sam2.mlx_net.Later`. `video` imported
PyTorch until 2026-12-06 (below).

## Done 2026-12-06: SAM 2.1 video tracking

`video` of SAM 2.1 (and SAMURAI) runs without torch from a warm conversion cache: the MLX runner returns the tracker's
NumPy arrays, frame look-ahead moved to `sam2/lookahead.py`, and `shared/box_kalman` tells NumPy from torch through
`arrays.is_tensor` (an `isinstance` against the lazy torch imported it). The video modules' skeleton was already torch-free
on a cache hit. Outputs bit for bit those with torch. A first conversion still needs torch. `restoration.remove` and SAM 3 `video` followed (below).

## Done 2026-12-06: SAM 3 video tracking

`video` of SAM 3 runs without torch from a warm conversion cache. The MLX tracker (`net/mlx_tracker`, its neck and
trunk in `mlx_net`) already was MLX; what imported torch was the runner's `track`: the frames' resize
(`model.prepare` on torch in the loader thread), `video.prefetch` and the result tensors. Now each frame goes through
`pixels` (`mlx_pil.torch_u8_bilinear` plus the mean / std lookup, the same as the image path, on the GPU in the main
thread; the loader thread only reads the frame, `sam2/lookahead.prefetch`) and `track` returns the tracker's NumPy
arrays. Bit for bit those with torch (`test_sam3_video_without_torch`: point, box and mask prompts, two objects, a clip
longer than the memory bank). M1 Pro, `sam3`, new process, load and a 4-frame 100x150 box video, 3 runs: 7.0 s ->
6.4-8.5 s (dominated by the ViT-L trunk), max RSS 2170 -> 1945 MB. No converter or cache layout change. Still torch: a
first conversion (the position encoding / RoPE tables), `restoration.remove` aside.

## Done 2026-12-06: restoration.remove

`restoration.remove_objects` runs torch-free when the flow model and LaMa are array runners (MLX from warm caches): every
model in the chain already was one (SAM 2.1 video, `segment_instances` with Grounding DINO for `text=`, SEA-RAFT, LaMa);
the glue was torch. `restoration/remove_host.py` is `remove.py` step for step in NumPy (dilation, the flow chains, the
forward-backward check, `grid_sample` / `avg_pool2d` / nearest-resize emulations, composition, keyframe LaMa, the last
pass); `remove_objects` takes it when `flow_model._arrays` and `lama._arrays` hold, prompts are NumPy
(`_masks_host`, `set_outputs("numpy")` around the segmenter), and `RemovedVideo` holds NumPy arrays under NumPy outputs
(tensors via `arrays.to_torch` for torch outputs). The torch path stays for every other backend. Each primitive matches
torch CPU bit for bit (`grid_sample` align_corners: positions unnormalised as `(g+1)*((size-1)/2)`, the four taps summed
`((nw+ne)+sw)+se`; ceil-mode `avg_pool2d` divided by the clipped window area); the chains work only on the pixels that
still need a source, and `sample` gathers from a flat index. Against the old path with its tensors on CPU: frames, mask,
inpainted and keyframes identical (`masks` and `mask0` prompts; `box` differs by one mask pixel, which is the torch
segmenter on CPU against MLX SAM, not this code). Against the old path as it ran (tensors on MPS): 0.2 % of the
uint8 values differ by 1, none outside the mask: MPS elementwise arithmetic is not bit-exact with the CPU's.
Test: `test_remove_objects_without_torch`.

## Done 2026-12-06: track_poses and anonymize

Both run torch-free with array runners (`input_device(model) is arrays.HOST`) and are NumPy end to end; torch models keep
the torch path (`_cover_frame_torch`, `_cover`). `Clip` gets `input_device(model)`, `track_clip(outputs="numpy")`,
`detection._video.model_input` hands a model its frames (a tensor, a BHWC array, or a tensor from an array). Results
are arrays under `set_outputs("numpy")`, tensors (`arrays.to_torch`) otherwise.

- `shared/torch_cpu_np.py`: PyTorch's CPU kernels in NumPy, bit for bit, tested against torch on random shapes
  (`tests/test_torch_cpu_np.py`): `area_resize` (adaptive average pool: window sums row-major, `/ kh / kw`; a `(1, 1)`
  output is a mean, reduced in torch's cascade order: contiguous rows coalesce, a strided column takes the scalar row sum),
  `bilinear_resize` (`align_corners=False`; exact float32 fused multiply-add `fma32`; separable form for `H + W > 128`,
  four-corner channels-last form with 4-channel lanes summed apart for `H + W <= 128`), `nearest_resize` (`floor(dst *
  float32(in / out))`), `dilate` (max-pool with -inf padding). A different torch build (SIMD width, contraction) could
  change the last bit of the bilinear and mean kernels.
- `tracking.filters.HostOneEuroFilter` (not in `__all__`): the One-Euro filter on float32 arrays with the same
  operations as the tensor version (scalars as float32, `1 / x` reciprocals), 40 seeds x 60 steps equal bit for bit.
- Checks: old module vs new on stub models (images, masks, faces; blur and pixelate, video hold, people masks and boxes,
  border faces, large faces on a smaller copy) and `track_poses` (ids, boxes, keypoints, scores, OpenPose JSON, to_list),
  all bit for bit; `tests/test_torch_free.py::test_pose_video_without_torch` runs both in a torch-blocked process and in
  one with torch (stand-in models).

## Done 2026-12-06: segment_instances

`segment_instances` runs torch-free with MLX detector and segmenter from warm caches under `set_outputs("numpy")`. The loop is
NumPy (`video_instances.py`: label map, `_fit`, `_paint`, `_seen`; the masks come back through `arrays.to_numpy`), and tensors
are built at the end for `outputs="torch"`. `detection/_tracks.py`: `ByteTracker` reads NumPy or torch detections without
importing torch and builds `ObjectTracks` as arrays or tensors (`bt.outputs`, else `get_outputs()`); `detection/_video.py`:
`clip_boxes`, `FrameTracks.both`, class filtering and `query` (NumPy class ids) work on either; frames of an array
runner reach the detector as a BHWC batch (`input_device`). `depth._api.Clip` and `as_frames` no longer test against the lazy
torch. Values equal the torch route (label maps, boxes and ids bit for bit). `pose.track_poses` / `anonymize` followed on 2026-12-06 (below).

## Done 2026-12-05: SAM 3 image prompts

Text and exemplar-box prompts (`sam3/mlx.py`, `params.py`): the processor's uint8 resize is
`mlx_pil.torch_u8_bilinear`, the exemplar ROI weights are NumPy, the mask upsampling `mlx_resize.bilinear`; all bit for
bit the torch CPU steps they replace. The position encoding and RoPE tables are still computed by PyTorch, once, and
kept in the conversion cache. `video` followed on 2026-12-06 (below).

## Remaining task areas (scan 2026-12-02)

A scan with a torch-blocking import finder (the `tests/test_torch_free.py` method) over every task package: the tasks
with no ref in `TORCH_FREE` are `multiview`, `promptable_segmentation` and `volume` (SAM 3 `video` is done); every other task has array runners
(`multiview` has four families and `promptable_segmentation` every image path since 2026-12-04 / 05).
SAM 3 video and the volume tasks are listed below. Their remaining model modules import torch eagerly, and the
task API itself uses torch tensors as the data model, so each is a task-level port like the depth one (array path in the
API, lazy torch, array runners), not a per-family one:

| Task | Size of the torch surface | What has to move |
|---|---|---|
| multiview (`patchmatchnet`, `mvsanywhere`, `mvsplat`, `depthsplat`, `resplat`, `anysplat`, `mapanything`, `triposr`) | `_api.py` 580 lines (52 torch lines), `_fuse.py`, `_video.py`, `_gaussians.py`, per-family `model.py` | `Scene` result fields as arrays, `unproject` / `extrinsics` / fusion in NumPy, camera checks, `_rig`, per-family `model.py` split (torch module vs `Params` + array runner) |
| volume (nnInteractive; TotalSegmentator v2 done 2026-12-06) | `_nnunet.py` 1327 lines, `_api.py`, `_post.py`, `_resample.py` | nnU-Net planning / sliding window / resampling / post-processing in NumPy (`volume/_mlx.py` already runs the net on MLX) |

The "151 graph modules" count above is stale: 208 files now mention `mlx_graph`, `mlx_wrap.port` or `GRAPH_RUNNERS`
(cards, kernels and tests included); the hand ports replaced the graph arms in the default MLX route for every family
(`mlx-final-audit-list` memory has the remaining exceptions).
