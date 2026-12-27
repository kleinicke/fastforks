# Apple silicon

Two ways to run on a Mac: PyTorch MPS and Apple's MLX.

## Apple silicon (MPS)

On a Mac without CUDA, `load` puts a model on the Apple GPU (`mps`) when its family is validated there, else on the
CPU; `result.backend.device` says which. Every family is validated except those with gated weights (DINOv3,
DINOv3-ConvNeXt, SAM 3, VGGT-Omega). `device="mps"` also runs those, unvalidated: an op MPS lacks raises. On MPS
`kernels` exists for RAFT-Stereo, the IGEV family (IGEV-Stereo, Selective-IGEV, GREAT-IGEV, IGEV++, MoCha-Stereo,
MonSter, MonSter++), CFNet, LiteAnyStereo V2 (LaS2), HITNet, AANet, CREStereo, NMRF, BridgeDepth, DEFOM-Stereo and
FoundationStereo: Metal kernels for each family's hot spot (ConvGRUs, correlation and
geometry lookups, cost volumes, HITNet's warp costs, AANet's deformable sampling), float16, and for MoGe-3 (its
sparse convolutions) and VGGT (the aggregator's q / k LayerNorm and RoPE) in float32. Flow, pose and features have
them too: RAFT and SEA-RAFT (the correlation lookup without the all-pairs volume, float16), RTMPose (the person crops,
float32), ViTPose / ViTPose++ (patch embedding, decoder and keypoint decoding, float16) and Perception Encoder (the
blocks' RoPE, float16). RoMa v2 uses fused local correlation in float32, and MVSplat its plane sweep (warp and channel dot in one kernel) in float32. These kernels compile on the device in under a second on first use;
`mode="auto"` picks it. Every other family runs `portable`.

- dtype: `mode="portable"` computes in float32 by default. `dtype="float16"` works where the card lists it
  (`fastforks info MODEL`, row `apple gpu`). It saves memory (up to half) and on an M1 Pro is usually also faster
  (at least 5 % for 367 of 491 models measured in both, 2.9x on memory-bound stereo cost volumes such as GREAT-IGEV
  and CAS-GwcNet, 9.9x for EMA-VFI), sometimes slower (HITNet, Mask2Former 0.94x). `mode="auto"` takes it
  where it pays ([below](#what-auto-picks-on-a-mac)); `dtype="float32"` keeps the reference precision.
- A few small steps run on the CPU or in float32 by design: float64 maths in MoGe and SAM, one adaptive pooling in
  S2M2, Depth Anything 3's bicubic resize.
- The first call at a new input size takes 0.5-4 s longer (PyTorch compiles the Metal kernels for that shape).
- MPS shares the host RAM (no separate GPU memory); the MPS memory in the benchmarks is the process's peak footprint
  (Activity Monitor). A model larger than the free RAM swaps (slower, but it runs); keep several GB free on
  the system disk, since with a full disk swapping can freeze the machine.

Time and memory per model on an M1 Pro: [Apple M1 Pro](devices/apple-m1-pro-16gb.md).

### What auto picks on a Mac

`device` and `mode` are independent, and an explicit mode never changes the engine:

| Request | What runs |
|---|---|
| `device="mps", mode="portable"` | the PyTorch MPS model, in float32 unless you pass a `dtype` |
| `device="mps", mode="kernels"` | the family's Metal kernels through PyTorch MPS; `BackendUnavailableError` if it has none (the message names `mode="auto"` and, where a port exists, `device="mlx"`) |
| `device="mlx"` | the family's [MLX port](#apple-silicon-mlx), with `mode` and `dtype` as elsewhere |
| `device="mps", mode="auto"` (the default) | whichever of these measured best for the model |

- `auto` takes the fastest and leanest measured path of the model: portable MPS in float32 or float16, the Metal
  kernels, or the MLX port. The table (M1 Pro survey) only holds runs whose golden reference check passed, in a dtype
  the card validates, so float16 is taken as on CUDA: wherever it is validated and pays. Each step up (float32 ->
  float16 -> Metal kernels -> MLX) needs at least a 5 % speed advantage, or the same speed (within 5 %) at 10 % or
  more less peak memory; a faster path that needs over 2 % more memory must repay it in speed (time ratio times
  memory ratio still 5 % better). The load logs the choice at INFO and `result.backend` reports it; pass `dtype` to
  constrain it (`dtype="float32"` for the reference precision). **MLX compiles per input shape, so it is
  promoted only where that first call is cheap**: its first call must take at most one first call plus two warm
  runs of the MPS path it replaces. That keeps MLX for the models where it also wins speed or memory and whose first
  call is quick (Depth Pro, with a 26 s compile against a 5 s MPS call, stays on MPS). For models left on MPS, ask for MLX
  with `device="mlx"` (below) if you can afford the first call, for example after [`warmup`](#apple-silicon-mlx).
  Without the `mlx` package, `auto` takes the best PyTorch MPS path the same way.

Inference results, including `video()` and `match_pairs()`, are MPS tensors and `model.device` is `mps`, so tensors
built on `model.device` combine with them. Reusable image embeddings stay on the runner's device. Stereo `run_many()`
keeps returning NumPy arrays for path and array inputs. `backend` reports what runs: an
MLX port that `auto` took has `backend.device == "mlx"`, and `backend.mode` is `"portable"` (plain MLX operations,
`backend.kernels` empty) or `"kernels"` (with the names of the Metal kernels MLX runs in `backend.kernels`). If that
port fails at a call (an operation it lacks, or out of memory), the model falls back to PyTorch MPS once, with a
warning, and `backend` changes with it.
Set `FASTFORKS_MLX=0` to keep `auto` on PyTorch MPS.

## Apple silicon (MLX)

**Choosing MLX.** `device="mps"` picks MLX for you only where it is measured faster or leaner *and* its first call
is cheap (see [What auto picks on a Mac](#what-auto-picks-on-a-mac)). To use MLX anywhere else, pass
`device="mlx"` (any family with a port; `mode="portable"`, or `"kernels"` where the port has kernels): it is often
leaner, but the first call
at each input size compiles the network (seconds for large inputs, see "First call" below). Loading with
`device="mps"` logs at INFO when an MLX port exists. `fastforks info MODEL` lists it as `apple mlx`.

`device="mlx"` runs a model through Apple's [MLX](https://github.com/ml-explore/mlx) instead of PyTorch's MPS
backend. It is a device, not a mode: `mode` and `dtype` keep their meaning, and the result is the same object with
the same outputs.

```python
# pip install "fastforks-core[mlx]"      (Apple silicon, macOS 14+)
from fastforks import stereo

model = stereo.load("crestereo-eth3d", device="mlx", dtype="float16")  # mode="auto": kernels where the port has them
disparity = model(left, right).disparity  # CPU tensor, as from any other device
print(model.backend.mode, model.backend.device, model.backend.kernels)  # kernels mlx ('crestereo_mlx@...:mlx',)
```

- Families: those with a port (the MLX columns of [Other GPUs](OTHER_GPUS.md); `fastforks info MODEL`, row
  `apple mlx`): CREStereo, Depth Anything V2 with its fine-tunes, ResNet-18/50/152, MobileNetV2/V3, RegNet,
  EfficientNet/V2, ConvNeXt/V2 classifiers, ConvNeXt ImageNet-22K and DINOv3 ConvNeXt feature backbones (portable and kernels).
  The DINOv2 and DINOv3 ViTs, DINOv2 ImageNet classification and ADE20K segmentation heads, TIPSv2 and C-RADIOv3
  support portable MLX. RoMa v2 dense matching supports portable and kernels modes in float32. Any other family raises
  `BackendUnavailableError`; nothing falls back to MPS. Without the `mlx` package `load` raises
  `MissingDependencyError` with the pip command. With `device="mps"`, `mode="auto"` also takes a port on its own
  where it was measured faster (see [What auto picks on a Mac](#what-auto-picks-on-a-mac)); `mode="portable"` and
  `mode="kernels"` never do.
- `mode`: `portable` is the network in plain MLX operations, `kernels` adds Metal kernels that MLX runs
  (`mx.fast.metal_kernel`; compiled on the device on first use, nothing to download) and raises
  `BackendUnavailableError` for a port without kernels. `auto` takes `kernels` where the port has them at the dtype
  (logged at INFO).
- `dtype`: float32 or float16, as the card lists them; other dtypes raise `OptionsError`. Without a `dtype` (and
  with `mode="auto"`, or the mode it measured fastest in), a model measured on the M1 Pro runs in its fastest passing
  mode and dtype (often float16, logged at INFO); an unmeasured one in float32. Both are checked
  against the same goldens and tolerances as the PyTorch GPU backends. In float16 the steps that need it stay in
  float32 (the flow and the correlation sums, CREStereo's attention, normalisation statistics, position tables, the Winograd
  transforms).
- Inputs and outputs: as on every other device. Images are converted, scaled, padded and cropped by the same PyTorch
  code, on the CPU (`model.device` is `cpu`); the network input goes to MLX in one copy and the outputs come back
  as float32 CPU tensors in one copy (the memory is unified, so neither crosses a bus). A call has finished when it
  returns: there is nothing to synchronise before timing or reading. Ports that compute on NumPy arrays (see
  "Without torch" below) do the same steps on NumPy arrays and in MLX, with the same results. Besides the usual image types an `mx.array` is
  accepted, laid out like a NumPy image (`HWC` / `BHWC`). `result.backend.device` is `"mlx"`.
- Weights: the same original checkpoints as everywhere else (same download, `FASTFORKS_WEIGHTS_PATH`,
  `weights=PATH`). For CREStereo, Depth Anything, the DINO ViT feature backbones and TIPSv2, the first load converts them to the port's layout (convolutions channel-last, batch norms folded,
  padded channels and Winograd-transformed filters where the port uses them) and stores the result as safetensors in
  `<cache>/mlx/<task>/<family>/`; later loads read that file and need neither the checkpoint nor its unpickling.
  The classification and segmentation heads, ConvNeXt backbones, C-RADIOv3 and RoMa v2 convert their verified weights at each load.
  For ports with a disk cache, a new checkpoint, card revision or layout is a new file; `weights=PATH` files are converted on every load.
- Memory: MLX keeps freed buffers in a cache that is unbounded by default; fastforks caps it per process
  (512 MB on a 16 GB Mac, 1/32 of the memory up to 2 GB on larger ones). `fastforks bench MODEL --device mlx` reports
  MLX's peak of live arrays and that plus the cache.
- First call: most ports run the network as a graph that is built on the first call of each input size (the network
  is exported with `torch.export`, translated to `mx` operations, compiled, and on its first replay the large segments
  are timed once compiled and once eagerly to keep the faster; repeated blocks reuse the first one's decision). That
  takes from a fraction of a second (hand-written ports such as depth-anything-v2, dinov2) through 1 to 10 s (most
  detectors, segmenters, matting and depth nets) to about 20 s (depth-pro, swin2sr) on an M1 Pro, a new input size
  costs most of it again, and the result lives only in the process. Two ways to move it out of the first request:
  `model.warmup([(1080, 1920), (720, 1280)])` calls the model with synthetic inputs of each size at start-up, and
  `FASTFORKS_MLX_PLAN_CACHE=<dir>` keeps the exported graph (without weights: the parameters are bound by name on
  load) and the tuning decisions per model, load options and input size on disk, so a later process skips the export
  and the timing trials. That removes most of the first call's extra time (rt-monster++ kernels fp16 3.8 -> 0.75 s,
  mvsanywhere fp16 2.9 -> 0.42 s, fcn-r101 fp16 1.19 -> 0.26 s beyond the warm call); the translation and MLX's own
  compile still run, and the call that writes an entry costs 0.1 to 0.2 s more than one without the cache. An entry
  takes tens to hundreds of KB. The cache is keyed by the fastforks, torch and mlx versions
  and fastforks' source files, so an upgrade starts it afresh; it is never pruned (delete the directory to reset it).
  Outputs with and without it are bit-identical.
- Without torch: `import fastforks` and the task packages never import torch. A port that computes on NumPy arrays
  (Depth Anything V2 and its fine-tunes so far; `fastforks._core.runner.Runner.arrays`) called with
  `outputs="numpy"` (or after `fastforks.set_outputs("numpy")`) and a converted checkpoint in the cache (any earlier
  load) does not import it either: it decodes the image to NumPy, resizes and normalises on the GPU exactly as
  PyTorch's CPU `F.interpolate` does (bit-identical results), and returns NumPy arrays. That saves torch's import time
  and memory (about 0.6 s and 150 MB on an M1 Pro: Depth Anything V2 S starts and returns its first result in 0.4 s
  instead of 1.0 s) in a process that only runs such ports. Torch is still a dependency
  and is imported for the first conversion of a checkpoint, for torch tensor results and for the other ports.
- Not there: `model.module()`, `model.compile()` and ONNX / TensorRT export are PyTorch features and raise
  `BackendUnavailableError` on `"mlx"`; the outputs carry no gradients.

When it pays (M1 Pro, 16 GB; [MLX](devices/apple-m1-pro-mlx-16gb.md) against [MPS](devices/apple-m1-pro-16gb.md),
same inputs and protocol, each against the fastest MPS mode at the same dtype):

| model | float32 | float16 | peak memory |
|---|---|---|---|
| CREStereo, `kernels`, 994x1482 | 1.24x faster (4.44 s against 5.50 s) | 1.35x faster (3.06 s against 4.13 s) | equal to 14 % lower |
| CREStereo, `portable` | slower | slower | 6 to 10 % lower |
| RoMa v2, `kernels`, 768×1024, default 800/1280 matching sizes | MLX 3.93 s, MPS Metal 3.98 s, portable MPS 5.13 s | — | 4.08 GiB MLX, 6.57 GiB MPS Metal |
| DINOv2 ViT-S/14, ViT-B/14, 224x224 | 1.1x to 1.3x faster | 1.3x to 1.5x faster | about equal |
| DINOv2 with registers, all sizes | 1.1x to 2.4x faster | 1.3x to 2.9x faster | float32: 20 to 40 % lower; float16: equal, ViT-g 29 % lower |
| DINOv2 ViT-L/14, ViT-g/14 | equal | 1.1x faster | float32: 42 % (L), 5 % (g) lower; float16: equal (L), 28 % lower (g) |
| DINOv3 ViT-S/16, ViT-B/16, 224x224 | 1.3x to 1.6x faster | 1.4x to 1.6x faster | about equal |
| DINOv3 ViT-L/16, ViT-H+/16 | 1.03x to 1.06x faster | 1.07x to 1.12x faster | float32: 26 to 28 % lower; H+ float16: 25 % lower |
| Depth Anything V2 and fine-tunes, `kernels`, 994x1482 | 0.89x to 1.08x (S faster, B equal, L slower) | not validated on MPS; 1.2x to 1.35x faster than MPS float32 | float32: S 21 % lower, B / L 15 to 30 % higher; float16: 6 to 40 % lower than MPS float32 |

So MLX is worth choosing for CREStereo in `kernels` mode, for the small and base DINOv2 / DINOv3 backbones, for every
DINOv2 register variant (PyTorch MPS is slow on those) and for Depth Anything V2 in float16 (which MPS does not
offer); for the large backbones without registers it is a way to use less memory, not time, Depth Anything V2 in
float32 is at best equal, and CREStereo's `portable` mode on MLX is there for completeness.

Every per-chip choice of the ports (threadgroup and lane sizes of the Metal kernels, channel padding, Winograd
convolutions, the cache limit, batching both images, `mx.compile`) is one field of one table,
`fastforks._core.mlx.TUNING`, keyed by the GPU architecture MLX reports (`applegpu_g13s` = M1 Pro, `g14` = M2,
`g15` = M3, `g16` = M4, `g17` = M5) with the M1 values as the default, so a port runs on every generation before it
is tuned there. `fastforks env` prints the row in use. On a new Mac, from a checkout:

```bash
python tools/mlx_tune.py           # the MLX golden gates, one micro-benchmark per tunable, the MLX speed survey
python tools/mlx_tune.py bench     # only the micro-benchmarks: prints the TUNING row to add if a value should change
python tools/mlx_tune.py survey --mps && python tools/mlx_tune.py ratios   # MLX against PyTorch MPS on this Mac
```
