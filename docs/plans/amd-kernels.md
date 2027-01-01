# AMD kernels

Goal (2026-12-27): custom kernels on AMD GPUs and very fast runtimes there, as on NVIDIA and Apple. State: all 121 kernel
libraries are built for RDNA 3 and RDNA 4 and published (2026-12-30, `fastforks/kernel-libs`), so ROCm PyTorch on x86-64 Linux or
WSL2 downloads them like the NVIDIA ones. Tuned for the RX 7900 XTX. RDNA 3 is the minimum: older cards have no matrix instruction and
run `portable`.

All numbers here: RX 7900 XTX (gfx1100, 96 compute units), ROCm 10.2, PyTorch 2.14, a rented container under WSL2. Speeds
that get published need native Linux, or a label: under WSL2 the Windows driver runs the GPU.

## How it is built

- `tools/build_hip_kernels.py [LIB ...]` compiles the NVIDIA sources with the stand-in headers in `kernels/hip/` and
  writes `manifest.hip.toml` per library. Upload the binaries before the manifests are pushed (`tools/stage_hf.py kernels OUT --only-hip`).
- The NVIDIA manifests hash the `.cu` / `.h` files, so AMD variants never edit them: shared code goes to `kernels/hip/*.h`,
  a library's own to `<lib>/<name>.hip.cu`, which may `#include` the original.
- cuDNN has no AMD counterpart. `hip/fused_conv.h` replaces it: convolution, bias, activation, residual and scale in one
  launch. MIOpen (through PyTorch) stays the fallback for shapes it does not take.

## What makes a kernel fast on RDNA 3

- **Matrix instruction** (`multiply(a, b, c)` in `kernels/hip`): 16 x 16 x 16 fp16 products summed in fp32 in 32 clocks. Lane
  `l` gives row `l & 15` of A and column `l & 15` of B; the result has column `l & 15` and rows `2e + (l >> 4)`.
- **A lane owns a row or a query** and reads its operands from global memory; one wave per block is mostly best. Attention
  is `S^T = K Q^T`, then `O^T = V^T P^T`. Write data in the order in which the next product reads it.
- **A wave waits about 160 ns for the loads of each step.** A GPU that is not full, or full of waves with few products
  each, gains from more waves: 8 that each sum up an eighth of the channels (`Split`) take 105 us for 15 x 1024 -> 32
  channels at 8 x 6, 7 x 7, one takes 314. This also beat sharing cache lines through shared memory (the former
  `Staged`) for narrow outputs. The products alone reach 75 to 96 % of the peak.
- **Registers:** a kernel without `__launch_bounds__` gets 96 vector registers and spills. The build passes
  `--gpu-max-threads-per-block=256`; a kernel launched with more threads then fails with error 719 and needs its real
  limit declared in a `.hip.cu` before the `#include`.
- **Scratch:** `cond ? a[i] : a[j]` on array elements forces the arrays into scratch memory (`in_upper` takes values
  instead). Unrolled loops of loads and sums do the same: the compiler puts the sums off and keeps every loaded value, until an
  `asm volatile` pins each sum (`igevpp_kernels.hip.cu`). Kernels with 1.6 KB or more per thread hung great-igev at
  994 x 1482; without scratch it takes 337 ms, `portable` 2125.
- **Parameters:** HIP drops a struct at the end of the parameter buffer if its trailing padding is missing.
- **`__syncthreads()` costs more than a barrier:** HIP adds fences for global memory, so every wave waits for its outstanding
  loads and empties its L0 cache. Where a block shares data through shared memory only, `sync_shared()` (`hip/wmma.h`) orders
  that memory alone. The loads of the next stages then run during the products (`Shared` in `hip/fused_conv.h`).
- **Host time:** the launch itself takes 2 to 4 us, a whole step from Python about 15. Models that replay a CUDA graph (it works
  on ROCm) do not pay it; there a launch costs about 3 us, so fusing still helps.
- **How to time a step:** capture a graph of at least 60 copies (submitting and waiting adds 70 to 190 us per graph under WSL2:
  an `add_` takes 29 us in a graph of 6, 5 in one of 120) and replay it, after 0.25 s of work (the clock ramps up: LayerNorm
  26 us cold, 7 warm) and with other weights in every copy (a ViT-B block takes 107 us on weights still in the caches and
  126 in the network). Back-to-back calls from Python time the host.
- **Two clock states** (2026-12-29): the card also switches by itself, in the middle of a process, between two speeds a third apart.
  Two versions of a kernel compare only within one process, on the same data and in random turns, by the ratios within a turn.
- **Two speeds:** a model that writes little gets slower 1 to 3 s after loading, in steps: efficientnet_v2_s 2.95 -> 3.42 ->
  3.67 ms (`portable` 4.55 -> 5.12), vit_base 1.77 -> 2.04 (`portable` stays at 1.91). Probably the memory clock, which WSL2
  does not show. Every model call on AMD therefore sends 640 MB of writes, 1.4 ms, each 0.5 s (`_keep_amd_speed` in
  `_core/model.py`): the high speed then lasts. The same amount spread over the calls, reads and small operations do nothing.
  Measured on WSL2 with an RX 7900 XTX only.
- The first second of calls is slow too (the clocks rise, and the graph cache tries both ways): TEED 4.5 ms, then 0.83. The survey
  warms up for at least 3 s on AMD.
- Scratch memory: a kernel that runs out of registers keeps the rest in the private memory of its queue, which the runtime
  enlarges at the first launch that needs more. With work still on the GPU that ended in `MEMORY_APERTURE_VIOLATION`, a queue
  that stands still and a timeout (C-FoundationStereo at once, MVSplat and DepthSplat after 100 calls; WSL2, ROCm 10.2), always
  at the same command, and never with a wait after each launch. `HSA_NO_SCRATCH_RECLAIM=1` and
  `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` did not help. Now the first launch with more scratch memory waits for the GPU, and a
  shared library reserves 512 bytes a thread when it loads (`_SCRATCH` in _core/kernels.py, `hip/scratch.cpp`).
  PyTorch's own kernels can need more: `topk` up to 4236 bytes, attention (AOTriton) 2372 in fp16 and 5152 in fp32. That
  hung HQ-SAM ViT-H in 2 of 3 runs and ended portable S2M2-XL and FoundationStereo ViT-S. So these two wait for an idle
  GPU as well, once per shape, in calls whose inputs have new shapes (`idle_for_scratch`); a reserve for them would cost
  every model 250 to 500 MB.
- Portable fp16 misses of its reference on this card only: RAFT-small, TAPIR and BootsTAPIR pass with
  `MIOPEN_DEBUG_CONV_WINOGRAD=0` (MIOpen's Winograd rounds more coarsely than ours); YOLOX-m does not, and HitNet
  Middlebury is at the limit either way. All of them pass in fp32, and in fp16 with our kernels.
- `fvm_deconv` on AMD GPUs took the next row's first pixel for the last column's tap beyond the map (up to 2026-12-28: a filter's
  row read as one tap in `hip/fused_conv.h`, right only where it ends inside the map), and at the end of the map whatever lay behind
  it: MonSter and OMNI-DC returned NaN on some calls. How it was found: the same calls failed in every run, whatever the settings;
  then free memory was filled with NaN and a `TorchDispatchMode` looked for the first operation that got one.
- The GPU of the first rented machine stopped at 07:21 UTC on 2026-12-28 after SeedVR2-3B's portable row: every process stalled at
  its first launch, also after a restart of the container. A new machine was the only way out.
- TripoSR's decoder (`triposr_ops.hip.cu`): 192 -> 85 ms. The CUDA kernel's 67,840 bytes of shared memory do not fit into 64 KB, so
  AMD GPUs had run PyTorch's layers. Other libraries whose `supported` compares with `shared_memory` may fall back the same way.
- Compare a row of an AMD GPU only with one of the same `scene`: sapiens2-pose, gnm-head, gnm-landmarks, midas, unik3d, zoedepth and
  bridgedepth have photos in docs/data/speed.jsonl and synthetic inputs (more people) on the rented machine.
- 76 of 1110 kernels have scratch memory (2026-12-28, `llvm-readelf --notes`; without `reserve_kernel` and the `nvidia_*` ones that
  AMD GPUs never launch 60 or so). The largest that run: ransac 64 KB a thread, halo_conv 13 (off on AMD), aliked_stem 2, dw_conv
  7 x 7 1.2, ocr_levels 1, s2m2 1, gdino 0.8, torch_ln 0.7. Candidates for a faster `.hip.cu` or smaller tile.
- MIOpen's Winograd convolutions are slow on planes of exactly 2^n pixels, whose channels compete for the same cache lines: 128 -> 64
  channels at 512 x 512 770 us, at 511 or 513 x 512 300. Our kernels do not call them any more (2026-12-30), `portable` does.
- **Rows that are 2^n bytes apart** lie in the same part of the memory, and blocks that all start their sums at channel 0 wait for it
  together: 1024 tokens x 512 -> 2048 took 61 us, x 504 44. Each block of filters of a product now starts 256 bytes further along
  the row and goes on at 0 after the end (`start` in `hip/fused_conv.h`, 2026-12-29), as AMD's libraries do (`StaggerU` in Tensile):
  44 us; 1024 x 1024 -> 1024 1.3 to 1.7 times as fast, by layout. By filter, not by row: all rows of an output channel round alike.
  Convs of more taps do not gain.
- **Every launch loads its code again** (2026-12-29): the instruction cache is cold after a launch, also for the same kernel and in
  a replayed graph. On top of an empty kernel (5.2 us on a PC with a Ryzen 5 3600, 2.8 with a faster processor) a launch costs
  1.15 us per KB of code that runs, and 0.2 us per jump over 200 bytes or more. Steps repeated in a loop cost a fifth of that.
  The hardware's prefetch is already at its maximum (`INST_PREF_SIZE`, 8 KB), and no setting of the runtime helps (16 tried). So
  kernels for small steps should be short: loops that shift registers down instead of an unrolled copy per piece, and separate
  versions without what a launch does not need (`Case` in `hip/fused_conv.h`: no scale, shift or rare step; a plain product; no activation).
  In one process, old and new in turns, in graphs of 60:

  | Kernel | Times as fast |
  |---|---|
  | Products of 197 to 1370 rows, 256 to 3072 channels | 1.08 to 1.46 |
  | 1 x 1 convs, 20 x 20 to 80 x 80 | 1.09 to 1.39 |
  | 3 x 3 convs | 0.98 to 1.07 |
  | Depthwise 3 x 3 (`dw_conv.hip.cu`) | 1.04 to 1.26 |
  | Depthwise 5 x 5 and 7 x 7, against the tiles used before | 1.02 to 1.40 |
  | Residual and LayerNorm in one (`torch_ln.hip.cu`) | 1.07 to 1.25 |
  | Attention (`flash_hacc.hip.cu`: full-width rows have code of their own) | 1.04 to 1.20, 48 channels 1.61 |
  | Stem conv (`fvm_mb.hip.cu`: one activation in the code instead of one per channel) | 1.58 to 3.22 |
  | Stem conv with its pool (`fvm_r3.hip.cu`) | 1.09 to 1.44 |
  | LayerNorm alone | 0.99 to 1.10 (unrolled: a loop was slower for most sizes) |

  No gain: loading four steps of a product ahead, touching all inputs at the start.
  Of 36 small models (0.6 to 1.7 ms) the kernels take 50 to 90 % of a call; the rest is the submission and the wait for the
  end. What is left there: CoAtNet, EfficientFormerV2 and SHViT make 20 to 27 layout copies with PyTorch's kernels, a fifth of their kernel
  time; a 7 x 7 stem with its pool takes 56 us at 224 x 224.
- **Values from another lane** (`eight`, `opposite`, shuffles) have to be read outside of every branch that a lane of the pair may
  skip: inside, the other lane gets what was left in the register. The outputs of 8, 24 or 40 channels showed it, multiples of 16 do not.
- A small launch costs 2.8 us in a replayed graph and 4.7 from PyTorch. Of 14 settings of the runtime (`HIP_FORCE_DEV_KERNARG`,
  `DEBUG_HIP_GRAPH_*`, `DEBUG_CLR_*`, `ROC_AQL_QUEUE_SIZE`, ...) none saves more than 0.3 us. Florence-2 makes 2600 small steps a call:
  it needs fewer launches.
- rocBLAS is slow on products that sum over thousands of rows (256 x 8192 times 8192 x 16 in fp32 226 us, in 16 parts 37).
- Under WSL2 the first launch after an idle GPU costs 75 to 100 us, and so does waiting for its end; no setting of the runtime
  changed that. A MobileNet of 0.6 ms spends a third of its call there, in both modes.

## What runs where

| Step | Choice |
|---|---|
| Real-ESRGAN's trunk from 160 x 160 on | PyTorch's convs on NCHW slices of one buffer (`_planar_blocks`): 512 x 512 194 -> 116 ms |
| 3 x 3 conv of at least 1.5 GMAC, 32 channels in and out each and more than 128 together, on enough pixels for the weight (`fits_winograd`), dilated ones too; volumes from 48 channels together on | Winograd F(4 x 4, 3 x 3) (below): 256 -> 256 at 100 x 152 264 -> 126 us |
| other convs | direct tiles, chosen by filters and tiles per SIMD (`run_tile`) |
| grouped conv (`fvm_gconv2`) | one wave per 16 pixels x 32 filters: RegNetY's 11 groups of 112 at 14 x 14 22 us, PyTorch 54, the translated kernel 444 |
| conv without horizontal padding (patch embeddings, 2 x 2 and 4 x 4 downsampling) | a row of the filter is one tap: 16 x 16 x 3 -> 768 23 us, before 57, PyTorch 73 |
| products with rows of at least 3072; of 2048 above 2e8 MACs; of 1280 above 7e9; without an epilogue of 512 above 7e8 (`by_cublas` in `kernels/_gemm.py`) | hipBLASLt (`F.linear`), then our epilogue: 257 x 5120 -> 1280 75 us, ours 92; 4097 x 1536 -> 6144 867 and 1030 |
| other products | ours: 577 x 768 -> 3072 with GELU 47 us, hipBLASLt 62; 8192 x 384 -> 1536 146 and 166 |
| attention below 40 rows per SIMD (head dim 64; 4 for 72 to 80, 24 for 128, 45 for 32 and 48: `_AMD_WORTH_GROUP`) | PyTorch, 197 tokens x 12 heads: 18 us, ours 25 |
| attention with at least 64 to 128 queries, no mask, head dims 32 to 128 | blocks of 4 waves that share their keys (below), 8 waves from 8192 queries on |
| memory attention of SAM 2 / 3 | ours for 64-wide values (145 -> 3.1 ms, PyTorch 5.8), PyTorch for 256 |

Attention, shared keys (`GROUP` in `hip/attention.h`): each wave of a block loads 16 of 64 keys and values (transposed) to shared
memory, for all four. Waves that each read all keys from global memory wait for it, most of all when heads and q, k, v are
interleaved in memory: 16 heads x 10280 tokens x 64 8.2 ms with packed heads and 37.9 interleaved, shared 6.5 and 6.6, PyTorch 13.6.
Packing K and V first is slower than the shared form. Models (kernels before, now): Pi3 662 -> 470 ms, Pi3X 755 -> 543,
prompt-depth-anything-s 13.4 -> 10.9, SigLIP so400m 14.4 -> 12.5 (the last two alternating on one GPU).

MVSAnywhere's cost volume (`mvsa_cv_amd`): an MLP of 23-32-32-2 on 9.2 million samples, in fp32 one value at a time 24.7 ms. A wave
now takes 16 pixels x 8 planes with the weights in registers and multiplies fp16 tiles: the model 63 -> 33.6 ms (RTX 5060 Ti 33.9).

Grounding DINO's text and image products (`gdino.hip.cu`): the translated CUDA kernels took 2.9 and 3.3 ms a layer (4.5 GMAC each),
these 0.4 and 0.7. The image side multiplies with the values turned beforehand, the text side transposes tiles of both factors.
Model 39.5 -> 23.7 ms (RTX 5060 Ti 26.8). GMFlow's global matching (`match.hip.cu`, 32640 x 32640 x 128): 17.8 -> 7.6 ms with keys
shared by 4 waves; with the shared-key attention scale1 139 -> 94 ms (RTX 5060 Ti 95), scale2-things 304 -> 209 (227).

Three more, old and new in turn on one GPU: CoTracker3's `correlate_amd` (a wave for a window, no shared memory) 77 -> 67 ms,
MemFlow's 15 x 15 depthwise conv (rows of the input times a band matrix of the taps) 199 -> 184. OneFormer's `mask_cls` 13.4 -> 8.5
ms of 44: the resizes of 250 masks, not the product, take most of it.

In turn as well: Restormer with `gram{D}_amd` (one wave per partial sum, tiles transposed in the kernel) 64.8 -> 57.9 ms, TAPNext
with `recurrent_update_amd` 270.8 -> 258.5, DAT light 51.9 -> 51.3. Many small launches keep most of the time of these.

ALIKED's kernels (`aliked_stem.hip.cu`) ran out of registers: 212 values of the score head, 500 of the stem and 155 of block2 went
through scratch memory. Without that: score head 5.65 -> 0.6 ms a call, stem 2.98 -> 0.40, block2 1.98 -> < 0.35; in turn LightGlue
20.5 -> 11.6 ms, FlexGlue 67.6 -> 62.9. Compile with `-S --offload-device-only` and read `.private_segment_fixed_size` and
`.vgpr_spill_count` of each kernel. The cause is an unrolled loop whose loads all run ahead: `#pragma unroll 1` on the outer loop, and
weights that a whole wave shares through scalar loads (address space 4). Of the others that spill, AMD GPUs do not launch halo_conv's
and dw_conv's unrolled 7 x 7 (`dw_tile7` is 2 to 4 times faster there); not looked at: ocr_levels' db_head, fs, cfs, ransac.

How to find such kernels: a wait at every launch, then compare the time of a kernel with its multiply-adds at 25 to 30 TMAC/s. Those
translated from `mma16816` reach 1 to 5; without a `.hip.cu` yet: ema_vfi, halo_conv, key_sampling, ocr_levels.

SAM's global attention (`flash{D}s_rp_*`): the bias of the rows and columns of the image is added to the scores inside the shared-key
kernel, at 64 and 80 values per head; before, PyTorch got a mask of 4096 x 4096 per head. ViT-H 140 -> 91 ms, HQ-SAM ViT-H 142 -> 92.
MoGe-3's sparse conv (`sparse_conv.hip.cu`): a block gathers the voxels and filters of a tap to shared memory for all its waves and
skips taps that none of its 64 voxels has: 2 to 5 times as fast as the translated kernels, the model 149 -> 107 ms.

What a step of the attention loop consists of (`flash64s_2x4`, 2 x 16 queries, 32 keys): 36 matrix instructions and 400 to 540 others,
for the exponentials, the shuffles between the halves of a wave and copies. Two cuts on 2026-12-30: rows of `V^T P^T` in the
instruction's own order (even ones first) on both sides, and sums rescaled only when a query finds a new highest score. 1.02 to 1.06
times as fast from 2000 tokens on, the same below. The kernel uses all 256 registers.

Rows of different sessions differ by up to 20 % for models below 20 ms: judge a kernel by runs of both trees in turn on one GPU.

**Large 3 x 3 convs run on 4 x 4 tiles** since 2026-12-30 (`winograd` in `kernels/fvm_conv`): `fvm_tiles` transforms the map and the
weight, `winograd_kernel` multiplies them, turns the sums into pixels and applies our epilogue, all in one launch. 36 products for 16
pixels instead of 144, no layout change, and the sums, as large as the tiles, never go through memory.

- Rounding decides the points. With the usual 0, 1, -1, 2, -2 the mean error is 2.4e-3 of the mean output, with 0, +-5/8, +-3/2 it is
  1.1e-3 to 1.6e-3 for noise (MIOpen 1.0e-3 to 1.4e-3, direct 1.8e-4) and 4.4e-4 for smooth maps (MIOpen 1.0e-3). The powers of two sit
  in the sums' transform, so that tiles and filters keep the size of map and weight. The four corner pixels of a tile have twice the
  error of the inner ones, the largest one of a million values is 2 to 3 % of the mean (MIOpen 1 to 2 %). A NaN fills its tile.
- Tiles and filters lie in memory as the matrix instruction takes them, 16 x 16 values after each other, a column's 6 points in a row
  (`Winograd::at`). With the 36 matrices one after the other the same kernel took 1.6 to 5.6 times as long from 256 channels on (512
  -> 512 at 64 x 96: 955 and 170 us).
- The tiles stay in the card's cache (96 MB): parts of 64 MB are the best of 8 to 128. A weight whose filters do not fit (1280 -> 1280)
  takes ten times as long to transform as half of it; strips of it do not help, as each leaves too few blocks to fill the GPU.
- Blocks of 16 tiles or 16 filters instead of 32 x 32 are slower, except on the smallest maps.
- A dilated conv takes the pixels of a tile as far apart as the filter's.
- Volumes: every input plane is transformed once, and an output plane sums the products of `T` of them with the filters' `T` parts.
  Transforming them for each output plane again, as the first version did, takes 1.2 to 1.7 times as long. 96 -> 96 at 12 x 62 x 92 with
  3 taps: 286 us (direct 681); 72 -> 32 at 16 x 256 x 384 1.90 ms (4.5); 32 -> 32 at 48 x 136 x 240 0.91 (1.17). The choice takes 1.6 %
  more than the faster one over 840 random shapes, the direct kernels alone 74 %. Planes of fewer than 8 tiles stay direct.
- The choice (`fits_winograd`) takes 1.4 % more than the fastest over 4839 random shapes; the one before 30 %. MIOpen was the fastest
  for 2 % of them, so our kernels do not use it for 3 x 3 convs any more. With it went its search and compilation in the first call
  after installation (MonSter 7.1 s, now 1.3).
- Before this kernel (the same day) hipBLASLt multiplied the matrices. It is nearly as fast from 256 channels on, but half as fast where
  the channels are no multiple of 128 (128 -> 160 at 120 x 584: 490 us, now 191), and the sums went through memory twice.

33 models, the version of the morning and this one in turns on one card, ms (with neither, on another day): Depth Pro 244 -> 237 (280),
RAFT-Stereo 200 -> 190 (229), IGEV++ 264 -> 248 (277), Selective-IGEV 227 -> 216 (241), MonSter 479 -> 468 (510), FoundationStereo
ViT-S 682 -> 662, TotalSegmentator 675 -> 639, GwcNet 68 -> 64, Lotus 74 -> 70, Marigold's normals 80 -> 76, FCN 14.4 -> 12.1, PSPNet
14.8 -> 12.2, DeepLabV3 19.2 -> 16.2, V3+ 15.6 -> 13.1, HED 3.1 -> 2.9, RAFT-small 17.4 -> 16.3. None is slower; WAFT, TAPIR, MoGe-3, HitNet,
YOLOX-x, SAM ViT-H, ISNet and U2-Net stay within 1 %. Models of a few ms need 3 s of calls before the timed ones: with 18 calls in all
the same build of U2-Net took 3.7 to 9.6 ms.

The volumes' own tiles on top, ms: TotalSegmentator v3 640 -> 571, PSMNet 70 -> 62, Cas-GwcNet 84 -> 76, CFNet 82 -> 76, GwcNet 64 -> 58,
TotalSegmentator 3 mm 21.4 -> 19.7, Fast-FoundationStereo 72.7 -> 70.3, IGEV 172 -> 170, FoundationStereo ViT-S 665 -> 658.

**`conv_brick` for AMD** (the same day, `volume_conv` in `kernels/fvm_conv`): the nnU-Nets' chains of 3 x 3 x 3 convs with instance norms.
The transform reads the input where it lies: up to two joined volumes, one of them the cells of a 2 x 2 x 2 upsampling, each with its
pending norm and activation. `winograd_kernel` sums the moments for the next norm while it writes. So the norms' two passes, the join,
the upsampling's bias and its layout change are gone. TotalSegmentator v3 576 -> 455 ms, nnInteractive 67.4 -> 58.0.

- **More than 240 registers can halve a kernel's speed.** An RX 7900 XTX has 1536 per SIMD, given out by 24: up to 240 six waves fit, from
  241 on five. A block of six waves then runs alone on its compute unit instead of in twos. The kernel with moments took 272 ms of
  TotalSegmentator's GPU time with 256 registers, 205 with 241 and 244, 161 with 240 (`amdgpu_num_vgpr`). From five blocks per unit on it
  does not matter: `Shared<2, 2, 2, 2>` and `Alone<2, 4>` held to 120 and 144 registers (`amdgpu_waves_per_eu`) got 0 to 28 % slower. No other
  kernel of the 121 libraries is this close above a limit where one block becomes two.
- Smaller RDNA 3 chips (gfx1102, 1103) have 1024 registers per SIMD ([AMD's table](https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html):
  512 instead of 768 KiB for four SIMDs). There these blocks always run alone: expect less from this kernel on them.

Other filters stay direct: 1 x 5 and 5 x 1 at 256 x 376 849 and 794 us, MIOpen 2081 and 1379; 5 x 5 and 7 x 7 up to 1.4 x.

The rules in `cudnn_hacc` that keep a conv on cuDNN because it is faster than ours there sent it to PyTorch on AMD GPUs: 3-D convs
of few channels (16 -> 16 at 12 x 288 x 768 17.5 ms the first time, ours 0.6), heads and stems (32 -> 1 at 540 x 960 365 us, ours
107). They are ours now. With all of this: CFNet 278 -> 86 ms, IGEV-Stereo 266 -> 226, IGEV++ 368 -> 300, GREAT-IGEV 349 -> 288,
CREStereo 218 -> 185, PSMNet 86 -> 76.

HIP reports 48 compute units for the RX 7900 XTX: pairs of units, of two SIMDs each. Until 2026-12-29 `run_tile` and `flash_hacc`
took them for 96 and saw twice the work per SIMD, so small products got tiles for large ones. With 192 SIMDs, the staggered start and
limits fitted to 64 products and 21 convs, the layout is 2.5 and 0.8 % slower than the best of eight (before 17 and 7 % slower than
now), and the choice between ours and hipBLASLt 1 % slower than the better one (before 10 % slower than now). These products had up to
1370 rows; ViT-H and larger models at thousands of tokens became slower (Sapiens2 1B 503 -> 528 ms). Since 2026-12-30 the limit is
fitted to 451 products of up to 32400 rows: 492 ms, MEMFOF 652 -> 644. How to measure a step:
a graph of 60 of them with weights of their own, the variants in random order; a graph's start and end cost 70 to 190 us under WSL2.
24 models with both builds in turn on one card: 1.03 times as fast in the geometric mean, from 0.986 (SegFormer-B5 7.87 -> 7.97 ms) to
1.10 (RTMDet-m person 5.31 -> 4.81 ms); CLIP B/16 2.00 -> 1.84, Restormer 56.1 -> 52.8, DRCT 343 -> 334.

## `portable` and the layout of PyTorch's convolutions

ROCm PyTorch converts channels-last convolutions to NCHW and back unless `PYTORCH_MIOPEN_SUGGEST_NHWC=1`. Loading a model
on an AMD GPU sets it if the user has not. It is not better everywhere (`portable`, ms, unset / set):

| Model | unset | set |
|---|---:|---:|
| convnext_tiny, 224 x 224 | 3.7 | 2.9 |
| depth-anything-v2-s, 518 x 518 | 7.8 | 6.0 |
| hrnet-w32, 1080 x 1920 | 16.7 | 13.9 |
| raft-small, 1080 x 1920 | 96.2 | 92.6 |
| fcn-r101, 1024 x 2048 | 24.3 | 26.7 |
| nafnet-gopro, 720 x 1280 | 211.6 | 223.7 |
| raft-stereo-middlebury, 994 x 1482 | 336.7 | 449.1 |
| realesrgan-x4plus, 512 x 512 | 201.1 | 290.4 |

MIOpen's large 3 x 3 convolutions are faster in NCHW. A comparison of `kernels` with `portable` must say which setting it
used. Open: choose it per model.

## Known differences

- NAFNet's golden misses by a little on the saturated synthetic image. On photo-like images its error against fp32 equals
  that of `portable`. MobileSAM's scores miss the same way: on 12 varied images the worst error is 0.0012, `portable`
  0.0010. No tolerance was changed.
- MoGe-2 is at its limit: the mean depth error with `kernels` is 0.0028 to 0.0031 from run to run, the limit 0.003, so its
  golden sometimes fails. `portable` is at 0.0114, within its own wider limit.
- RAFT's correlation tile is 1.7 to 4.4 times as fast as the translated one on smooth flow only; on very rough flow 0.95 to
  1.75 times.
- Tests that fail on AMD because they assume NVIDIA: the routing assertions of `flash_hacc`, kernel names in the
  `flash64` guard, `test_shared_library_loads_on_an_older_minor_driver`. Tests that miss their bound by rounding:
  `torch_resize`, `conv_epilogue`, `entmax`, `few_rows`, `head_conv`, `aliked_stem`, `torch_ln`, `ocr_warp`, `ema_vfi` (7e-5
  instead of 1e-5) and one label resize (2 of 410700 labels, exact ties). `conv_brick` has kernels of its own on AMD
  GPUs since 2026-12-30, its tests are in `tests/test_amd_planes.py`.
- A 1 x 1 conv of 3072 or more channels goes to hipBLASLt, which stores its sums in fp16 before our epilogue scales them: sums beyond
  65504 become inf, as in `portable` (PyTorch's conv, then the norm). Our own tiles sum and scale in fp32
  (`test_sums_beyond_fp16[1024-1-...]` failed for that reason until 2026-12-29).
  Not looked into: `test_grounding_dino_fusion`.
- No rows for SeedVR2-7B, tried four ways on 2026-12-30. It keeps 15.2 GiB of transformer blocks in page-locked main memory. With 16 GB of main
  memory in the container `portable` aborts and `kernels` does not end within 300 s; with 32 GB both modes end in `hipErrorIllegalAddress`
  and the card is dead afterwards; with `stream=False` (all on the card) the whole PC stopped to answer, before or while the model
  loaded. The cause is not known. Do not try it on a rented PC again; a machine of our own, or Linux without WSL2, would show whether it
  is WSL2. SeedVR2-3B (6.2 GiB) runs: 1513 and 577 ms.

## Next steps (2026-12-30)

One generation first: RDNA 3, tested on the RX 7900 XTX. It counts as done when these four hold.

| Criterion | State |
|---|---|
| Every model has both timings or a known reason | 641 of 644. MediaPipe face and hand have no kernels on any GPU, on purpose (their cards say why). SeedVR2-7B has no timing: it ends in a hang of the card or of the PC under WSL2, see above |
| No wrong results or crashes, every miss of a reference explained | BiRefNet hung in 5 of 51 starts, now in none of 220 (see "Hangs under WSL2"). 10 kernel rows miss, all by fp16 rounding. 7 of these models miss on NVIDIA cards too (`depthsplat-small-re10k`, `efficientvit-sam-l1`, `lw-detr-xlarge-coco`, `marigold-v2-depth`, `mobile-sam`, `rtmo-t`, `rtmpose-x-halpe26-384`), `rf-detr-seg-s/m/xl-coco` here alone: as far from fp32 as `portable`, see above. 8 portable rows miss, which ones changes a little from start to start (`yolox-m`, `rtmo-t`, `rtmo-m`), see "Misses of `portable`" below |
| No model slower with kernels than in `portable` | None, the least gain is 1.04 (C-RADIO v4 H, large ViTs: item 3 below). Median of all models: 2.1 times as fast |
| Kernels known to be slow are fixed or do not matter | the list below |

**Kernels, by what they would save** (GPU time of the step, of the model's call):

1. Done on 2026-12-30: 4 x 4 tiles for large 3 x 3 convs, dilated ones too (above). Left in MonSter and DEFOM: attention, 103 and 102 ms.
2. SAM's windows: packing 6 ms and attention 7.4 of ViT-H's 91. The kernel with the position bias could read the windows in place.
3. Large ViTs at 224 to 336 pixels, 1.02 to 1.12 times as fast as `portable`: their time is in products that both modes give to
   hipBLASLt, which reaches 38 to 43 TMAC/s where ours reach 33 to 41 (the card's peak is 59). At 257 rows both reach 20 to 25, and the
   products are not the limit: blocks of 128 rows or columns, 8 or 16 waves that share their data, and tiles without the empty rows
   of the last block (63 of 64 at 257) change nothing (2026-12-30, ten layouts, 24 shapes, in turns). Only fewer launches are left.
  In Depth Anything V2-L (2035 rows) the products take a fifth longer than alone, whichever kernel computes them: all by ours 30.0 ms,
  all by hipBLASLt 29.0, today's choice 29.6. Rows further apart than 2^n bytes: up to 3 %, 8 % for a weight of 4096 columns at 577 rows.
4. Done with 1: dilated 3 x 3 convs (ResNets with output stride 8).
5. TotalSegmentator's volume convs of up to 16 filters, Florence-2's 2600 launches, SegFormer's layout copies.
6. Translated from NVIDIA with matrix products still in them: `ema_vfi`, `halo_conv` (off on AMD), `key_sampling`, `ocr_levels`.
   With scratch memory: `ransac` e5pt_hypotheses (64 KB a thread), `ocr_levels` db_head_f16, `torch_ln` k16.

How a target is found: GPU time by kernel (PyTorch's profiler, Python stacks off), then the step's multiply-adds divided by its time.
Below 15 TMAC/s a matrix kernel of its own pays: SAM's attention with position bias 140 -> 91 ms, MoGe-3's sparse conv 149 -> 107.
From 25 on little is left: Sapiens' transposed convs take a quarter of the model but run at 36, TripoSR's MLP a third at 25 with its
activations.

**Then, before anybody else can use it:** publish the binaries and manifests, one timing on native Linux (all numbers here are WSL2), and
Windows ("Native Windows" below).

## Other cards (2026-12-30)

The decision: RDNA 3 is the minimum, and on every other card the kernels only have to be right. Tiles and limits are tuned on the
RX 7900 XTX alone, and only its timings go on the website. Each library has three builds, and `select_gfx` takes the card's own or
its generation's:

| Build | Cards | State |
|---|---|---|
| `gfx1100` | RX 7900 XTX, XT, GRE | tuned and measured |
| `gfx11-generic` | RX 7800 XT, 7700 XT, 7600; laptop chips of RDNA 3 and 3.5 | right on an RX 7900 XTX, which runs these files too: the GPU tests and 61 models that load every library a model uses, but SeedVR2's. No such card was free to rent |
| `gfx12-generic` | RX 9070 / XT, 9060 XT (RDNA 4) | right on an RX 9070 XT: the GPU tests and 652 of 660 models ("The full check" below) |
| none, `portable` | newer chips with generic targets of their own (`gfx1170`, `gfx1250`) | until 2026-12-31 `select_gfx` gave them the builds above, which cannot run there |
| none, `portable` | RX 6000 (RDNA 2): no matrix instruction. Instinct MI200 to MI350 (CDNA): 64 lanes a wave, every shuffle changes | only if somebody asks |

- **RDNA 4 has other matrix instructions.** A lane gives 8 values instead of 16 and gets consecutive rows instead of every other one.
  `multiply` and `own_columns` in `hip/wmma.h` hide it: they put the rows of A in the order 0 2 ... 14 1 3 ... 15 first
  (`permlane16`), so a result has RDNA 3's order and no code around a product changes.
- **RDNA 4 counts blocks in y and z with 16 bits.** A launch of 1 x 65536 x 1 blocks runs, 1 x 70308 x 1 ends in
  `hipErrorInvalidConfiguration` (PSMNet, C-Fast-FoundationStereo: large volumes with 8 outputs). x has 32 bits. NVIDIA allows 65535 in
  y and z, so only launches of our own for AMD can be too tall: with `FLAT_GRID` they put all blocks in x (`GRID` in
  `hip/fused_conv.h`). A new `.hip.cu` with a grid of its own has to do the same.
- PyTorch calls the RX 9070 XT compute capability (12, 0), as NVIDIA's Blackwell. Every choice by generation goes through
  `kernels.compute_capability()`, (11, 0) on all AMD cards.
- `gfx11-generic` against gfx1100 on the RX 7900 XTX: 60 models take 0.2 % longer (median), at most 4 %; RAFT-Stereo once 6 %. LLVM's
  manual warns of that: it cannot use all registers of gfx1100 and 1101.
- To tune another card one day: the limits in `run_tile` (SIMDs per card), then the 20 slowest models. Steam's shares in November 2026:
  RDNA 4 2.84 % of all PCs, RDNA 3 2.16, RDNA 2 2.92.
- The compiler does not repeat itself for `nmf` and `fvm_r3`: two builds of one source differ in their code. The other 119 come out the
  same, so comparing `.text` shows whether a change reached RDNA 3.
- A PC with built-in graphics: PyTorch may list them first (RDNA 2, no matrix instruction), and `default_gpu()` skips them. On one
  rented PC even a plain PyTorch launch on the RX 9070 XT hung next to them. Test one before anything else.

### The full check on the RX 9070 XT (2026-12-31)

`tools/rocm_check.py` runs every model with kernels, compares it with its reference and, after a miss, tries `portable` too. It downloads
beside the runs and deletes weights no other model needs, so 45 GB of disk are enough for the 397 GB of the 641 models that anybody can
download. The 19 with restricted access ran on their own. Not checked: SeedVR2-7B, which hangs, and MediaPipe's two, which have no kernels.

652 of 660 match. The others:

| Model | Why |
|---|---|
| `mobile-sam`, `rtmpose-x-halpe26-384`, `depthsplat-small-re10k` | narrow misses that the RX 7900 XTX and NVIDIA cards have too |
| `rtmo-t`, `efficientvit-sam-l1` | miss in `portable` as well |
| `marigold-v2-depth` | 0.025 with kernels, 0.048 in `portable`; also misses on the L4 and L40S |
| `depthfm-v1` | 0.023 (limit 0.02) on the reference's image only. On nine copies of it with noise of up to 2 grey levels kernels are closer to float32 than `portable` in every one: 0.003 to 0.009 against 0.006 to 0.014. The output is stretched between its smallest and largest pixel, so one pixel moves all of it |
| `lw-detr-small-coco` | 1.5 % over a tight limit in some calls, not in others; `portable` varies as much |

- 13 models timed in both modes: 1.13 (`parseq-tiny`) to 10.4 times as fast (`dfine-n-coco`), median 2.23. No rows for the website: the
  tiles are those of the RX 7900 XTX.
- Open: `codeformer` gave one wrong picture in the full run. About 190 repeats, also after the same models and with an empty MIOpen list,
  were right.
- The check took the references of Grounding DINO, MM-Grounding-DINO and LLMDet (8 files) from our copies; they are online since 2026-12-31.
- A rented PC can vanish: the first one did at model 600. The rows belong on another machine every few minutes. Measure a new one's
  downloads first: the next two had 11 and 278 MB/s.

Sources: [LLVM, AMDGPU targets](https://llvm.org/docs/AMDGPUUsage.html),
[builtins](https://raw.githubusercontent.com/llvm/llvm-project/main/clang/include/clang/Basic/BuiltinsAMDGPU.td),
[AMD on RDNA 4's matrix cores](https://gpuopen.com/learn/using_matrix_core_amd_rdna4/),
[ROCm's supported cards](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html),
[PyTorch on ROCm](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html),
[Steam survey](https://store.steampowered.com/hwsurvey/videocard/).

## Native Windows (RDNA 3 tested 2027-01-01)

Goal: RX 7000, RX 9000 and Ryzen AI graphics run `kernels` on Windows without WSL2, picked by `mode="auto"` as everywhere. RDNA 3 is tested.
RDNA 4 is on too, untested there (user, 2027-01-01): its code is right under WSL2, and what was wrong on Windows did not depend on the card. Only correctness is checked there; tuning and the website's timings stay on the RX 7900 XTX under WSL2.

**What is known**

- 112 of the 121 libraries are code objects without host code. AMD's runtime asks for the same file on both systems (`EM_AMDGPU`, OS ABI
  `AMDGPU_HSA`) and its chip table has our three builds for Windows too, the generic ones included
  ([hip_fatbin.cpp](https://github.com/ROCm/rocm-systems/blob/45dfe66ff051dd830b7dd3346e9bfc1bdf1f8a6c/projects/clr/hipamd/src/hip_fatbin.cpp#L217),
  [device.cpp](https://github.com/ROCm/rocm-systems/blob/45dfe66ff051dd830b7dd3346e9bfc1bdf1f8a6c/projects/clr/rocclr/device/device.cpp)).
  So the published files run unchanged, as NVIDIA's do.
- 9 have host code and need a DLL per build (27 files): `dpt_fused`, `ffs_cutlass`, `fvm_conv`, `fvm_extra`, `fvm_mb`, `fvm_r3`, `gru_conv`,
  `sr_conv`, `vit_gemm`. All 9 sources already build as DLLs for NVIDIA.
- AMD's wheels for Windows have all that is needed: PyTorch 2.14 and 2.15 for ROCm 10.2, and in `rocm-sdk-core` (830 MB) `amdclang++.exe`,
  the HIP headers, `amdhip64.lib` and `amdhip64_7.dll`. The C++ headers come from Visual Studio, which GitHub's Windows machines have.

**Steps**

| # | Step | Needs | Done when |
|---|---|---|---|
| 1 | done: the loader takes PyTorch's `amdhip64_7.dll` by its module handle, `manifest.hip.windows.toml` lists the DLLs of the 9 libraries | no GPU | unit tests with stand-ins; on GitHub's machine every DLL loads next to AMD's PyTorch |
| 2 | done: `build_hip_kernels.py` on Windows, workflow `hip-windows` (push to `build/hip-windows`, or by hand) | GitHub's Windows machine, free for a public repository | 27 DLLs that import only `amdhip64_7.dll` and `KERNEL32.dll` |
| 3 | passed on a Radeon PRO V710 (2027-01-01). Gate, one hour: one code object, one DLL, `reserve_scratch`, one launch in PyTorch's queue, ResNet-18 in both modes | Windows PC with RDNA 3 or 4 | the same result as under WSL2; else stop and look again |
| 4 | passed on the same PC. Check: the GPU tests, then `tools/rocm_check.py --cover`: the 58 models that load every library but SeedVR2's, smallest first ([for testers](../OTHER_GPUS.md#help-test-amd-kernels-on-windows)) | the same PC, 40 GB of downloads | no miss that WSL2 does not have |
| 5 | done but for the release: the platform rule is open for RDNA 3 and 4, and the 27 DLLs of `a1a0bd3e1` are online (2027-01-01) | step 4 | a release with `kernels` on Windows |

8 of the 9 DLLs hold the GPU code of the Linux build, function by function the same bytes. `fvm_r3` differs in 16 to 19 of 71 functions, as
two Linux builds of it in different folders do. clang's defaults for Windows had changed it:
`-fwrapv` and no strict aliasing, for the GPU's side too; the build sets both back. So what is open on Windows is AMD's runtime, not our kernels.

**What the test found** (Radeon PRO V710, half a card with 12 GB, Windows Server 2025, Microsoft's driver 32.0.31019.6049, PyTorch
2.14.0+rocm10.2.0, 2027-01-01)

- 58 of 58 models match their references with `kernels`, on five calls each. Many models record their graph on the 4th call, so the last two
  are replays. A first run with three calls had not reached those.
- `resplat-small-dl3dv` changes on exactly the 4th call, when it records its graph, and stays there: depth by up to 0.01, which is less than
  `kernels` and `portable` differ (0.033 on average), and all five calls are within its limits. Probably a capture, which cannot time
  convolutions, takes another one; not proven. `edgetam` and `rt-monster-plusplus-mix-all` move by up to 1.1e-3.
- Three DLLs (`fvm_conv`, `fvm_mb`, `fvm_r3`) lacked up to eight functions: the export list named only the functions of the `.hip.cu` itself,
  not those of a `.cu` it includes. Repaired in `a1a0bd3e1`; a test now compares every DLL with the whole API.
- **The runtime's copy engine loses data.** HIP 7.17 for Windows copies to and from the GPU on a separate engine that does not always wait for the
  kernels before the copy, nor they for it. DepthSplat gave NaN, or a depth up to 3.5 off; the ComfyUI Depth node showed parts of the last
  picture in 10 of 16 runs; both in `portable` too. The 58 models had passed by luck of timing. With `PAL_DISABLE_SDMA=1` 32 of 32 and 64 of 64
  were right. `_core/amd_runtime.py` sets it at import, the ComfyUI packs in `prestartup_script.py`. Not reported to AMD yet.
- Speed there, for orientation only: over 53 of the 58 models `kernels` is 4.5 times as fast as `portable` (median; 1.2 to 33 times), none is slower.
- The GPU tests (run before the switch; the graph test of DepthSplat, which failed, was not repeated) fail where they fail on Linux: bit equality where AMD's kernels round differently, and NVIDIA's routing. New on Windows:
  `sam3_preprocess`, `mapanything` and one `realesrgan` case, all by single values at a rounding tie.
- `gimm-vfi-r` ends in `hipErrorLaunchFailure` in `portable`, inside AMD's PyTorch, also with the switch (one of two
  runs; the other got through at least two calls); with `kernels` it is right. Such an error takes the GPU from
  every process on the PC, so run the tests one process at a time.

**Older ROCm versions** (same card, 2027-01-01). ComfyUI offers AMD users two Windows installs, and neither has ROCm 10.2:

| PyTorch | Who has it | 58 models with `kernels` | ComfyUI, 10 nodes |
|---|---|---|---|
| 2.14.0, ROCm 10.2 (HIP 7.17) | ours | 58 right | right |
| 2.13.0, ROCm 10.0 (HIP 7.15) | ComfyUI's manual install | 56 right; `gimm-vfi-r` and `aliked-flexglue` end in `miopenStatusUnknownError`, in `portable` too | right |
| 2.9.1, ROCm 7.2.1 (HIP 7.2) | ComfyUI's portable package, v0.50.0 | 5 of 39 wrong, the other 19 not tried | right in `portable`, which `auto` takes; before the attention rule below at least 5 failed |

- So the kernels need HIP 7.15 (`_OLDEST_HIP` in `_core/kernels.py`); below it `auto` is `portable`.
- Wrong on 7.2.1: `loma-b64`, `aliked-lightglue`, `rf-detr-seg-n-coco`, `dlnr-middlebury`, `resplat-small-dl3dv`. A repeat gave the
  same numbers, and so did four of the five without `PAL_DISABLE_SDMA`, so it is not the copy engine. With `HIP_LAUNCH_BLOCKING=1` `loma-b64`
  is wrong in the same way and the others crash. No library is common to the five. Cause not searched further.
- `portable` on 7.2.1 is not solid either: 9 of 13 models ran; `gmflow-scale1-mixdata` and `edgetam` crashed the process, `lineart-coarse`
  and `loma-b64` ran out of memory (GMFlow passed in two later runs). After a few crashes PyTorch sees no GPU and Windows disables the card: a
  restart is not enough, `pnputil /enable-device` and `/restart-device` bring it back.
- ComfyUI sets `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` for gfx1101. On 7.2.1 flash and memory-efficient attention then fail with "HIP
  error: invalid argument", often only in a later operation. `shared/sdpa.py` takes math attention there. On 10.0 and 10.2 all are right.

**Where it ran.** Azure rents Windows with a Radeon PRO V710 (`gfx1101`, our `gfx11-generic` build): `NV12ads_V710_v5`, $1.55 per hour, $0.29 as
spot, a quota request away (approved in 90 s). Microsoft's driver extension works with AMD's PyTorch. A fresh server lacks the root certificates
of download.pytorch.org: `pip install certifi` and `SSL_CERT_FILE`. The V620 (RDNA 2) was refused in all seven regions that list it.

**Risks**

- Two copies of the runtime: AMD's driver may put an `amdhip64_7.dll` into System32 besides PyTorch's. A DLL of ours has to bind to
  PyTorch's, or its streams are unknown there. Windows takes a loaded module of that name first; the gate checks the path.
- Windows resets a card whose launch takes more than about 2 seconds. Our launches are far shorter; a large `portable` model may not be.
- The runtime is another one below HIP (PAL instead of ROCr): private memory, launch costs and errors can differ. The hang check of
  "Hangs under WSL2" belongs to WSL2's part and should not exist here.
- uv cannot install AMD's PyTorch for Windows: `rocm-sdk-core` has a program named `amdclang++`, which uv refuses. pip takes it.
- A parameter over 4 KB (`mvsanywhere`) needed a Windows build of its own on NVIDIA.

**Where to test**

| Machine | Card | Price | Catch |
|---|---|---|---|
| Somebody's own Windows PC | RX 7000 or 9000 | free | one evening of their time: a script that runs steps 3 and 4 and writes a report |
| A card for our Windows PC (RTX 5060 Ti) | RX 7600 or 9060 | the card | the only one that stays for later releases; two GPU drivers side by side, a free slot and enough power |
| [Azure NV28adms V710 v5](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/nvadsv710-v5-series) | Radeon PRO V710 (`gfx1101`, 24 GB) | $3.69 an hour, spot $0.68 (US East, [price list](https://prices.azure.com/api/retail/prices), 2026-12-31) | new accounts often have to apply for GPUs; only Microsoft's drivers; AMD lists the V710 for Linux only, so the gate can fail for reasons of its own |
| [Maximum Settings](https://maximumsettings.com/), Bare Metal | RX 7900 XTX or RX 9070 XT | 29.95 CAD a month, 8 hours a day | sold out, waiting list; Linux Mint on the machine itself (that would also be the missing test on native Linux), Windows only in a virtual machine with an own licence |

Salad runs containers under WSL2 only.

## Misses against the reference outputs (2026-12-28)

`rf-detr-seg-l/s-coco`, `moge-2-vits-normal`, `rtmpose-x-halpe26-384`, `nafnet-gopro` and `mobile-sam` pass in portable and miss
narrowly with kernels on the RX 7900 XTX. Both modes against portable float32 on the same card, 8 inputs with noise of
up to 2 grey levels, mean error of the output that misses (range over the inputs):

| Model | Output | portable | kernels |
|---|---|---|---|
| rf-detr-seg-l-coco | boxes, px | 0.29-0.57 | 0.13-0.64 |
| rf-detr-seg-s-coco | boxes, px | 0.10-0.55 | 0.13-0.56 |
| moge-2-vits-normal | depth, relative | 0.010-0.012 | 0.0016-0.0032 |
| rtmpose-x-halpe26-384 | keypoints, px | 0.06-0.10 | 0.04-0.14, one input 0.50 |
| mobile-sam | IoU scores, relative | 0.0002-0.0021 | 0.0010-0.0036 |
| nafnet-gopro | image, p99 | 0.20-0.79 | 0.20-0.92 |

`rf-detr-seg-m-coco` and `-xl-coco` miss since 2026-12-30 for the same reason: on eight noisy inputs both modes are as far from
float32. Largest score error, xl: 0.02 to 0.54 in `portable`, 0.02 to 0.57 with kernels; m: 0.01 to 0.15 and 0.01 to 0.24. On the
reference input of xl the third detection scores 0.579 in float32, 0.405 in `portable`, 0.569 with kernels.

Float16 rounding, not a faulty AMD kernel. MobileSAM's kernels are two to three times as far off as portable, and miss the same
limit on NVIDIA's L4, L40S and A10. RTMPose-x (L40S, Jetson), `nafnet-gopro` (A10, Jetson) and `marigold-v2-depth` (L4
portable, L40S both modes: 0.035 and 0.044; RX 7900 XTX 0.014 and 0.031) also miss there.

### Misses of `portable` (2026-12-30)

- MIOpen's Winograd: `raft-small`, `tapir`, `bootstapir`, `hitnet-middlebury-d400` pass with `MIOPEN_DEBUG_CONV_WINOGRAD=0` (raft-small
  94 -> 115 ms, the others 1 %).
- PyTorch's fused attention in fp16: `clip-h14-378-dfn5b` passes with `FASTFORKS_SDPA=math` (8.3 -> 13.8 ms).
- A tie: two neighbouring boxes of `yolox-m` score 0.8985 and 0.8988, fp16 rounding decides which one the suppression keeps, and it
  changes with MIOpen's choice of kernels (5 of 13 starts miss). MIOpen times its kernels at the first call of a shape and keeps the
  fastest in `~/.config/miopen`, so two starts with an empty list differ. That search also takes memory for all of them: the first
  Real-ESRGAN x4 model on a new machine peaks at 1268 instead of 404 MB, whichever of the two comes first.
- PyTorch's float32 SVD of a large matrix on the card (rocSOLVER, every driver): 1024 x 4096 is off by 3e-4, the CPU by 2e-6; 128 x 128 by
  2e-5. Up to 12 x 12, and in float64, SVD, `eigh` and `solve` are as exact as on the CPU. Only `insid3-vitl16` has one that large and missed in both
  modes (similarity off by 0.018, limit 0.002). Since 2026-12-31 it takes `eigh` in float64 on every device: 0.0003.
- No longer: `rtmpose-m-hand5` and `alltracker` pass in every one of 8 starts, `mm-grounding-dino-tiny` was compared with the reference of the
  former network.
- fp16 on NVIDIA cards too: `geocalib-pinhole` (L4, L40S), `rtmo-m` (A10, L4, L40S, Jetson), `rtmo-t`, `efficientvit-sam-l0` and `-l1`,
  `depthsplat-small-re10k` (its kernels; the same miss without Winograd).

### Hangs under WSL2 (2026-12-31)

**At least some are false alarms of ROCm 10.2.** Its library for WSL2 (`librocdxg`, in `rocm-sdk-core`) looks every 100 ms whether the queue
moved. If it did not for 30 s and a launch waits, the library ends the queue with `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`, in HIP
`hipErrorIllegalAddress`. Its clock runs on while the queue is empty
([source](https://github.com/ROCm/rocm-systems/blob/therock-10.2/projects/rocr-runtime/libhsakmt/src/dxg/wddm/queue.cpp), `FaultMonitorThread`).
So the first launch after a pause of 30 s counts as hung if it still runs when the library looks. A pause is a download, a long
compilation in MIOpen, or a user who thinks. PyTorch alone shows it on the RX 9070 XT: a product of 1.1 s runs after a pause of 5 s;
after 33 s it fails within 0.1 s, and Python then does not exit but keeps a core busy. Short launches (0.09 s) got through after 33 s.
With `ROCR_DISABLE_WAIT_TIMEOUT=1` it runs at its normal speed after 33 s, 3 of 3.

`import fastforks` sets that variable under WSL2 (`_core/amd_runtime.py`) and warns if AMD's runtime is already running, which reads it once;
`torch.cuda.is_available()` is enough to start it. The price: a kernel that really hangs is never reported. AMD waits 5 minutes since
[#15432](https://github.com/ROCm/rocm-systems/pull/15432) (2026-11-16, not in 10.2); ROCm 10.1 and 7.14 do not have this thread.

The sign of a false alarm is an error at once after a pause, with few launches waiting (`rptr=763 wptr=764` in the message). The four
hangs on the RX 9070 XT had one waiting: `nafnet-gopro`, `rf-detr-s-coco`, and `codeformer` in both modes, probably each after a
download or a first compilation. AMD's tracker has two real causes:

- [#15306](https://github.com/ROCm/rocm-systems/issues/15306), open: the queue stops in a long run of launches without a wait (72 convs
  on an RX 7800 XT). A wait after every 1 to 16 or 36 launches never hung, after every 24 or 48 it did. This fits FoundationStereo (16101
  launches in a call).
- [#15398](https://github.com/ROCm/rocm-systems/issues/15398), RX 7900 XTX: the scratch memory is freed while earlier kernels use it as
  soon as one needs more. Fixed there on 2026-12-18, after ROCm 10.2.0. `_SCRATCH` and `idle_for_scratch` in `_core/kernels.py` avoid it
  since 2026-12-29; they can go once the oldest supported ROCm has the fix. Not the cause of BiRefNet's hang, whose kernels use none,
  nor of FoundationStereo's, which grow it once, from nothing.

`ROC_AQL_QUEUE_SIZE=64` (the smallest) limits the launches that wait to 62 and costs FoundationStereo nothing. BiRefNet's hang, SeedVR2-7B's
and OMNI-DC's single one on a PC whose card was in use elsewhere were not tried again without the check.

**BiRefNet's hang is gone; most likely MIOpen caused it while the model loaded.** Fresh starts on one PC (Core i9-14900KF), three at once, half of
them beside 32 busy processes; 40 of the 220 one at a time:

| Version | Starts | Hangs |
|---|---|---|
| e4ae51fa7 (2026-12-30, 02:12) | 51 | 5, and in the next round the card was dead |
| 0d604cf7d (2026-12-30, 13:56) | 220 | 0 |

In 4 of the 5 the queue stood at packet 498 to 502 of 547 to 549, in the fifth at 2664, at a graph capture. In a trace of the old
version (`AMD_LOG_LEVEL=5` logs the kernel, the queue's indices and the scratch memory of every launch) the packets from 502 on
are fp32 convs of MIOpen, `naive_conv_ab_nonpacked_fwd_nchw` and `miopenSp3AsmConv_v30_3_1_gfx11_fp32_f2x3`: the check of the
merged BatchNorms at load. 6c9a13b86 lets PyTorch's own convs do that check, for its speed and accuracy. Not tested: that commit
alone, and today's version with only the old check put back, since every hang leaves someone's card dead. MIOpen's convs still run
in `portable` (`foundationstereo-vit-l` hung there once), and with kernels where ours do not apply and in Real-ESRGAN's large
images. Waits after every 16 functions in the first calls (0.06 to 0.2 s) are not needed and not in the package.

## The originals on AMD (2026-12-28, from reading the code; a test of 12 is below)

Of 663 models: 579 without a blocker in the code, 69 need a package or extension built for AMD (mmcv: 54), 11 are not
PyTorch (PP-OCR, PP-LCNet, HitNet, MediaPipe, CREStereo), 4 have CUDA-only code (GIMM-VFI: CuPy kernels, SeedVR2:
`flash_attn`). PyTorch's ROCm build translates a `CUDAExtension` by itself: RAFT-Stereo, FlowFormer and ReSplat build
unchanged; NMRF and UniDepth V2 after removing `CUDA_HOME is not None` from `setup.py`; OMNI-DC fails on a PyTorch call
that 2.14 no longer accepts. RAFT-Stereo's sampler and NMRF's deformable attention match plain PyTorch (1e-5, 4e-7).

## How steady the timings are

Rented RX 7900 XTX under WSL2 (Ryzen 9 9950X), 2026-12-28. Above 100 ms the three rounds of a model agree within about
1 %. Below 100 ms they typically differ by 5 %, and single calls by 20 % and more (`rtdetrv2-ms-coco` portable:
5th percentile 9 ms, median 11 ms, 95th percentile 22 ms). On the NVIDIA reference card it is below 1 %.

- Portable mode of a small model is bound by the processor: the call returns after 10.8 of 10.9 ms, so the jitter is the
  host's. With kernels the processor needs 1.5 of 4.2 ms and the rounds lie closer together.
- No effect on the spread: `HSA_ENABLE_INTERRUPT=0`, four fixed cores, paused downloads. A negative niceness is not
  permitted in the container.
- `speed_check.py` therefore times 25 instead of 5 calls a round below 100 ms on AMD GPUs. The medians came out about 7 %
  lower than those of 5 calls taken during downloads; the spread between the rounds stayed at 5 %.
- Another RX 7900 XTX of the same provider is up to 15 % faster or slower in both modes (Real-ESRGAN x4plus portable 287 and 329 ms):
  a model's two modes are timed on one card, one after the other.
- The PC around the card matters as much for some models (2026-12-29, Ryzen 5 3600 against the Ryzen 9 9950X above). Plain
  PyTorch needs about 60 us of processor time per matrix product there: MegaLoc portable 4.6 -> 9.1 ms (5.9 of them on the GPU),
  ClipSeg 3.8 -> 9.1, SegFormer-B5 face parsing 18 -> 44; with kernels MegaLoc stays at 3.8. `torch_import_s` of a row tells
  the machines apart (0.74 to 0.92 s, there 1.34); rows from 2026-12-29 on have `cpu`. Marigold V2 uploads its blocks from
  main memory for every call, 59 x 149 MB: 3473, 5709 and 2408 ms with the same kernels on three PCs (portable 4012 on
  the third).
- A model's two modes belong on one processor. Portable rows of small models are 10 to 25 % slower on a Core i9-14900KF than on a
  Ryzen 7 9800X3D (2026-12-30: DEIM-n 6.0 to 6.3 ms in three starts against 5.0, LW-DETR-small 4.8 to 4.9 against 4.0), also with an empty list of
  MIOpen's choices. SEA-RAFT-M (Spring) is MIOpen's choice: 34.6 to 34.9 ms in five of six starts, 30.3 in one.
- **MIOpen draws a random number for every convolution** (`std::random_device`, in the descriptor PyTorch creates per call). libstdc++ takes it
  from the processor's `rdseed`: 31 us on a Ryzen 7 9800X3D under WSL2 (2026-12-30; `rdrand` 0.014). Models whose eager calls the processor
  limits are twice as slow in `portable`: YOLOX-m 10.1 -> 4.5 ms with a `random_device` that asks the kernel, RTMDet-s 9.4 -> 4.7.
  Eight others do not change (their time is the GPU's, or a graph replays), and kernels do not in any of the ten. An earlier PC with the same
  processor gave YOLOX-m 6.1, so rows of `portable` from before 2026-12-30 can be too slow and their speedups too high. Since then both
  modes are timed with such a `random_device` (`LD_PRELOAD`), and models with convs below 80 ms are timed again.
- HRNet launches 387 kernels in 11 of its 12 ms, so the processor and the GPU finish together, and its eager calls took 12 to
  58 ms depending on the process. Its graph always takes 12, but saved between 4 and 9 % of the timed eager call, and below 5
  % the cache dropped it. On AMD GPUs a shape bound by its launches now keeps every graph that is not slower.
- Differences below about 10 % between two such rows say nothing. For a decision on a kernel, alternate both versions in
  one session.

## The authors' code on AMD (test of 12, 2026-12-29)

RX 7900 XTX, WSL2, torch 2.14.0+rocm10.2.0, Python 3.12, the pinned commits of `tools/golden/*.py`, random weights. 11 of
12 run. The times (ms, fp32 / fp16) are rough, downloads ran beside them: they are no rows for the website.

| Original | Input | fp32 | fp16 |
|---|---|---|---|
| ConvNeXt-L (timm) | 224x224 | 16.5 | 9.8 |
| Depth Anything V2 S | 518x770 | 38.8 | 11.5 |
| RAFT-Stereo, 32 iterations | 480x640 | 220 | 219 |
| SAM 2.1 tiny | 1024x1024 | crash | 28.4 |
| VGGT | 4 x 392x518 | 1882 | 369 |
| ALIKED + LightGlue | 768x1024 | 40.9 | 39.1 |
| RT-DETRv2 R50 | 640x640 | 18.4 | 13.9 |
| Restormer | 512x512 | 390 | 289 |
| MVSplat (encoder) | 2 x 256x256 | 81 | - |
| NMRF | 480x640 | 83 | - |
| RTMPose-l (network) | 256x192 | 7.2 | 10.8 |
| GIMM-VFI-R | 480x640 | needs CuPy | needs CuPy |

- SAM 2 in fp32 ended the queue in 3 of 3 runs: the scratch memory of PyTorch's attention, see above. Our models wait.
- `mmcv` 2.1.0 (54 models need it) compiles for AMD once `setup.py` asks for C++20 instead of 14 / 17: 161 s. NMS, RoIAlign,
  both deformable convs and the deformable attention agree with the CPU to 5e-5.
- GIMM-VFI: a dataclass that Python 3.11 refuses, then CuPy for its splatting. Whether a CuPy for ROCm 10 exists is open.
