# AMD kernels

Goal (2026-12-27): custom kernels on AMD GPUs and very fast runtimes there, as on NVIDIA and Apple. Until now an AMD GPU
ran `portable` only (`device_target` in `_core/kernels.py` refuses ROCm).

## What was found (RX 7900 XTX, gfx1100, ROCm 10.2, Salad under WSL2)

- `portable` runs. The first full survey (`tools/rocm_survey.py`) is the baseline to beat.
- **84 of 121 kernel libraries compile for gfx1100 with unchanged sources**, given stand-ins of about 40 lines for
  `cuda_runtime.h`, `cuda_fp16.h`, `cuda_bf16.h` and `math_constants.h`: HIP has the same C++ dialect. The gaps were the
  32-bit lane mask of `__shfl_*_sync` / `__ballot_sync` (HIP wants 64 bits), `__nv_bfloat16`, `__hmax2`, `CUDART_INF_F`.
  Compiled only: neither correctness nor speed is checked yet.
- The other 37: 34 stop at NVIDIA assembly (`tensor_core.h`: `mma.sync`, `ldmatrix`, `cp.async`; `act.h`: `ex2.approx`,
  `rcp.approx`, `min.NaN`; `tanh.approx` in locotrack_sample), 3 at `mma.h`. The `act.h` part has plain C++ equivalents.
- 112 of 121 libraries are GPU binaries launched from Python (`CubinModule`). HIP has the same calls
  (`hipModuleLoadData`, `hipModuleGetFunction`, `hipModuleLaunchKernel` with one packed buffer, whose end marker is 3
  instead of 0), and torch's raw stream accessor exists on ROCm.
- cuDNN is not there: `cudnn_hacc` and the fused conv + ReLU need another way (MIOpen through torch, or own kernels).

## Order

1. **Loader:** `CubinModule` on HIP, a `manifest.hip.toml` per library with one binary per `gfx` target, and the stand-in
   headers next to the sources. One library end to end first (`dpt_resize`), compared with its PyTorch reference.
2. **The 84 plain libraries:** run their existing tests on the AMD GPU and fix what differs. RDNA runs 32 lanes per
   wave, CDNA (MI300X) 64, so the latter needs its own check of every shuffle.
3. **`act.h` and small assembly:** an AMD branch, then the libraries that need nothing else.
4. **Tensor cores:** an AMD version of `tensor_core.h`. Compare AMD's matrix instructions with plain fp16 kernels and
   with MIOpen / hipBLASLt on one convolution and one attention kernel before porting the rest.
5. **Speed per model:** `portable` against `kernels`, worst models first. Block sizes, cache use and memory layout were
   tuned for NVIDIA; expect to retune them.

Speeds that get published need native Linux: under WSL2 the Windows driver runs the GPU. Correctness and relative gains
can be worked on under WSL2.
