# Windows

The same wheels and backends run on Windows (tested: RTX 5060 Ti, Windows 11). What differs:

- Each kernel launch costs more under the Windows display driver (WDDM), and every host synchronisation empties the
  launch queue, so the CPU's launches stop overlapping the GPU's work. Models that launch many small kernels run
  slower than on Linux; large ones run at the same speed. fastforks avoids host syncs inside a call (constants are
  uploaded through pinned memory, and the value-range check of float images on the GPU is read only when the call
  ends, so a float image out of `[0, 1]` raises after the call's work was queued), and `mode="auto"` picks the backend
  from measurements made on Windows where they exist.
- The host time per operation sets the floor for small inputs. On an RTX 5060 Ti under Windows 11 (torch 2.14), one
  call costs about 12 µs for an elementwise kernel, 26 µs for a half-precision matrix product and 58 µs for a cuDNN
  convolution, whatever its size. A DETR-style detector at 640x640 needs about 500 of them: 14 ms on the host
  against 3-4 ms on the GPU. Kernels mode replays a CUDA graph for small repeated input shapes in the families whose
  card lists the `cuda_graphs` option, which removes that cost. The graph's memory pool stays reserved until
  `model.release_graphs()`, and `cuda_graphs=False` turns graphs off. Portable mode runs eagerly, so on Windows it
  trails Linux by 20-30 % on such models.
- Uneven call times: while Windows runs the calling thread on the first CPU core, launches can take longer.
  `fast-foundationstereo` (375 x 1242, RTX 5060 Ti, Ryzen 7 5800X) then needs 65 instead of 45 ms for many calls in a row;
  without that core it stays at 44 to 49 ms. For video or benchmarks, start the program without the first core's two
  threads: `cmd /c start /b /wait /affinity FFFC python your_script.py` (`FFFC` is for 16 threads). fastforks does not
  change this setting of your process.
- PyTorch's Windows wheels have no flash attention; `FASTFORKS_SDPA` ([variables](usage.md#install)) sets the order of the other backends.
- `model.compile()` on CUDA needs Triton, which PyTorch does not install on Windows. Without it the first call raises
  `TritonMissing` (torch.compile's error), with a note that the model runs eager again; the next calls run eager.
  The kernels backend needs no compiler.
- PyTorch's default CUDA allocator keeps freed blocks cached in fixed segments, which the next, differently sized
  tensors often cannot reuse: many models reserve 1.5-2x their peak allocation. Setting
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before PyTorch initialises CUDA (it applies to the whole process,
  so fastforks does not set it) lowered the memory reserved by 70 kernels models by 19 % in total on Windows (torch
  2.14), up to 2.2 GiB for one model (gimm-vfi-r at 1080 x 1920: 7110 -> 5222 MiB, dat-x4: 3072 -> 1686 MiB), with
  the same outputs and speed (median +0.2 %). ComfyUI uses the `cudaMallocAsync` allocator instead (see
  [ComfyUI](comfyui.md#memory)).
- Models that stream their transformer blocks from the host (for example SeedVR2, Marigold v2, SAM 3, VGGT and
  MapAnything, when streaming) page-lock that memory.
  Windows page-locks at most about half of the RAM (15.1 GiB of 32 GB); the blocks past that upload from pageable
  memory without overlapping the computation, which is slower, and the load logs a warning saying how much was
  page-locked.
- Out of memory can turn into slow instead of an error: since driver 536.40 the NVIDIA setting "CUDA - Sysmem
  Fallback Policy" (NVIDIA Control Panel, Manage 3D settings) lets the driver move GPU memory to system RAM when the
  card is full. A model that just fits then runs several times slower. Set it to "Prefer No Sysmem Fallback" to get
  the out-of-memory error (and its advice: a smaller tile, input or batch) instead.
- On the GPU that drives the display, Windows resets the driver when one kernel runs longer than about 2 s (TDR; the
  `TdrDelay` registry value). A very large input on a slow GPU can reach that; the call then fails with a CUDA error
  and the screen goes black for a moment. Smaller inputs or tiles avoid it.
