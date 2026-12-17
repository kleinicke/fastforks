# sam-3d-body-dinov3-h: like-for-like TRT row, stage split, float16 image key / values (2026-12-04, opus-a3abd159)

RTX 5060 Ti (sm_120), torch 2.14.1+cu130, kernels mode, 1 person: camera.png 512x512 grey as RGB, box
(0, 62, 335, 510). Capped units under gpulock-low. Base commit: see `commit.txt`; the change is `change.diff`.

## Like-for-like: the TRT row is the backbone on one crop

The TRT row (29.63 ms) is `module()`: the DINOv3-H+ backbone plus the "no mask" embedding on one 512x512 crop.
On the same workload, kernels' `est.embed` takes **29.4 ms**, so it is at parity (`stages.py`, `stages.log`).

A full call runs this three times (body crop and two hand crops), then four decoder passes and MHR.

## Stage split of a full call

`stages.log` measures the graphs route with a sync around each stage, so the stage times add host time.

| stage | ms per call | calls |
|---|---|---|
| backbone (`features`) | 87.6 | 3 |
| decoder passes (`decode`, CUDA graphs) | 44.7 | 4 |
| final MHR mesh | 4.7 | 2 |
| **whole call, graphs** | **136.3** | |
| whole call, eager (uint8 NumPy input, not admitted) | 161.5 | |

The decoder graphs replay only on the measured workload: an f32 CHW contiguous image, f32 CUDA boxes, and the
measured runtime `OMP_NUM_THREADS=4` with 1 torch thread (`_measured_graphs.py`). The capped unit runs with 8
threads, so `stages.py` and `ab_proc.py` force admission. Anyone outside that runtime gets the eager 161 ms.

`prof.log` is the eager kernel profile. The decoder passes total 41.9 ms of device time. About 23 ms of that is
float32 SIMT / largek GEMMs, and the largest of them are the cross-attention key / value projections of the 1024 image
tokens (24 per pass).

## Change: float16 key / value projections of the image tokens (kernels only)

`net.Attention.half_context_()` casts `k_proj` / `v_proj` to float16. The projections then run in fp16 with fp32
accumulate and are cast back to float32. The attention itself and every other decoder op stay float32. The kernels
runner applies this to the 12 cross-attentions (body and hand decoders, 6 layers each). Portable is unchanged.

`ab_proc.py` / `ab_proc.log`: one process, A B A B, both routes forced to the graphs.

| | base | new |
|---|---|---|
| call ms | 136.03 / 136.54 | 129.50 / 129.66 |
| resident MB | 2751 | 2730 |
| call peak over resident MB | 121 / 37 | 57 / 37 |

Output diffs, new vs base:

| output | mean | p99 | max |
|---|---|---|---|
| keypoints, px | 0.0095 | 0.070 | 0.10 |
| keypoints_3d, m | 2.3e-5 | 1.7e-4 | 4.1e-4 |
| vertices, m | 1.3e-5 | 1.2e-4 | 4.6e-4 |

The golden tolerance is mean 0.15 px and p99 0.6 px. The fp16 backbone alone measured mean 0.064 px and p99 0.26 px
against Meta's code. The local golden npz is missing, so the GPU golden was not run here.

Rejected: every decoder Linear in float16 (`ab_dec.py`, `ab_dec.log`). It reaches 122.3 ms, but the keypoints move
0.168 px on average, which alone is over the 0.15 px mean tolerance.

## Tests

`tests_cpu.log`: the new `tests/test_sam3dbody_net.py::test_half_context_attention_matches_float32[1|64]` passes, as
do the existing `tests/test_sam3dbody_boxes.py` tests.
