# TEED and UVDoc kernels vs torch.compile (2026-12-02)

RTX 5060 Ti, torch 2.14.1+cu130, branch `attempt/teed-uvdoc-kernels-fuse` (worktree `wt-teed-uvdoc-fuse`). The before rows are from ec8ee0a2e; the after rows are from 26b4a73ca plus the working tree that this commit holds. All runs used gpulock-low and a capped unit.
Protocol (`tools/speed_check.py`): first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5. Memory is peak allocated / reserved MiB.

| model, input (fp16) | portable ms | kernels before ms (MiB) | kernels after ms (MiB) | compile ms (MiB) |
|---|---|---|---|---|
| teed 1080x1920 | 3.943 | 3.748 (122 / 146) | **1.423** (59 / 84) | 1.666 (104 / 146) |
| teed 1024x1024 | 2.485 | 2.383 (68 / 88) | **1.319** (32 / 46) | - |
| uvdoc 512x512, graph admitted | 5.01 | 4.779 (33 / 42) | **1.913** (33 / 66) | 1.978 (61 / 80) |
| uvdoc 512x512, speed_check default env | 5.01 | 4.779 (33 / 42) | 3.518 (33 / 40) | 1.978 (61 / 80) |

Rows:
- `teed_uvdoc_before.jsonl`: before.
- `speed_after_graphs.jsonl`: after, and the compile rows taken today.
- `graph_admit.jsonl`: eager vs graph pairs.

Commands:
- Speed: `tools/speed_check.py run --only teed uvdoc --modes kernels|compile --sides lib --force --prefix "gpulock-low timeout 170"`.
- uvdoc graph row: run with `PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4` and a sitecustomize that sets `torch.set_num_threads(1)`. This is the same host runtime the shipped `_measured_graphs` entries carry, and the same setup as `2026-12-01_graph_800x1344_detectors.md`.

## TEED (`kernels/smish`, lib hash 255046f9f723)
- The NCHW body was replaced by:
  - channels-last bias-free cuDNN convs;
  - the bias adds fused into `bias_act`, `pool_add_smish` and the sums;
  - one `teed_head` kernel for DoubleFusion, the edge map and `safe_step` (smem Smish table, 8 output channels per item, 48 regs);
  - a fused bilinear resize;
  - the CUDA detector input (`cv_resample`, now declared in the card).
- Kernel count: 42 kernels, CUDA 1.146 ms of 1.43 ms wall.
- The largest kernels:

  | kernel | ms |
  |---|---|
  | head | 0.219 |
  | 6 xmma fprop convs | 0.196 |
  | 11 bias_act | 0.184 |
  | u8_levels | 0.125 |
  | cv_area | 0.084 |

- cv_resample was left as is, because a rebuild changes other families' validated hashes.
- Parity of the soft map vs portable:
  - mean 1.4e-5 to 2.3e-5, max <= 0.0024;
  - Smish table bit-exact over all fp16 values;
  - golden mean 0.00023 / p99 0.00137, unchanged.
- No graph admission for TEED: graph 1.312 ms vs eager 1.383 ms (-0.07 ms) costs +62 MiB reserved (`graph_admit.jsonl`), so TEED stays eager.

## UVDoc
- Residual blocks:
  - BN, the residual add and ReLU now run in the conv epilogues (`conv_ep`, `bn_affine`), which cuts 189 launches to 111;
  - the unused 3-D head is skipped.
- The network runs under `SmallShapeGraphs` (new option `cuda_graphs`, default true).
- CUDA time is 1.63 ms vs compile's 1.55 ms. Eager wall is 3.5 ms (launch-bound).
- Graph replay needs an admitted workload. This commit adds the `APPROVED` entry `uvdoc@1` f32-bchw 512x512 on the native torch 2.14.1 runtime:

  | | ms | reserved MiB |
  |---|---|---|
  | eager | 3.418 | 42 |
  | graph | 1.907 | 66 |

  The outputs are identical (max diff 0.0).
- Under the default speed_check env (`expandable_segments`), the runtime tuple does not match, so the call stays eager at 3.518 ms. This applies to every graph-admitted model.
- Parity vs portable, unwarped image:

  | input | mean | max |
  |---|---|---|
  | 1x512x512 | 0.0010 | 0.0105 |
  | 2x712x488 | 0.0011 | 0.0125 |

  The new golden record has mean 0.00178 / p99 0.01307 (was 0.00176 / 0.01257).
- The remaining gap to compile in GPU time (~0.08 ms) is in the bridge convs and the 2-D head's reflect-padded convs. The graph route already beats compile on wall time.

## Tests
- GPU, `test_golden -k "test_gpu and (teed or uvdoc)" --record`: 4 passed. This updated `[validated]` for teed (smish@255046f9f723 + cv_resample) and for uvdoc.
- GPU, `test_edges_teed` with `--slow`: passed. `test_kernels -k smish`: passed.
- CPU, light slot: test_golden / kernels / kernel_declarations / kernels_structure / linux_graph_defaults / edges_teed / policy / contract with `-k "teed or uvdoc or smish or graph or uses or kernel"`: 1514 passed, 914 skipped.
- The `[validated."teed@1".windows]` record is stale (old smish build) and needs a Windows run.
