# M-LSD kernels: compile / TRT gap (2026-12-05) - rejected, owner decision

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, Linux; capped `gpulock-low` units. Median of 3 rounds x median of 5 after
first call + 3 warm-ups, peak reset before the rounds. Command: `D=results/kgap_trt/mlsd PY=results/kgap_trt/waft/ab.py
TAG=2026-12-05m1 bash results/kgap_trt/lineart/ab.sh mlsd 1080 1920 mlsd 1024 1024` (before = HEAD 22d1483cb, after =
the uncommitted working-tree change below, reverted). Table reference: kernels 6.76 / compile 5.19 / TensorRT 3.09 ms.

Diagnosis: at these sizes the kernels path runs eager (the only Linux `APPROVED` mlsd graph is 384x576), 438 launches,
GPU kernel sum 4.62 ms vs wall 6.6 ms: host-bound. The network itself is small; the gap to compile / TRT is launch
overhead, not kernel time.

| change | input | ms | peak over resident MiB | exact | file |
|---|---|---|---|---|---|
| `to_detect` resample through the `cv_resample` CUDA kernel (rejected) | 1080x1920 | 6.686 -> 6.640 | 113.6 -> 113.5 | bit-exact | ab_2026-12-05m1.jsonl |
| same | 1024x1024 | 6.705 -> 6.606 | 65.3 -> 64.3 | bit-exact | ab_2026-12-05m1.jsonl |

Rejected: -0.7 / -1.5 % only, and it adds `cv_resample` to the model's kernel set, which is part of the Linux graph
admission key (`linux_graph_defaults.allows`), so it would invalidate the measured 384x576 `APPROVED` entry.

Owner decision: measured `APPROVED` graph entries for mlsd at 1080x1920 / 1024x1024 (the host-bound eager path is
the whole gap; a CUDA graph of `_detect_lines` should land near the 4.6 ms kernel sum).
