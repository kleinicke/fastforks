# halo_conv beyond HRNet: scan of the fx-optimized families (LOG 202, rejected)

Commit e35794949, RTX 5060 Ti, torch 2.14.1+cu130, 2026-12-07. `q202.sh` -> `scan.log` (rows also in `scan.jsonl`).

- Method: `scan.py` appends `cnn.to_halo3(gm)` to `_optimize._fuse_cnn` (HALO=1) in kernels mode.
  - A count pass runs first. Refs with rewritten nodes get before / after: first call, 3 warm-ups, peak reset, median
    of 3 x median of 5.
  - All outputs are compared with torch.equal.
- Refs: yolox, rtmdet, yunet, rtmpose / dwpose / rtmw, face6, retinaface, edgetam, efficientvit-sam-l0, mobile-sam,
  starnet. nlf-l was skipped: its weights are not local and are non-commercial.

| ref | nodes | before ms | after ms | change |
|---|---|---|---|---|
| yolox-tiny 800x1344 | 4 | 1.495 | 1.502 | +0.5 % |
| yolox-s | 1 | 1.974 | 1.978 | +0.2 % |
| yolox-m | 2 | 2.990 | 2.989 | 0 |
| rtmdet-tiny-coco | 2 | 2.151 | 2.121 | -1.4 % |
| rtmdet-s-coco | 1 | 2.245 | 2.248 | +0.1 % |
| rtmdet-m-coco | 2 | 3.755 | 3.749 | -0.2 % |
| rtmpose-t 1080x1920 | 1 | 1.736 | 1.750 | +0.8 % |
| rtmpose-s | 1 | 1.846 | 1.845 | 0 |
| rtmpose-m | 2 | 3.002 | 2.981 | -0.7 % |
| dwpose-t | 1 | 1.954 | 1.954 | 0 |
| rtmw-m | 2 | 5.519 | 5.613 | +1.7 % |
| rtmpose-t-face6 | 1 | 2.207 | 2.214 | +0.3 % |
| efficientvit-sam-l0 1024 | 2 | 4.505 | 4.442 | -1.4 % |

- Zero rewritten nodes: yolox-x, rtmdet-nano-person, yunet-n/s, rtmw-x-384, retinaface x2, edgetam, mobile-sam and
  starnet.
- All outputs are bit-equal, and peaks and first calls are unchanged.

Verdict: no gate outside HRNet.

- These CSP / RTMDet nets have 1-4 small 3x3 convs at 32 / 48 channels.
- The gains are at most 1.4 % and mixed (rtmw-m +1.7 %), which is not worth a per-family gate.
- HRNet's 64 nodes per call (LOG 201) remain the only user.
