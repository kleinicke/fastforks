# OneFormer card-path mask post-processing variants (LOG 230, rejected, 2026-12-07)

Plain-PyTorch variants of `Portable._rows` + argmax (labels) without the gated `mask_up` lib, microbench `mb0.py`
(oneformer-swinl-ade20k shapes: masks [1, 250, 160, 288] -> 640x1152 -> crop 640x1138 -> image size), rows `mb0.log`.
All variants bit-equal (strips and labels).

| variant | 1080x1920 ms | 480x640 ms |
|---|---|---|
| A current, 16-query chunks | 21.33 | 4.56 |
| A 8-query chunks | 20.73 | 4.84 |
| A 32-query chunks | 21.30 | 5.55 |
| B channels-last resizes, 16 / 32 / 64 | 37.8 / 38.5 / 61.6 | 10.9 / 11.8 / 15.4 |
| C channels-last strips + mm + inner argmax, 16 / 32 / 64 | 67.2 / 56.3 / 52.6 | 15.4 / 14.3 / 13.8 |

PyTorch's NHWC bilinear kernel is far slower at 16-64 channels; the chunk size is within +-3 % with mixed sign.
The card path's peak (~1.16 GiB of activated row strips at 1080x1920) needs a row-restricted exact resize, which
PyTorch cannot do bit-exactly (a sub-image resize changes the float source coordinates); the gated `mask_up`
(`sigmoid_rows` / `classify`, LOG 217 / 222) already does it. Nothing changed.
