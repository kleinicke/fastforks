# Drop-ins for rembg and controlnet_aux

Two modules replace the import line of existing code and run on fastforks models. Neither depends on `rembg` or
`controlnet_aux`.

```python
from fastforks.compat.rembg import new_session, remove  # was: from rembg import ...
from fastforks.compat.controlnet_aux import HEDdetector  # was: from controlnet_aux import HEDdetector

cutout = remove(image, session=new_session("birefnet-general"))  # RGBA PIL image
hint = HEDdetector.from_pretrained("lllyasviel/Annotators")(image, detect_resolution=512, image_resolution=512)
```

## rembg

`remove` accepts bytes, PIL images and numpy arrays and returns the same type, with `only_mask`, `post_process_mask`,
`bgcolor`, `putalpha` and `force_return_bytes`. `new_session(name)` maps the rembg session names to fastforks matting
models. The default is `birefnet-general` (commercial code and weights). Names without a fastforks model (`silueta`,
`isnet-anime`, `birefnet-dis` / `-hrsod` / `-cod` / `-massive`, `sam`, cloud sessions) raise `ValueError` listing the
available names.

| rembg session | fastforks model | licence |
|---|---|---|
| `birefnet-general`, `birefnet-general-fp16` | `birefnet` | commercial |
| `birefnet-general-lite` | `birefnet-lite` | commercial |
| `birefnet-portrait` | same model | commercial |
| `u2net`, `u2netp`, `u2net_human_seg`, `isnet-general-use` | same model | commercial |
| `bria-rmbg`, `rmbg-2.0` | `rmbg-2.0` | non-commercial (CC-BY-NC), only by name |

Also available by their fastforks names: `birefnet-matting`, `birefnet-hr-matting`, `ben2`, `inspyrenet`,
`inspyrenet-fast`, `isnet`. Differences:
`alpha_matting=True` and `vitmatte=True` both run ViTMatte on a trimap built from the same thresholds (no pymatting);
`decontaminate=True` estimates the foreground colours with `MattingResult.foreground` (no pymatting).

## controlnet_aux

The classes keep `from_pretrained` (the repo argument is accepted and ignored) and `__call__(input_image,
detect_resolution, image_resolution, output_type, ...)`, with the same resize rule (short side to the resolution, both
sides multiples of 64).

| class | fastforks model | licence |
|---|---|---|
| `HEDdetector`, `MLSDdetector`, `TEEDdetector`, `AnylineDetector` | `edges` | commercial |
| `MidasDetector` (BEiT-large instead of DPT-Hybrid), `ZoeDetector` | `depth` | commercial |
| `OpenposeDetector`, `DWposeDetector` | `detection` + `pose` rtmw-x, drawn in OpenPose style | commercial |
| `PidiNetDetector` | `edges` pidinet | non-commercial, labelled |
| `LineartDetector`, `LineartAnimeDetector` | `edges` | weights without licence |

Not available (`NotImplementedError`): Leres, NormalBae, Sam, MediapipeFace, ContentShuffle, Canny, LineartStandard,
Binary, Color. `FASTFORKS_COMMERCIAL_ONLY=1` blocks the non-commercial classes.

## Speed and agreement

Measured against the original libraries on an RTX 5060 Ti; see `dev-repo results 2026-11-29_dropins_bench.md` for the table,
command and commit.
