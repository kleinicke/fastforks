
## Smoke test without ComfyUI

`tools/comfyui_validate.py` imports the pack as ComfyUI would, with stub `comfy` / `folder_paths` modules (one CUDA GPU),
and runs a node per model on a small real input: `python tools/comfyui_validate.py plan`, then `run --budget 600`
(capped unit + GPU lock, see AGENTS.md), then `report`. Use it to check the pack on a machine before installing ComfyUI.
