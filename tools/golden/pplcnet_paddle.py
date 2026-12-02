"""Reference side of `pplcnet.py`: the PaddleX inference program on given input tensors, in a PaddlePaddle venv.

    PADDLE_PYTHON -I tools/golden/pplcnet_paddle.py MODEL_DIR INPUT.npy OUTPUT.npz

`MODEL_DIR` holds the card's `inference.json` + `inference.pdiparams`; `INPUT.npy` is a transformed float32 batch
`[B, 3, 224, 224]`. Runs `paddle.inference` on the CPU in float32 without oneDNN (PaddleX's `StaticInfer` settings)
and writes the program's output (softmax probabilities) plus the package versions.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    model, inp, output = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import paddle  # noqa: PLC0415  # reference-only dependency
    from paddle import inference  # noqa: PLC0415

    config = inference.Config(str(model / "inference.json"), str(model / "inference.pdiparams"))
    config.disable_gpu()
    config.disable_mkldnn()
    config.set_cpu_math_library_num_threads(1)
    predictor = inference.create_predictor(config)
    x = np.load(inp).astype(np.float32)
    handle = predictor.get_input_handle(predictor.get_input_names()[0])
    handle.reshape(list(x.shape))
    handle.copy_from_cpu(x)
    predictor.run()
    probs = predictor.get_output_handle(predictor.get_output_names()[0]).copy_to_cpu()
    np.savez(output, probs=probs.astype(np.float32), versions=np.array(f"paddlepaddle {paddle.__version__}"))


if __name__ == "__main__":
    main()
