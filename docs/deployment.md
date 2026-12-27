# Servers and deployments

What changes when models run in a service, a batch worker or on a machine without a GPU. [Docker and offline use](docker.md) have their own page.

## Serving (web service, batch worker)

- One model per process and GPU: calls hold a process-wide lock, so threads add no throughput; scale with
  processes (load the model inside each worker, see [Processes](#notes-for-deployments)) or one process per GPU.
- Warm up before the first request: `model.warmup([(height, width), ...])` with the sizes you serve. It calls the model
  about 15 times per size, until a CUDA graph is captured and timed.
- Cap the input size yourself (e.g. resize to a few buckets): one 48 MP upload keeps the reserved GPU memory high
  (allocator cache); `torch.cuda.empty_cache()` after such a request gives it back.
- Map errors to HTTP: `InputError` / `ArgumentError` (bad image, bad keyword) to 4xx, other `FastforksError`
  subclasses (`WeightsError`, `BackendUnavailableError`, ...) to 5xx; one `except fastforks.FastforksError` covers all.
- Images as uploaded bytes: pass `bytes`, `bytearray` or `io.BytesIO` of the encoded file; corrupt data raises `InputError`.
- Image inputs also take an `http://` or `https://` URL (`model("https://example.com/cat.jpg")`; downloaded, 30 s timeout, 100 MB cap).

A detection service with FastAPI (`uvicorn service:app`). The endpoint is a plain `def`, which FastAPI runs in a
thread; in an `async def` the model would block all other requests:

```python
# needs: pip install "fastforks-core[torchvision]" fastapi python-multipart uvicorn
import fastforks
from fastapi import FastAPI, HTTPException, UploadFile
from fastforks import detection

app = FastAPI()
model = detection.load("rtmdet-s-coco")
model.warmup([(720, 1280)])  # the size you serve


@app.post("/detect")
def detect(file: UploadFile):
    try:
        return model(file.file.read(), score_threshold=0.4).to_list()
    except (fastforks.InputError, fastforks.ArgumentError) as e:
        raise HTTPException(422, str(e)) from e
```

## Notes for deployments

Per-frame loop (mono depth, detection, classification): load once, warm up at the frame size, then call per frame.
There is no `run_many` and no folder command outside stereo; for a folder of images load once and loop:

```python
import pathlib
from fastforks import depth

model = depth.load("depth-anything-v2-s")
for p in sorted(pathlib.Path("images").glob("*.jpg")):
    model(p).save(f"out/{p.stem}.tif")
```

With a small model, reading a JPEG (about 10 ms for 2 MP on one core) and writing the result take longer than the
network. `read_images` decodes the next files in background threads, and a second pool can write the results:

```python
import collections
from concurrent.futures import ThreadPoolExecutor
import fastforks

paths = sorted(pathlib.Path("images").glob("*.jpg"))
with ThreadPoolExecutor(4) as writers:
    pending = collections.deque()
    for p, image in zip(paths, fastforks.read_images(paths, workers=8)):
        pending.append(writers.submit(model(image).save, f"out/{p.stem}.tif"))
        if len(pending) > 8:  # each waiting result holds GPU memory
            pending.popleft().result()
    for f in pending:
        f.result()  # raises if a file could not be written
```

A pair or view list given as files in one call (matching, stereo, flow, multiview) is decoded in parallel.

```python
import time
from fastforks import detection

det = detection.load("rtdetrv2-s-coco", max_detections=30)  # limit set when loading
det(first_frame, score_threshold=0.5)  # warm up at the real input size
for frame in frames:  # numpy HWC uint8, torch or PIL; keep the size fixed, call from one thread
    boxes = det(frame, score_threshold=0.5)  # score threshold can be overridden per call
```

`kernels` keeps CUDA graphs for repeated input sizes. A stream of many different sizes can grow reserved memory, up to a
per-model cap on graphs. Fixed sizes or a few size buckets limit that growth. `del model; gc.collect(); torch.cuda.empty_cache()` releases a model's share. Host RSS of a GPU process is mostly the CUDA / cuDNN libraries
(about 1.1 GB for plain PyTorch with one conv and one GEMM, 2.3 GB for a detection model).

CPU-only install: take PyTorch's CPU wheel first (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`; take torchvision from the same index, the PyPI one is a CUDA build that breaks against `torch+cpu`), then `pip install fastforks-core`: the lean
CPU install is about 0.9 GB on disk, mostly torch.
`fastforks env` shows the thread count and whether torch is a CPU build.

Processes: a model cannot be pickled (it holds device memory and locks), so with `multiprocessing` / a `Pool` load the
model inside each worker (`initializer=`), or start workers with `spawn`. Loading it before a `fork` and calling it in
the child can deadlock in the CPU thread pool (libgomp); fastforks logs a warning once when a forked child calls such a
model. Results pickle, and `torch.save(result, path)` / `torch.load(path)` work with the default
`weights_only=True`.

Provenance: `result.backend` also carries `library` (the fastforks version) and `weights` (SHA-256 of the recorded weight
files; with `load(weights=PATH)` see `backend.checkpoint`); the kernel libraries and builds are in `backend.kernels`.

Audits: `fastforks list --format json` (or `csv`) prints every model with its code and weights licence, commercial
status and reasons, data notes, revision, weights URLs and SHA-256. `FASTFORKS_COMMERCIAL_ONLY=1` makes `load` raise a
`LicenceError` for every model whose status is not `yes` (also with `weights=PATH` and for cached weights) and
`list` / `list_models` show only the `yes` models. `commercial=yes` includes copyleft licences (GPL): check the licence
column of `list` / `info`. Weight URLs on Hugging Face are pinned to a commit; the weights of
other hosts (Google Drive, Dropbox, GitHub releases) are pinned by SHA-256 only.

Kernel trust model: the kernel binaries come from our Hugging Face repo; their SHA-256 are in the manifest inside the
wheel (which pip installs from PyPI) and every download is checked against it before it is loaded. There are no
signatures or SBOM yet, so the wheel's integrity is the root of trust (pin it with `pip --require-hashes`).

## Several GPUs

`portable` runs on any device: `stereo.load(..., device="cuda:1")`. `kernels` uses one CUDA device per process (the
kernels are bound to one context); a second device in the same process raises `BackendUnavailableError`. Use one
process per GPU.

## Threads

Deployment: CUDA and MPS calls take one process-wide lock and `kernels` binds one CUDA device per process, so run models in parallel
(or one per GPU) as separate processes.

Calls from several threads give the same outputs as single-threaded calls. Load every model before other threads
start calling models.

| case | behaviour |
|---|---|
| one model, several threads | calls run one at a time (a model is not reentrant) |
| CUDA calls of different models | one at a time per process (one process-wide lock), so a pipeline of models in threads does not overlap on the GPU: use one process per model |
| MPS calls of different models | one at a time per process (the same lock: PyTorch's MPS backend is not thread-safe) |
| MLX calls (`device="mlx"`) | one at a time per process (the same lock); a model may be loaded in one thread and called from others |
| CPU calls of different models | run in parallel |
| a model called inside another model's call | allowed (the lock is reentrant) |
| CUDA streams | calls run on the caller's current stream (`with torch.cuda.stream(s):`), also `TensorRTEngine`; synchronise that stream before reading outputs on another one |
| devices | `kernels`: one CUDA device per process |

## Running on the CPU

`device="cpu"` runs the portable backend in float32. Install the CPU wheels of `torch` and `torchvision` from the
same index first (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`), then
`pip install -e '.[libs]'` or `pip install fastforks` keeps them. On a Ryzen 7 5800X (8 threads) fastforks is 1.0-2.2x faster
than the original code. Set `torch.set_num_threads(n)` before the first call to the cores you really have (in a
container, `os.cpu_count()` shows the host's). Going from 1 to 8 threads gives about 4x on large networks and 2x on
small ones. Kernels need CUDA. On a Mac the GPU ([MPS](apple.md#apple-silicon-mps)) is faster.

What to expect, on the CPU of an Apple M1 Pro (8 threads, float32, measured 2026-11-13; median ms per call and the
memory of the whole process):

| model | task | input | time (ms) | memory (MiB) |
|---|---|---|---|---|
| `parseq-tiny` | OCR, one text line | 32x128 | 15 | 279 |
| `dinov2-vits14` | features | 224x224 | 22 | 247 |
| `resnet50.tv2_in1k` | classification | 224x224 | 25 | 433 |
| `yolox-tiny` | detection | 800x1344 | 31 | 395 |
| `rf-detr-n-coco` | detection | 800x1344 | 60 | 524 |
| `bisenet-face-parsing` | segmentation | 512x512 | 92 | 421 |
| `rtmpose-t` | pose | 1080x1920 | 96 | 525 |
| `xfeat` | matching | 768x1024 | 204 | 523 |
| `depth-anything-v2-s` | depth | 994x1482 | 274 | 1406 |
| `sam2.1-hiera-tiny` | segmentation from points or boxes | 1024x1024 | 407 | 1038 |
| `sea-raft-s-spring` | optical flow | 1080x1920 | 1041 | 2265 |
| `hitnet-eth3d` | stereo | 994x1482 | 1375 | 6413 |
| `birefnet-lite` | matting | 1080x1920 | 2696 | 5917 |

Most other stereo, flow and restoration models take several seconds per image. `efficientnet_b0` (266 ms) and
`convnext_tiny` (425 ms) are also much slower on that CPU than `resnet50`.

## Keeping streamed weights on the GPU

For CUDA models supporting `stream=True`, you can spend part of the free GPU memory on a weight cache.
This helps repeated inference when copying transformer weights from host memory takes longer than the computation.

```python
import fastforks

model = fastforks.load("dinov3-vitl16", device="cuda", mode="kernels", stream=True)
kept_bytes = model.cache_streamed_weights(256)  # one 256 MiB budget for the entire model
features = model(image)  # first call uploads the selected weights
more_features = model(other_image)  # reuses them
model.cache_streamed_weights(0)  # release the cached weights
```

Set the budget before CUDA graph capture. The call returns the number of bytes selected in whole blocks.
Each call replaces the previous budget, including the SeedVR2 `keep` option. Models with no streamed
CUDA blocks return zero. The host copy stays available. Leave GPU memory for upload buffers, other weights,
activations, outputs and other processes. If the budget is too large, inference can run out of memory.
