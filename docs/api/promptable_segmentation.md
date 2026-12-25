# Promptable segmentation API

_These pages are rendered by mkdocs (`uv run --group docs mkdocs serve`); in a plain viewer read the same text with `python -c "import fastforks; help(fastforks.promptable_segmentation)"`._

Argument and field names follow Hugging Face `transformers` (`SamModel` / `SamProcessor`), for one image per call:

| fastforks | Hugging Face | notes |
|---|---|---|
| `model.get_image_embeddings(image)` | `SamModel.get_image_embeddings(pixel_values)` | takes the raw image (the model resizes / pads); returns an `ImageEmbeddings`; for a batch one object holding every image, `emb[i]` per image |
| `model(image_or_embeddings, ...)` | `SamModel(pixel_values=... / image_embeddings=..., ...)` | |
| `input_points` `[P, N, 2]` | `input_points` `[B, P, N, 2]` | pixels of the input image (HF: the processor rescales them); no image batch `B` |
| `input_labels` `[P, N]` | `input_labels` `[B, P, N]` | 1 foreground, 0 background, -1 padding |
| `input_boxes` `[P, 4]` | `input_boxes` `[B, P, 4]` | `(x0, y0, x1, y1)` in input pixels |
| `input_masks` `[P, 1, h, w]` | `input_masks` | low-resolution logits (a previous `pred_masks`) |
| `multimask_output` | `multimask_output` | |
| `PromptableSegmentationResult.iou_scores` `[P, M]` | `iou_scores` `[B, P, M]` | |
| `PromptableSegmentationResult.pred_masks` `[P, M, h, w]` | `pred_masks` `[B, P, M, h, w]` | logits |
| `PromptableSegmentationResult.masks` `[P, M, H, W]` bool | `processor.post_process_masks(pred_masks, ...)` | upsampled to the input size and thresholded at 0 |

`P` is dropped from the result if no prompt had it (`input_points=[[x, y]]`, `input_labels=[1]` -> `masks [M, H, W]`).

`model.generate_masks(image)` finds the objects of an image without a prompt, for every model that takes points. It is
the original `SamAutomaticMaskGenerator` with its defaults and without crops.

```python
r = promptable_segmentation.load("sam2.1-hiera-small").generate_masks("street.jpg")
r.masks, r.boxes, r.scores  # [N, H, W] bool, [N, 4], [N] predicted IoU, best first
r.save("masks.json")  # COCO run lengths
```

Concept models (SAM 3, `"text"` in `model.prompts`; `load("sam3")` is typed as `ConceptSegmentationModel`) follow
`Sam3Model` / `Sam3Processor` and return every instance as a `ConceptSegmentationResult`:

| fastforks | Hugging Face | notes |
|---|---|---|
| `text` | `text` | the concept, e.g. `"yellow school bus"` |
| `input_boxes` `[N, 4]` | `input_boxes` `[B, N, 4]` | exemplar boxes of one prompt, `(x0, y0, x1, y1)` in input pixels; alone (original text `"visual"`) or with `text`; at most 256, `x1 > x0`, `y1 > y0`, within one image size of the image; an empty set needs `text` |
| `input_boxes_labels` `[N]` | `input_boxes_labels` `[B, N]` | 1 positive, 0 negative (default all 1); no padding label |
| `score_threshold` | `confidence_threshold` | default 0.5 |

`text`, `input_boxes_labels` and `score_threshold` on SAM / SAM 2 raise `InputError`.

SAM 3 and SAM 3.1 also take clicks (`input_points` + `input_labels`) and `input_masks` on an image, on PyTorch. The
result is then a `PromptableSegmentationResult`, as from SAM 2:

```python
model = promptable_segmentation.load("sam3")
r = model("street.jpg", input_points=[[320, 240]], input_labels=[1])  # the object at this pixel
best = r.masks[r.iou_scores.argmax()]  # [H, W]
```

A box on an image is always an exemplar: `input_boxes` finds every object like the one in the box. To segment only the
object in a box, click on it or use SAM 2. (In `video`, `input_boxes` marks the one object to follow.) Text or boxes
together with clicks raise `InputError`.

SAM 3.1 accepts the same image prompts and can track objects from first-frame prompts on
PyTorch. Access to the checkpoint remains gated by Meta on Hugging Face. Supply one binary mask per object at the original frame size.
The tracker packs simultaneously supplied masks into groups of 16. The output preserves input object order.

```python
from fastforks import promptable_segmentation

model = promptable_segmentation.load("sam3.1", device="cuda", mode="kernels")
video = model.video(frames, input_masks=first_frame_masks)  # [objects, height, width]
object_masks = video.masks  # [frames, objects, height, width]
```

For point or box initialization, pass `input_points` with `input_labels`, or `input_boxes` in first-frame pixel
coordinates. Image and video calls share the image encoder. The tracker weights load when a call needs them.

To follow a text concept throughout a clip on the PyTorch backends, call `concept_video`.
The detector looks for new instances on each frame and the tracker assigns stable, zero-based IDs.
Each frame contains its confirmed objects, so the object count can change during the clip.

```python
for frame in model.concept_video(frames, text="swan", max_objects=32):
    ids = frame.ids  # [objects]
    masks = frame.masks  # [objects, height, width], boolean
    boxes_xywh = frame.boxes_xywh  # [objects, 4], normalized to frame size
    scores = frame.scores  # detection confidence per object
```

SAM 2.1, SAM 3 and SAM 3.1 on PyTorch can reuse the visual encoder output for repeated spatial prompts.
SAM 3.1 also supports text prompts with separate preprocessing. Features live in host memory while you retain
the embedding. Allow 16 MiB per frame for SAM 2.1 or about 10 MiB for SAM 3 and SAM 3.1 in CUDA float16.
For a single request, pass the frames directly to `video` to avoid retaining the clip.

```python
clip = model.get_video_embeddings(frames, prompts="text")
swans = model.concept_video(clip, text="swan")
boats = model.concept_video(clip, text="boat")

spatial = model.get_video_embeddings(frames, prompts="spatial")
from_points = model.video(spatial, input_points=[[120, 80]], input_labels=[1])
from_boxes = model.video(spatial, input_boxes=[40, 30, 180, 160])
```

`max_objects` defaults to 16 and limits the number of simultaneous tracks. Tracking proceeds forward.
This API does not expose interactive edits or backward propagation.

Embeddings remember the model, backend and load options; a prompt call with embeddings from another model or other
options raises `InputError`.

`model.module()` (portable backends, for `torch.compile` / `torch.export`) returns the **image encoder only**: `[1, 3, H, W]`
RGB in `[0, 1]` -> `image_embeddings` (SAM 3: the FPN levels `fpn0`, `fpn1`, `fpn2`). The prompt encoder and mask decoder are not part of it.

`list_models` and `model_card` have the signatures documented under [task functions](index.md#task-functions).

::: fastforks.promptable_segmentation
