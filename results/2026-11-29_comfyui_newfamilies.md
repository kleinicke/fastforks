# ComfyUI node checks for the new library-level families (2026-11-29)

Command: `tools/comfyui_validate.py plan --models <tsv>` + `run` (stub ComfyUI, pack `load`, offline, cached weights; capped units, gpulock-low), commit b1cc0aa76 + recipe additions (RetrieveImages, AnomalyInspector, ScanDocument) in `tools/comfyui_validate.py`. GPU RTX 5060 Ti, 2026-11-29. Raw rows: `results/2026-11-29_comfyui_newfamilies.jsonl`.

No wiring bug found: every family is already listed in the model dropdowns (the lists come from the registry) and runs through the node noted below. Only the validator lacked input recipes for 3 nodes (added).

| Family / refs | Node(s) | Result |
|---|---|---|
| RT-DETRv4 s/m/l/x-coco | Detect (also detector dropdown of Track objects / segment / poses, Anonymize, Remove objects) | 4/4 ok |
| MM-Grounding-DINO t/b/l, LLMDet t/b/l | Detect (open vocabulary text; also the video nodes' detector dropdowns) | 6/6 ok |
| Cellpose-SAM | Detect (also video detector dropdowns) | ok |
| ZipDepth base, base-npu | Depth, Refocus | 4/4 ok |
| EdgeTAM | Segment, Track segment (segmenter) | 2/2 ok (Segment 8 ms warm, 0.24 GB reserved) |
| PP-OCRv6 tiny/small/medium | OCR, Scan document | 6/6 ok |
| DocumentFigureClassifier v2.5 | Classify | ok |
| LVFace t/s/b/l | Retrieve images, Localize / SfM retrieval dropdown | 8/8 ok (RetrieveImages + Localize) |
| MediaPipe face / hand landmarker | Pose | face ok; hand warn = no hand in the test image (astronaut): empty output by design |
| Sapiens2 seg 0.4b/1b | Semantic segment | 2/2 ok |
| Sapiens2 normal 0.4b/1b | Normals, Relight | 4/4 ok |
| Sapiens2 pose 0.4b/1b | Pose | 2/2 ok |
| CLIP / SigLIP2 image towers | Features, Anomaly inspector, Curate, Change detection (features) | Features ok for clip-b16/l14/h14, siglip2-b16/so400m14-378/g16; Anomaly inspector + Curate ok (clip-b16, siglip2-b16) |
| CLIP / SigLIP2 `-text` refs | Retrieve images, Localize / SfM retrieval dropdown (image side only) | siglip2-l16-256-text ok (RetrieveImages, Localize); clip-b16/b32/l14-openai-text and siglip2-b16-256-text: weights not in this machine's cache (offline), not run |

## Gaps (no node, not invented)

- Text towers: no node encodes a text query (the `-text` refs only work as image retrievers in Retrieve images / Localize / SfM; text search in Curate is not built, zero_shot / search are library only).
- V-JEPA 2 `video()`: no clip node. TripoSR: has node (w29).
- LVFace, a face-identity model, is offered in the place-retrieval dropdowns (works, but is not a place retriever); no face-verification node.
- Cellpose-SAM is a Detect entry (instance masks come through the node's mask output as for other detectors); no dedicated cell node.
- Hand landmarker on a real hand image was not checked (test image has none).
- Video nodes (Track *, Anonymize, Remove objects) list the new detectors but were not run per model (default detectors only); EdgeTAM as segmenter ran through Track segment.
