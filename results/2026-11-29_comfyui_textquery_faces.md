# ComfyUI nodes: Text query, Verify faces (2026-11-29)

Commit base: ffb0972cc (+ uncommitted nodes at run time), GPU RTX 5060 Ti, offline cached weights.
Command: `tools/comfyui_validate.py run --only TextQuery,VerifyFaces` (capped unit, gpulock-low); raw rows in
`results/2026-11-29_comfyui_textquery_faces.jsonl`. Semantic check: script run through the node classes.

| case | result |
|---|---|
| TextQuery siglip2-l16-256-text | ok; "a cup of coffee" ranks the coffee photo first (4 garden photos + cup) |
| TextQuery clip-b16/b32/l14, siglip2-b16 | weights not in the local cache (not run) |
| VerifyFaces lvface-t/s/b/l | ok (API/sanity run) |
| VerifyFaces lvface-b, astronaut vs mirrored / rescaled / a WIDER face | similarity 0.856 / 0.771 / 0.040 (threshold 0.35: true, true, false) |

LVFace weights are non-commercial. Unit tests: `tests/test_comfyui_groups.py::test_text_query_and_verify_faces`.
