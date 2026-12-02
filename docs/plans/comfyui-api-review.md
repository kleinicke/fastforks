# ComfyUI packs: API review (2026-11-27, dev/v0.3.1)

Scope: what users see in `integrations/comfyui` (full pack) and `integrations/comfyui-commercial` (thin pack): the
nodes in nodes.py, nodes_vision/geometry/sfm/volume.py, convert.py, both generated READMEs, docs/comfyui.md, the 17
workflows (make_workflows.py), the pipelines and platform-tests plans. I only read the code; nothing was run. The
earlier audit (comfyui-ux-audit.md, 20 nodes) covered the older nodes. This review is mostly about the 12 nodes added
since then and about how all 32 nodes fit together.

## Verdict

The core is solid. Every model node shares `model / backend / dtype` (one `common()`), VALIDATE_INPUTS is the same
for all of them, the licence gate and the commercial split are clean (one implementation, same class names),
errors are one sentence each, output paths are sanitised, and the model cache is shared. The surface has drifted with
the new nodes:
- output names are missing or mean different things;
- the five JSON outputs follow five private schemas, and nothing documents them;
- Calibrate's cameras cannot feed Multiview or Stereo;
- metric results reach the graph only as 0-1 preview images;
- the docs and READMEs disagree with the code in several places, including one wrong generated line.

None of this is a blocker for code that works today. But class keys, input names, widget order and dropdown values
become API as soon as people save workflows, so the rename decisions below must be made **before v0.3.1 ships**. After
that, each one needs a compat shim.

Saved workflows store: the class key (`FastforksX`), input names (links and converted widgets) and `widgets_values`
**positionally**. Inserting a widget in the middle of a node, renaming an input or changing a dropdown value breaks
saved files. Titles, tooltips, categories, RETURN_NAMES (links are by index) and DESCRIPTION do not break them.

## Findings

Severity: **B** = blocker before release, **S** = should, **N** = nice. "Breaks?" means it breaks saved workflows if
changed after the release.

| # | Sev | Where | What | Proposed fix | Breaks? |
|---|-----|-------|------|--------------|---------|
| 1 | B | both READMEs, `readme_models` | "Structure from motion: no model (it applies a flow field)": SfM has `TASK = None`, so the generator copies Warp's model-free text | Let `readme_models` list the matcher and retrieval dropdowns of multi-dropdown nodes (the wiring point 3 of comfyui-pipelines.md was never done for the README); add a test that no non-Warp node gets the Warp text | no |
| 2 | B | naming freeze | Names that are about to become API and are weak: class keys `OCR`, `SfM` (abbreviations among words); SfM `threshold` (no unit); Match `matches` (an INT count, while the same name is also Match's JSON output); Multiview `reference` (vs SegmentLike `reference_image`); dropdown values with spaces or parentheses: `"none (match all pairs)"`, `"colmap scene"`, `"nerfstudio scene"`, `"most labelled"`, `"detect and paste back"`; units `metres` / `millimetres` | Decide **now**. Suggested: keep the `OCR` / `SfM` keys (short, recognisable) but write the rest as `snake_case` tokens: `none`, `colmap`, `nerfstudio`, `most_labelled`, `paste_back`, `m` / `mm`; `threshold` -> `ransac_px`; `matches` -> `max_matches`; `reference` -> `reference_view` | yes (after release) |
| 3 | S | SfM | It does not use `common()`, so `backend` and `dtype` have no tooltips; `threshold` has no tooltip (unit unknown to users); `pairs_per_image` says only "Most similar others."; VALIDATE_INPUTS rejects `_OLD_BACKENDS` while every other node accepts them; `mlx` silently becomes `auto`; retrieval ignores the user's dtype (`"auto"`); an empty `images_folder` (the default, also in w15) fails on the first run | Use the `common()` tooltips; tooltip "RANSAC threshold in pixels"; accept old backends like the other nodes; drop `mlx` from SfM's backend list (or say "mlx runs as auto"); pass `dtype` to retrieval | dropping `mlx` from the list: yes (do it now) |
| 4 | S | RETURN_NAMES | 13 nodes have none (Depth, Normals, Edges, Stereo, Upscale, Inpaint, FaceRestore, DepthCompletion, Interpolate, Segment, SegmentLike, VideoSegment, Warp), so the socket only says `IMAGE` / `MASK`. Visual outputs go by `colour_map`, `flow_image`, `pose_image`, `tracks_image`, `matches_image`, `overlay`, `preview`, `feature_map` | Add names to every output; one word per role: `image`, `mask`, `preview` (drawn overlays) and `json` / a noun for STRING data; US or UK spelling, but one of them (`color_map` matches ComfyUI core) | no (links are by index) |
| 5 | S | JSON outputs | Shapes differ. Detect: a list per image of {box, score, class_name}. OCR: a list per image of {text, score, quad}, but the output is named `boxes`. Match: per pair {points1, points2, scores, inliers, inlier_ratio, fundamental, ok}, or {error, …} on failure. PointTrack: {tracks, visible} for the whole batch. Multiview: {kind, views, intrinsics, cam_to_world}. Calibrate: a list per image of {intrinsics, vfov, roll, pitch, gravity}. Volume `classes`: {id: name}, while Classify's `classes` is plain text. Coordinate units are not stated anywhere | One "JSON outputs" section in docs/comfyui.md (shape, units: pixels of the input image, xyxy, matrix layout, radians or degrees); one rule: per image a list, with the batch on the outside; `ok` / `error` keys used the same way; rename OCR `boxes` -> `texts_json` or `ocr`, Volume `classes` -> `labels` | key renames: yes for consumers' custom code; do it before the release |
| 6 | S | Calibrate -> Multiview / Stereo | The calibration JSON cannot be wired anywhere: Stereo takes a file path (`calibration` STRING resolved as a file), Multiview has no camera input | For now document that Calibrate is a terminal node. Later, if Stereo should take a wired calibration, accept a JSON string as well as a path, using one schema shared with Multiview's `cameras` (`intrinsics` 3x3, `cam_to_world` 4x4) | no |
| 7 | S | metric outputs | Depth, Stereo (depth mode), Multiview and DepthCompletion return 0-1 normalised images only. Multiview scales each view separately (`depth_image(r.depth[i], None)`), so views are not comparable and white means something different in each. Metric values are lost unless exported | Multiview: one scale for the batch (min/max over all views). Document "preview image, not metric" in each tooltip. Add a raw depth type (like `FASTFORKS_FLOW`) only when a consumer node exists | adding an output at the end: no |
| 8 | S | `convert.resolve_path` | An absolute path reads any file the server process can read (Stereo calibration, DepthCompletion, SfM, Volume). That is fine locally but an exposure on a `--listen` server. A relative path is tried in ComfyUI's input folder, then the CWD (ambiguous) | Resolve relative paths only against the input folder. Allow absolute paths by default (the local use case) but document it; optionally an env switch `FASTFORKS_COMFYUI_INPUT_ONLY=1` for shared servers. Outputs are already safe (`output_prefix` rejects absolute paths and `..`) | no |
| 9 | S | input order | Docs (ux-audit) promise "image, then model / backend / dtype, batch_size last". In fact SegmentLike (reference_image, reference_mask), DepthCompletion (depth_file, unit), VideoMatte and Inpaint (mask) put inputs before `common()`; Stereo's optional order is batch_size, calibration, output; SfM and Volume start with a path | Freeze the current order (changing it breaks saved files) and update the rule to what is true: "required inputs, then model / backend / dtype, then options; new widgets only at the end" | yes, so do not reorder; only fix the doc |
| 10 | S | first-run defaults | These fail without edits: Segment and VideoSegment (empty prompts); SfM, Volume and DepthCompletion (empty paths, also in w15 / w17); in the commercial pack, Multiview's default `vggt-1b` and FaceRestore's default `codeformer` are nc, so the node silently shows another model | Segment: start with an empty-prompt error that names the three ways to prompt (it already does: keep it). Path nodes: a tooltip example (`input/sfm_photos`); workflows ship an example folder name. Commercial pack: pick a commercial DEFAULT per node or state the fallback in the README | default value changes: no |
| 11 | S | Features `size` | `step 14`, default 518, but DINOv3, SigLIP and RADIO use stride 16, so most values are not a multiple of the patch size | step 2 (or 1) plus a tooltip "rounded to the model's patch size"; round in `run` | no |
| 12 | S | Features / Classify dropdowns | 58 Features and about 60 Classify entries, alphabetical, with families interleaved; Classify also repeats the Tag (WD) and NSFW models, SemanticSegment repeats Parse's | Sort by family, then size (ComfyUI's combo has type-to-filter, so a family prefix is enough); drop entries that have their own node from Classify / SemanticSegment (keep them accepted by VALIDATE_INPUTS for old workflows) | hiding: no (still accepted); renaming ids: yes |
| 13 | S | docs/comfyui.md | L135-137 says no node lists depth-completion models (DepthCompletion does now); L150 "the two most recently used" (`_MAX_CACHED = 8`); the L153 batch_size list misses Calibrate and DepthCompletion and uses non-title names; table names differ from the titles ("Calibrate (GeoCalib, AnyCalib)" vs "Camera calibration", "OCR (PP-OCRv5, PARSeq)" vs "OCR text", "Feature map (DINOv2/v3…)" vs "Feature map (PCA)", "Restore faces (GFPGAN, CodeFormer)" vs "(GFPGAN / CodeFormer)"); the Segment row omits CLIPSeg; L236 "none of the nodes' models lacks [an MLX port]" is unverified for SfM, OCR, Volume | Generate the node table from `_NODES` (titles + model counts) like the README, or add a docs test that every title appears verbatim; fix the four facts | no |
| 14 | S | full README intro | The task list stops at face restoration: it omits calibration, OCR, features, matching, multi-view, depth completion, SfM and volume. The commercial README's "a node with no such model (Parse clothes / face) is not in this pack" does not mention Video matte (MatAnyone is nc) | Generate the intro task list from `_NODES`; list every node the commercial pack drops | no |
| 15 | S | titles | Some name a family (Segment (SAM), Video matte (MatAnyone), Inpaint (LaMa), Multi-view scene (VGGT / Pi3), Restore faces (GFPGAN / CodeFormer), Tag (WD tagger)), others not. "Segment (SAM)" also runs CLIPSeg / SAM 3; "Multi-view scene (VGGT / Pi3)" defaults to an nc model, and the commercial pack may list neither; "Stereo disparity" also outputs depth. Forms mix verbs (Detect objects, Classify) and nouns (Optical flow, Camera calibration) | Titles as task nouns without families: "Segment", "Multi-view scene", "Restore faces", "Stereo (disparity / depth)"; models go into DESCRIPTION. Display names are not stored in workflows | no |
| 16 | S | text outputs | Separators between images differ: blank line (Classify, OCR), newline (Tag, NsfwCheck); NsfwCheck's `nsfw_score` is the max over the batch, which is not said anywhere | One rule: one line per image, blank line between images for multi-line texts; tooltip / DESCRIPTION "max over the batch" | no |
| 17 | S | errors | Mixed style: "positive_points: …", "classes: …", "Flow needs a batch…", "need at least {n} images…"; backticks in some (Segment's `text`); exception types ValueError / FileNotFoundError / LicenceError. ComfyUI shows the message only | One style: `<input>: <what is wrong>; <what to do>` in lower case without backticks; the type does not matter to users | no |
| 18 | S | Multiview `reference` | max 4096, checked only at run time against the batch size | Keep the max (no static bound exists) but the error names the batch size; a tooltip "index into the image batch, 0-based" | no |
| 19 | S | Stereo | With a calibration rig `batch_size` is ignored silently; `output=depth` shows inverse depth clipped | Note both in the tooltips | no |
| 20 | S | Volume `filename_prefix` | `output_prefix(filename_prefix)` has no default argument, so an empty prefix becomes `fastforks/out` while the widget default is `fastforks/labels`; SfM passes its own default | Pass `"fastforks/labels"` like SfM | no |
| 21 | S | licence tags in values | Dropdown values carry ` [non-commercial]` / ` [licence unclear]`, and that is what gets saved (w14 saves `"matanyone [non-commercial]"`). VALIDATE_INPUTS strips tags, so tag changes are tolerated | Keep it, and keep the strip in all validators (SfM does it via `model_id`); add a test that a tagged and an untagged value both validate in every node | no |
| 22 | N | categories | All 32 nodes in one `fastforks` category | `fastforks/depth`, `/segmentation`, `/detection & pose`, `/video`, `/geometry & 3D`, `/restore & upscale`, `/classify`, `/medical`. CATEGORY is not stored in workflows | no |
| 23 | N | nodes.py (2166 lines) | Loader, cache, memory, licence, errors and 24 nodes in one file; group modules import private names (`_Node`, `_mm`, `_inputs`, `_IMAGE`, `_folder` from nodes_geometry into sfm / volume) with `_ = (…)` hacks, and the groups are imported at the bottom of nodes.py (cycle) | Move the helpers into `core.py` (public names, no underscore); nodes.py and the group modules import from core; `_NODES` assembled in `__init__`/`registry`; then split the 24 base nodes by group like the new ones | no (class keys unchanged) |
| 24 | N | duplication | Prompt parsing is copied in Segment and VideoSegment; batch loops are written by hand in Pose and Stereo next to `each()` | One `prompts()` helper; Pose / Stereo through `each()` where the shapes allow | no |
| 25 | N | how nodes are added | A node needs a class plus a `(key, class, title)` tuple in its module, the `_inputs` cache (comfyui-inputs.json), README regeneration and a workflow; only the first two are enforced | A checklist at the top of nodes.py (or a test that fails with the missing step: README stale, no docs row, no tooltip on an input) | no |
| 26 | N | Match `scores` | Pair JSON on failure keeps `points1/2` and `inliers` but drops `scores` and `fundamental` | Same keys on success and failure (empty lists / `null`) | no |

## Recommended order

1. **Before the release, the API freeze** (one small commit, then regenerate the workflows): #2 renames and dropdown
   values, the SfM `mlx` entry (#3), the JSON key renames (#5). Widget order stays as it is (#9). After this, every
   further rename needs an alias in VALIDATE_INPUTS and a doc line.
2. **Wrong facts** (no API change): #1 (README generator + test), #13 and #14 (docs, README intro), #20.
3. **Self-explaining nodes**: RETURN_NAMES (#4), the SfM tooltips and validation (#3), Features step (#11), the
   tooltips in #7 / #18 / #19, Multiview's shared depth scale (#7), text and error style (#16, #17), the commercial
   defaults (#10).
4. **A "JSON outputs" section** in docs/comfyui.md (#5, #6, #26) and the path rule (#8).
5. **Navigation**: sub-categories (#22), dropdown order and de-duplication (#12), titles (#15). All of these are free
   for saved workflows and can come in any later release.
6. **Refactor** (#23-#25) on its own branch, after the release; the class keys and inputs must stay identical (the
   existing contract test `test_every_node_matches_the_library` plus a dump of `INPUT_TYPES` before/after).

Tests for 1-4: `review/cpu_tests.sh --light` on the ComfyUI test files plus the repo-wide rule tests (AGENTS.md); no
GPU needed.
