# Recipes

Finished jobs built from several models. The single tasks are in the [usage guide](usage.md#quickstart-per-task).

## More frames per second

```python
from fastforks import interpolation

model = interpolation.load("rife-4.26")
for i, new in enumerate(model.video("clip/frames")):  # a folder of frames, a list of images or a [T, 3, H, W] batch
    new.save(f"new/{i:05d}.png")  # the frame between frames i and i + 1
```

`timesteps=(0.25, 0.5, 0.75)` makes three new frames per pair, for four times the frame rate.

For 2K and 4K frames, `interpolation.load(..., flow_scale=0.5)` (or 0.25) estimates the motion on smaller frames and
makes the new frame at full size. RIFE, EMA-VFI and GIMM-VFI have the option. GIMM-VFI gets much faster and needs less
memory: on an RTX 5060 Ti a 2560 x 1440 pair takes 354 ms instead of 1371 ms (120 ms at 0.25), and 3840 x 2160 fits on
16 GB only with it. EMA-VFI makes better frames with 0.25 at both sizes and RIFE with 0.5 at 4K, but they are not faster.

## Restoring videos

```python
from fastforks import restoration

model = restoration.load("seedvr2-3b")
for i, result in enumerate(model.video("clip/frames")):  # a folder of frames, a list of images or a [T, 3, H, W] batch
    result.save(f"restored/{i:05d}.png")  # twice the size of the input
```

`video` works with every restoration model except the inpainting ones, for example to upscale a film to 4K. The GPU then
works on the next frame while you store this one, and `result.uint8()` is the frame as OpenCV and Pillow take it (RGB):

```python
model = restoration.load("span-x2")
for result in model.video(frames):
    writer.write(result.uint8()[..., ::-1])  # a cv2.VideoWriter, which takes BGR
```

On an RTX 5060 Ti a 1920 x 1080 frame becomes a 3840 x 2160 one in 43 ms, 41 ms of it the network. Copying the float
result to the CPU and converting it there takes 155 ms per frame.

SeedVR2 restores windows of consecutive frames together, so the detail it adds changes less from frame to frame than when
it is called with single images. It also matches the colours to the input.

Results come one at a time, and only one window is on the GPU. On an RTX 5060 Ti a 1280 x 720 output takes about 0.6 s
per frame and 14 GB of GPU memory. Pass `tile=384` for a 1920 x 1080 output on 16 GB.

## Video stabilisation

For the optical flow of a video, `flow.load("sea-raft-m").video(frames)` gives one result per pair of consecutive frames,
one at a time, and reads and converts each frame once. With Linux CUDA kernels, RAFT, SEA-RAFT, GMFlow and WAFT also
compute the image features of each frame once; `model(frames[:-1], frames[1:])` on one torch or NumPy batch does the
same for short clips. MEMFOF is made for `video`: it also uses the frame before each pair.

`flow.stabilize` steadies a shaky video: optical flow between consecutive frames gives the camera motion, the
camera path is smoothed over time and every frame is warped onto the smooth path.

```python
from fastforks import flow

out = flow.stabilize("clip/frames")  # a folder of frames, a list of images or a [T, 3, H, W] batch
out.frames  # [T, 3, H, W] uint8, the steady video at the input size
out.zoom, out.warps  # the fixed zoom that hides the borders, [T, 3, 3] output pixel -> input pixel
```

`smoothing` is the Gaussian width in frames (default 15; larger is steadier but needs more crop).
`max_crop=0.1` allows a zoom of up to 1 / 0.9 to hide the moving borders; where the smooth path would need more,
it is pulled towards the shaky one. `max_crop=None` keeps the full correction and leaves black borders (`out.mask`).
`motion="similarity"` (shift, roll, zoom) is the robust default; `"affine"` and `"homography"` also follow
perspective changes. Pairs without a clear camera motion (cuts, frames filled by a moving object) count as still,
with a warning. Rolling-shutter wobble is not corrected. The default flow model is `neuflow-v2` (Apache-2.0).

## Dataset curation

`retrieval.curate` finds near-duplicates and outliers in an image folder: every image is embedded (DINOv2 class
token by default), near-duplicates are linked by cosine similarity and grouped, and images far from their nearest
neighbours are outliers. Files are never deleted or moved.

```python
from fastforks import retrieval

cur = retrieval.curate("photos")  # a folder (recursive) or a list of files; model="dinov2-vits14"
cur.groups, cur.outliers  # near-duplicate groups (the one to keep first), outlier indices into cur.paths
cur.save("photos_report", copy=False)  # curation.json, keep.txt, duplicates.txt, outliers.txt (+ keep/ with copy)
```

`duplicate=0.985` links resized, recompressed or re-exposed copies but not neighbouring video frames; lower it
(0.95-0.97) to also group near-identical frames. Any features model (`pooler_output`) or retrieval model works as
`model`; SigLIP 2 embeds what is shown rather than the instance and needs a different threshold. `outlier_z=inf`
turns the outlier search off. A text model (`siglip2-b16-256-text`, `clip-b16-openai-text`, ...) also gives text search with `model.search("a dog", descriptors)`.

## Tracked objects, poses and anonymisation in videos

Three pipelines share one first stage: a detector in every frame, then ByteTrack, which gives every object an id that
stays the same across frames. `score_threshold` starts and extends tracks; weaker detections (down to 0.1) only extend
existing ones. The frames are given [as for every video method](usage.md#video-and-repeated-sizes).

```python
from fastforks import pose, promptable_segmentation

# every "person" and "dog", one mask per track and frame (Grounding DINO tiny + SAM 2.1 tiny, Apache-2.0)
inst = promptable_segmentation.segment_instances("clip/frames", "person, dog")
inst.labels  # [T, H, W] track id of each pixel, 0 for none (uint8 up to id 255, else wider)
inst.mask(3), inst.to_list()  # one track over time; per frame [{id, box, score, class_name, held}]

# top-down poses per track, One-Euro smoothed (RTMDet-m person + RTMPose-m, Apache-2.0)
poses = pose.track_poses("clip/frames", fps=30)
poses.ids[10], poses.keypoints[10]  # frame 10: [N] track ids, [N, K, 2] pixels
poses.save_openpose("out/json")  # OpenPose BODY_18 JSON per frame, person_id = track id

# blurred faces (RetinaFace ResNet-50, MIT); video=True keeps covering faces the detector misses
anon = pose.anonymize("clip/frames", video=True, method="pixelate")
anon.images, anon.mask  # [T, 3, H, W] uint8, [T, H, W] bool
```

`segment_instances` takes any text with an open-vocabulary detector (`grounding-dino-tiny`, `owlv2-b16`); a closed
one (`rf-detr-s-coco`) keeps the named ones of its classes. A track the detector misses keeps its mask for `hold`
frames (default 5) at its Kalman-predicted box (`held` in the rows). Where masks overlap, the smaller object is drawn
on top. SAM 2's own video propagation is not used: it takes prompts on the first frame only.

`track_poses` needs a top-down pose model (`rtmpose-*`, `dwpose-*` for 133 whole-body keypoints, ViTPose). The
One-Euro filter (`min_cutoff` in Hz, `beta` scaled by the box height, `fps` the frame rate) removes jitter while fast
motion keeps up; `min_cutoff=None` returns the raw keypoints. `openpose(t)` / `save_openpose` write BODY_18 (neck =
the shoulder midpoint) plus face and hands for whole-body models; COCO-17 order is required.

`anonymize` also takes single photos. `blocks` is the number of cells across a face (fewer: stronger), `margin` the
share of the face size added around it (hair, ears). `people="rf-detr-seg-s-coco"` covers whole people by their masks
(box-only detectors: their boxes). `faces="yunet-n"` is a smaller face detector (BSD-3). Licence plates are not
covered: fastforks has no plate detector yet.

There is no guarantee that every face is covered: a face the detector misses stays visible. On WIDER FACE val
(single images, defaults) RetinaFace ResNet-50 covers at least half of the face box for 96 % of the easy, 93 % of the
medium and 77 % of the hard faces; by face height 48 % at 10-16 px, 79 % at 16-32 px, 92-98 % from 32 px.
`retinaface-mobilenet0.25`: 93 / 89 / 67 %, `yunet-n`: 89 / 87 / 72 %. Check the `mask` output before publishing;
blur and pixelation with many `blocks` can be partly reversed by face recognisers, so use few `blocks` (4) for
strong anonymisation.

## Faces: restore, compare, search

```python
from fastforks import pose, restoration, retrieval

# every face of a photo, restored and blended back (RetinaFace + GFPGAN v1.4, Apache-2.0)
restoration.restore_faces("old_photo.jpg").save("restored.png")

# who is who: LVFace compares aligned 112 x 112 crops (non-commercial weights: set FASTFORKS_NONCOMMERCIAL=1)
faces = pose.load("retinaface-resnet50")("group.jpg")  # boxes, scores and five landmarks per face
crops = pose.align_faces("group.jpg", faces.keypoints)  # [N, 3, 112, 112]
d = retrieval.load("lvface-b")(crops).descriptor  # [N, 512], unit length
same = d @ d.T  # cosine similarity of every two faces
```

Two crops above 0.2 are likely the same person: on the CALFW pairs (years apart) the best threshold is 0.16 to 0.20 and
decides 95.5 to 96 % of them correctly. A higher threshold gives fewer false matches; check it on your own photos.

`restore_faces` also takes `codeformer` (non-commercial; `restoration.load("codeformer", fidelity=0.7)` stays closer to
the input) and a list of photos. It keeps the size of the photo.

## Photo effects from depth

Three effects from monocular depth, in plain PyTorch on the depth model's device:

```python
from fastforks import depth

out = depth.refocus("dog.jpg", focus=(320, 240), aperture=0.03)  # focus on pixel (x, y); 0.03: blur radius / diagonal
out = depth.refocus("dog.jpg", subject="birefnet-lite", highlights=3)  # the matted subject stays sharp, bright bokeh
lit = depth.relight("room.jpg", light=(1, -1, -0.5))  # from the top right, in camera axes (x right, y down, z away)
clip = depth.parallax("street.jpg", "orbit", frames=90, amount=0.04, fill="inpaint")  # [90, 3, H, W] uint8, a loop
```

`refocus` blurs depth layers by their distance to the focus plane in linear light (default depth model
`depth-anything-v2-s`, Apache-2.0); `focus` is a pixel, a nearness in `[0, 1]` or None (the subject, else the centre).
`relight` multiplies Lambert shading (`soft` wraps the light round, `ambient` lifts the dark side) of the MoGe-2 normals
(`moge-2-vitb-normal`) onto the photo without casting shadows. `parallax` renders the photo's 3D points along
`"orbit"`, `"dolly"`, `"dolly_zoom"` (the subject keeps its size) or your own `[N, 4, 4]` poses; the gaps behind
foreground edges are stretched from the background (`fill="stretch"`) or filled by LaMa (`"inpaint"`, `big-lama`).
Each takes a `DepthResult` of the photo as `depth=` / `normals=` to reuse a depth run.

Both `relight` and `parallax` default to MoGe-2. Microsoft licenses its [weights](https://huggingface.co/microsoft/moge-2-vitb-normal)
under CC BY-NC-SA 4.0. Set `FASTFORKS_NONCOMMERCIAL=1` to download them for non-commercial use.
For models included in the commercial pack, pass `normals="lotus-normal-d-v1-1"` to `relight` and
`depth="da3metric-large"` to `parallax`.

## Removing objects from videos

`restoration.remove_objects` removes objects from a video and fills in the background behind them:

```python
from fastforks import restoration

out = restoration.remove_objects("clip/frames", text="person, backpack")  # Grounding DINO + SAM 2 find them
out = restoration.remove_objects(frames, boxes=[[120, 80, 260, 400]])  # SAM 2 tracks the frame-0 box
out = restoration.remove_objects(frames, masks)  # [T, H, W] masks of your own, or one frame-0 mask SAM 2 tracks
out.frames, out.inpainted  # [T, 3, H, W] uint8; [T, H, W] the part no frame showed
```

The masks grow by `dilate` pixels (default 8: edges, motion blur). Background another frame shows is copied along the
optical flow (`sea-raft-s`, BSD-3; `neuflow-v2` is faster) where forward and backward flow agree; what no frame shows is
filled by LaMa on a few keyframes and carried along like real background, so it does not flicker. Pixels outside the
masks never change. Shadows and reflections stay unless the masks or the text cover them. `max_size` (default 960) is
the longest side the flow runs at; the colours are copied at the input size. The clip is held on the CPU: about 30 MB
of RAM per 480p frame (200 frames: 6 GB) and 70 MB per 1080p frame; the GPU holds only the current step (about 1 GB at
480p, 2.3 GB at 1080p, at any clip length). Time grows with frames x keyframes (16 keyframes, 200 frames at 480p: 55 s
on an RTX 5060 Ti). Name everything
that moves with the object (`"person, backpack"`): a class the text leaves out stays in the video.

## Chessboard calibration and photo stacks

```python
from fastforks import calibration, matching, restoration

cal = calibration.calibrate_board("board_photos/", board=(9, 6), square=0.025)  # inner corners; metres
cal.camera, cal.rms, cal.used, cal.std  # camera (fx fy cx cy, coefficients), RMS px, views kept, 1-sigma errors
cal.save("camera.yaml")  # OpenCV FileStorage; "ros" or "kalibr" as the second argument
rig = calibration.calibrate_rig(["left/", "right/"], board=(9, 6), square=0.025)  # same views in name order
rig.stereo()  # a stereo.geometry.StereoRig for `stereo` models' `rig=`; rig.save("stereo.yaml")
hdr = restoration.merge_exposures(["dark.jpg", "mid.jpg", "bright.jpg"], method="hdr")  # or "fusion" (Mertens)
sharp = restoration.focus_stack("stack/")  # .image all in focus, .index the sharpest photo per pixel
clean = restoration.merge_burst("burst/")  # less noise; restoration.clean_plate("tourists/"): the empty place
wall = matching.mosaic(["a.jpg", "b.jpg", "c.jpg"])  # a flat scene; matching.stitch for one standpoint
```

`fastforks calibrate board_photos/ --board 9x6 --square 0.025 -o camera.yaml` (`--format ros` / `kalibr`, several
folders for a rig). Models: `opencv` (k1 k2 p1 p2 k3, as `cv2.calibrateCamera`), `radtan` (k3 fixed, for few views),
`pinhole` and `kb4` (fisheye, as `cv2.fisheye` / Kalibr's equidistant). Take 10-20 photos with the board tilted by
up to 45 degrees and also near the image corners; corner 0 is next to the dark corner square, so the board's pose is
unambiguous for boards with an even and an odd count (9 x 6). A view whose corners do not fit is left out
(`used`). The detector is plain PyTorch: batches of photos are fastest on a GPU (3.9 ms per 1280 x 960 photo,
RTX 5060 Ti); on the CPU OpenCV's detector is faster (9.4 vs 15.3 ms).

## Scanning documents and codes

`ocr.scan` turns a photo of a page into the flat, upright page and its text:

```python
from fastforks import ocr

page = ocr.scan("receipt.jpg")  # BiRefNet lite finds the page, PP-LCNet turns it upright, PP-OCRv6 reads it
page.text, page.lines  # rows of text; per line text, score, quad (page pixels) and row
page.image, page.quad, page.rotation  # [3, h, w] uint8 page; its corners in the photo; degrees turned
page = ocr.scan("letter.jpg", dewarp="uvdoc", clean="binarize", codes=True)  # curved page, black on white, + codes
page.save("letter.pdf")  # the page with an invisible text layer (also .png, .jpg, .txt, .json)
codes = ocr.scan_codes("shelf.jpg", formats="common", effort="medium")  # QR, Data Matrix, EAN / UPC, Code 128, ...
codes[0].text, codes[0].format, codes[0].quad, codes[0].content  # value, "QRCode", [4, 2] corners, parsed payload
```

The page outline is the matting mask's convex hull fitted to four lines; a photo without a four-sided page is read
whole (`page_found` False). `dewarp` flattens curled or folded pages (UVDoc, MIT); `clean="denoise"` runs NAFNet
(`nafnet-sidd`) before reading, `"binarize"` only changes the returned image. The reading order is one column (rows
top to bottom, words left to right). Each step takes a model id, a loaded model or None (skip it). `ocr.scan_codes`
and `codes=True` need tapirscan (`pip install "fastforks-core[codes]"` or `pip install tapirscan`; MIT OR Apache-2.0,
wheels for Linux glibc, macOS and Windows x64); it runs on the CPU. On 16 synthetic 1280 x 960 photos of turned and
tilted pages (RTX 5060 Ti): corner error 1.0 px on average, no wrong character after `scan` vs 51 % for PP-OCRv6 on
the photo, 71 ms per page (75 ms at a new page size), 490 MB peak GPU memory; `scan_codes` decodes 8 of 8 QR codes in
30 ms per photo. `save` creates missing folders and replaces an existing file; the PDF page is at most A4 and its text
layer holds any Unicode text (CJK, emoji).

Limits: one page and one text column per photo. Two pages in one photo come back as one page; the lines of a
two-column page are read row by row across both columns. A close-up with the page corners cut off is read whole.
Curved pages need `dewarp="uvdoc"`. BiRefNet lite sometimes misses dense tables or a page on a dark background (the
photo is then read whole). `page="birefnet"` finds those, but it can take a busy background for the page. The page is
only turned when PP-LCNet is at least 75 % sure; a photo that is not a document can still be turned. EXIF orientation
of files is applied. Pages smaller than about 600 px are often
misread. 1D codes (EAN, Code 128) need about 2 px per bar and a sharp photo; QR and Data Matrix are more forgiving.
Nothing is sent over the network except the first download of the weights.
