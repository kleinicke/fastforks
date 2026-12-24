"""The video pipelines on synthetic scenes with stub models and known ground truth: `promptable_segmentation.
segment_instances`, `pose.track_poses` (+ OpenPose JSON), `pose.anonymize`, and `ByteTracker.lost_tracks`."""

from __future__ import annotations

import json
import warnings
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import torch

from fastforks import pose, promptable_segmentation
from fastforks._core.errors import InputError
from fastforks._core.labels import label_set
from fastforks.detection import ByteTracker

if TYPE_CHECKING:
    from pathlib import Path

H, W = 64, 96
COCO = label_set("coco-keypoints-17")


def _video(t: int) -> torch.Tensor:
    """`[T, 3, H, W]` float frames of seeded noise; pixel (0, 0) of channel 0 holds `t / 100` (the stubs read it)."""
    x = torch.rand(t, 3, H, W, generator=torch.Generator().manual_seed(0)) * 0.8 + 0.1
    x[:, 0, 0, 0] = torch.arange(t) / 100
    return x


def _frame(x: torch.Tensor) -> int:
    return round(float(x[0, 0, 0]) * 100)


class _Dets:
    """A detection result: boxes, scores, labels, class_names, `[bool mask]` selection."""

    def __init__(
        self, boxes: list[list[float]], scores: list[float], labels: list[int], names: tuple[str, ...]
    ) -> None:
        self.boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        self.scores, self.labels = torch.tensor(scores), torch.tensor(labels, dtype=torch.int64)
        self.class_names, self.masks = names, None

    def __len__(self) -> int:
        return len(self.scores)

    def __getitem__(self, keep: torch.Tensor) -> _Dets:
        out = _Dets([], [], [], self.class_names)
        out.boxes, out.scores, out.labels = self.boxes[keep], self.scores[keep], self.labels[keep]
        return out


class _Detector:
    """Boxes from a function of the frame index; records the call options."""

    device = torch.device("cpu")

    def __init__(self, boxes: Any, names: tuple[str, ...], *, open_vocabulary: bool) -> None:
        self.boxes, self.class_names, self.open_vocabulary, self.calls = boxes, names, open_vocabulary, []

    def __call__(self, x: torch.Tensor, *, score_threshold: float | None = None, text: Any = None) -> list[_Dets]:
        self.calls.append((score_threshold, text))
        out = []
        for k in range(x.shape[0]):
            rows = self.boxes(_frame(x[k]))  # [(box, score, label)]
            out.append(_Dets([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], self.class_names))
        return out


def _square(t: int, x0: float, y0: float, size: float, vx: float) -> list[float]:
    return [x0 + vx * t, y0, x0 + vx * t + size, y0 + size]


# --- ByteTracker.lost_tracks ---


def test_lost_tracks_hold_the_predicted_box_for_max_age() -> None:
    bt = ByteTracker(track_thresh=0.5)
    for t in range(5):
        assert bt.update(np.array([[*_square(t, 10, 10, 20, 2.0), 0.9]])).ids.tolist() == [1]
    assert len(bt.lost_tracks()) == 0
    assert len(bt.update(np.zeros((0, 5)))) == 0  # frame 5: missed
    held = bt.lost_tracks(1)
    assert held.ids.tolist() == [1]
    assert held.labels is None
    np.testing.assert_allclose(held.boxes[0].numpy(), _square(5, 10, 10, 20, 2.0), atol=1.0)  # moved on
    bt.update(np.zeros((0, 5)))  # frame 6: missed again, 2 frames ago
    assert len(bt.lost_tracks(1)) == 0
    assert bt.lost_tracks(2).ids.tolist() == [1]
    assert bt.update(np.array([[*_square(7, 10, 10, 20, 2.0), 0.9]])).ids.tolist() == [1]  # found again: same id
    assert len(bt.lost_tracks()) == 0


# --- segment_instances ---


class _Sam:
    """Each box prompt -> its box filled (exact rectangle masks)."""

    device = torch.device("cpu")

    def __init__(self) -> None:
        self.prompts: list[list[list[float]]] = []

    def __call__(self, image: torch.Tensor, *, input_boxes: list[list[float]], multimask_output: bool) -> Any:
        assert not multimask_output
        assert image.shape == (3, H, W)
        self.prompts.append(input_boxes)
        masks = torch.zeros(len(input_boxes), 1, H, W, dtype=torch.bool)
        for k, (x0, y0, x1, y1) in enumerate(input_boxes):
            masks[k, 0, round(y0) : round(y1), round(x0) : round(x1)] = True
        return SimpleNamespace(masks=masks)


def _two_objects(t: int) -> list[tuple[list[float], float, int]]:
    rows = [(_square(t, 4, 8, 30, 2.0), 0.9, 0)]  # a large box moving right
    if t != 3:  # the small one is missed in frame 3
        rows.append((_square(t, 20, 16, 10, 1.0), 0.8, 1))  # on top of the large one
    return rows


def test_segment_instances_ids_masks_and_held_tracks() -> None:
    det = _Detector(_two_objects, ("cat", "ball"), open_vocabulary=True)
    calls: list[tuple[int, int]] = []
    out = promptable_segmentation.segment_instances(
        _video(6), "cat, ball", detector=det, segmenter=_Sam(), hold=2, progress=lambda *a: calls.append(a)
    )
    assert calls == [(6, 12)] + [(i, 12) for i in range(7, 13)]  # detection (one batch), then each frame segmented
    assert det.calls[0] == (0.1, ["cat", "ball"])  # ByteTrack's low-score floor; the text as names
    assert out.labels.shape == (6, H, W)
    assert out.labels.dtype == torch.uint8  # the smallest dtype that holds the ids
    assert out.class_names == ("cat", "ball")
    assert out.ids.tolist() == [1, 2]
    for t in range(6):
        big, small = _square(t, 4, 8, 30, 2.0), _square(t, 20, 16, 10, 1.0)
        assert int(out.labels[t, 10, round(big[0]) + 1]) == 1  # the big one where the small one is not
        assert int(out.labels[t, 20, round(small[0]) + 4]) == 2  # the small one drawn over the big one
        assert int(out.labels[t, 50, 80]) == 0
        assert out.held[t].tolist() == ([False, True] if t == 3 else [False, False])
    assert out.mask(2)[3].sum() > 0  # held: still segmented from the predicted box
    rows = out.to_list()
    assert rows[3][1]["id"] == 2
    assert rows[3][1]["held"] is True
    assert rows[3][0]["class_name"] == "cat"
    json.dumps(rows)


def test_segment_instances_reads_each_frame_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastforks.depth._api import Clip  # noqa: PLC0415 - the loader it uses

    read: list[int] = []
    load = Clip.__getitem__
    monkeypatch.setattr(Clip, "__getitem__", lambda self, index: read.extend(index) or load(self, index))
    det, calls = _Detector(_two_objects, ("cat", "ball"), open_vocabulary=True), []
    out = promptable_segmentation.segment_instances(
        _video(10), "cat, ball", detector=det, segmenter=_Sam(), progress=lambda *a: calls.append(a)
    )
    assert read == list(range(10))
    assert calls == [(i, 20) for i in range(8, 17)] + [(i, 20) for i in range(18, 21)]  # batches of 8 frames
    assert out.ids.tolist() == [1, 2]


def test_segment_instances_labels_widen_for_large_ids() -> None:
    from fastforks.promptable_segmentation.video_instances import _fit, _paint  # noqa: PLC0415 - the helpers

    labels = np.zeros((2, 4, 4), dtype=np.uint8)
    labels[0, 0, 0] = 255
    assert _fit(labels, 255) is labels
    for top, dtype in ((256, np.int16), (40000, np.int32), (2**40, np.int64)):
        wide = _fit(labels, top)
        assert wide.dtype == dtype
        assert np.array_equal(wide.astype(np.int64), labels.astype(np.int64))  # the values stay
        masks = np.zeros((1, 4, 4), dtype=bool)
        masks[0, 1] = True
        wide[1] = _paint(masks, np.array([top]), np.array([[0.0, 0.0, 4.0, 2.0]]), wide.dtype)
        assert int(wide[1, 1, 0]) == top
        tensor = _paint(torch.from_numpy(masks), np.array([top]), np.array([[0.0, 0.0, 4.0, 2.0]]), wide.dtype)
        np.testing.assert_array_equal(tensor.numpy(), wide[1])


def test_segment_instances_closed_vocabulary_keeps_named_classes() -> None:
    det = _Detector(_two_objects, ("cat", "ball"), open_vocabulary=False)
    out = promptable_segmentation.segment_instances(_video(4), ["Ball"], detector=det, segmenter=_Sam(), hold=0)
    assert det.calls[0] == (0.1, None)
    assert out.ids.tolist() == [1]  # the ball only
    assert out.class_names == ("cat", "ball")
    assert out.tracks[0].labels.tolist() == [1]
    assert out.labels[3].sum() == 0  # missed and hold=0: nothing
    with pytest.raises(InputError, match="open-vocabulary"):
        promptable_segmentation.segment_instances(_video(2), "dog", detector=det, segmenter=_Sam())


@pytest.mark.parametrize(
    ("text", "kw"), [("", {}), (" , ", {}), ("cat", {"score_threshold": 1.0}), ("cat", {"hold": -1})]
)
def test_segment_instances_rejects_bad_input(text: str, kw: dict[str, Any]) -> None:
    det = _Detector(_two_objects, ("cat",), open_vocabulary=True)
    with pytest.raises(InputError):
        promptable_segmentation.segment_instances(_video(2), text, detector=det, segmenter=_Sam(), **kw)


# --- track_poses ---

_SHAPE = torch.tensor([[(k % 4) / 3, k / 16] for k in range(17)])  # keypoints in box units


def _walker(t: int) -> list[float]:
    return [10 + 1.5 * t, 4, 30 + 1.5 * t, 54]  # 20 x 50 px person walking right at 1.5 px per frame


class _Pose:
    """Keypoints at fixed places in each box plus seeded noise (sigma 1.5 px); the truth is noise-free."""

    device = torch.device("cpu")
    needs_boxes = True
    keypoint_names = COCO
    skeleton = ((0, 1),)

    def __init__(self) -> None:
        self.rng = torch.Generator().manual_seed(1)

    def __call__(self, x: torch.Tensor, *, boxes: list[torch.Tensor]) -> list[Any]:
        assert len(boxes) == x.shape[0]
        out = []
        for b in boxes:
            truth = b[:, None, :2] + _SHAPE[None] * (b[:, None, 2:] - b[:, None, :2])
            noise = 1.5 * torch.randn(truth.shape, generator=self.rng)
            out.append(SimpleNamespace(keypoints=truth + noise, keypoint_scores=torch.full(truth.shape[:2], 0.9)))
        return out


def _jitter(kps: list[torch.Tensor]) -> float:
    """Mean second difference over time (px): 0 for constant speed."""
    k = torch.stack([f[0] for f in kps])
    return float((k[2:] - 2 * k[1:-1] + k[:-2]).norm(dim=-1).mean())


def test_track_poses_ids_smoothing_and_openpose(tmp_path: Path) -> None:
    det = _Detector(lambda t: [(_walker(t), 0.9, 0)], ("person",), open_vocabulary=False)
    raw = pose.track_poses(_video(40), detector=det, model=_Pose(), min_cutoff=None)
    out = pose.track_poses(_video(40), detector=det, model=_Pose(), min_cutoff=1.0, beta=5.0)
    assert all(i.tolist() == [1] for i in out.ids)
    assert out.size == (H, W)
    assert out.keypoint_names == COCO
    assert out.skeleton == ((0, 1),)
    assert torch.equal(out.keypoints[0], raw.keypoints[0])  # the first sample passes through
    assert _jitter(out.keypoints) < 0.4 * _jitter(raw.keypoints)  # jitter removed ...
    truth = torch.stack([b[0, :2] + _SHAPE * (b[0, 2:] - b[0, :2]) for b in out.boxes[20:]])
    err = (torch.stack([k[0] for k in out.keypoints[20:]]) - truth).norm(dim=-1).mean()
    raw_err = (torch.stack([k[0] for k in raw.keypoints[20:]]) - truth).norm(dim=-1).mean()
    assert err < raw_err  # ... and the result is closer to the truth (lag below the noise)
    row = out.to_list()[5][0]
    assert row["id"] == 1
    assert len(row["keypoints"]) == 17
    assert len(row["keypoints"]["nose"]) == 3
    paths = out.save_openpose(tmp_path, threshold=0.5)
    assert [p.name for p in paths[:2]] == ["000000000000_keypoints.json", "000000000001_keypoints.json"]
    doc = json.loads(paths[7].read_text())
    assert doc["canvas_width"] == W
    assert doc["canvas_height"] == H
    assert doc["people"][0]["person_id"] == [1]
    assert len(doc["people"][0]["pose_keypoints_2d"]) == 18 * 3


def test_track_poses_rejects_bottom_up_and_unknown_person() -> None:
    det = _Detector(lambda t: [(_walker(t), 0.9, 0)], ("person",), open_vocabulary=False)
    bottom_up = _Pose()
    bottom_up.needs_boxes = False
    with pytest.raises(InputError, match="top-down"):
        pose.track_poses(_video(2), detector=det, model=bottom_up)
    with pytest.raises(InputError, match="person"):
        pose.track_poses(_video(2), detector=_Detector(lambda _: [], ("car",), open_vocabulary=False), model=_Pose())


def test_openpose_body18_order_neck_and_wholebody() -> None:
    kp = torch.arange(17 * 2, dtype=torch.float32).view(1, 17, 2)
    sc = torch.linspace(0.1, 0.9, 17)[None]
    (person,) = pose.openpose_people(kp, sc, COCO)
    body = np.array(person["pose_keypoints_2d"]).reshape(18, 3)
    np.testing.assert_allclose(body[0], [0, 1, 0.1], atol=1e-3)  # nose
    np.testing.assert_allclose(body[1, :2], (kp[0, 5] + kp[0, 6]) / 2)  # neck: between the shoulders
    np.testing.assert_allclose(body[1, 2], float(sc[0, 5]), atol=1e-3)  # with the weaker shoulder's score
    np.testing.assert_allclose(body[2, :2], kp[0, 6])  # right shoulder (COCO 6)
    np.testing.assert_allclose(body[14:, :2], kp[0, [2, 1, 4, 3]])  # right eye, left eye, right ear, left ear
    (cut,) = pose.openpose_people(kp, sc, COCO, threshold=0.5)
    assert np.array(cut["pose_keypoints_2d"]).reshape(18, 3)[0].tolist() == [0, 0, 0]  # weak: not found
    whole = label_set("coco-wholebody-133")
    (wb,) = pose.openpose_people(torch.rand(1, 133, 2), torch.rand(1, 133), whole)
    assert len(wb["face_keypoints_2d"]) == 68 * 3
    assert len(wb["hand_left_keypoints_2d"]) == len(wb["hand_right_keypoints_2d"]) == 21 * 3
    with pytest.raises(InputError, match="COCO body"):
        pose.openpose_people(torch.rand(1, 21, 2), torch.rand(1, 21), label_set("coco-wholebody-hand-21"))


# --- anonymize ---

_FACE = [40.0, 20.0, 60.0, 44.0]


class _Faces:
    """One face per frame at `_FACE` (moving right by `vx` px per frame), missing in `missing` frames."""

    device = torch.device("cpu")

    def __init__(self, vx: float = 0.0, missing: tuple[int, ...] = ()) -> None:
        self.vx, self.missing = vx, missing

    def __call__(self, x: torch.Tensor) -> list[Any]:
        out = []
        for k in range(x.shape[0]):
            t = _frame(x[k])
            box = [] if t in self.missing else [[_FACE[0] + self.vx * t, _FACE[1], _FACE[2] + self.vx * t, _FACE[3]]]
            out.append(SimpleNamespace(boxes=torch.tensor(box).reshape(-1, 4), scores=torch.full((len(box),), 0.9)))
        return out


def _changed(out: Any, video: torch.Tensor, t: int, box: list[float]) -> float:
    """Mean absolute change (0..255) inside the core of `box` in frame `t`."""
    x0, y0, x1, y1 = (round(v) for v in box)
    cy, cx = slice(y0 + 4, y1 - 4), slice(x0 + 4, x1 - 4)
    before = (video[t] * 255).round()
    return float((out.images[t].float() - before)[:, cy, cx].abs().mean())


@pytest.mark.parametrize("method", ["blur", "pixelate"])
def test_anonymize_covers_the_face_only(method: str) -> None:
    video = _video(2)
    out = pose.anonymize(video, faces=_Faces(), method=method, blocks=4)
    assert out.images.shape == (2, 3, H, W)
    assert out.images.dtype == torch.uint8
    assert out.mask.shape == (2, H, W)
    assert _changed(out, video, 0, _FACE) > 20  # noise averaged away
    face = out.images[0, :, 24:40, 44:56].float()
    assert face.std(dim=(1, 2)).mean() < 0.4 * (video[0, :, 24:40, 44:56] * 255).std(dim=(1, 2)).mean()
    outside = torch.ones(H, W, dtype=torch.bool)
    outside[14:51, 35:65] = False  # the face box with its 20 % margin, rounded out
    assert torch.equal(out.images[0][:, outside], (video[0] * 255).round().to(torch.uint8)[:, outside])
    assert out.mask[0, 32, 50]
    assert not out.mask[0, 2, 2]
    assert not out.mask[0][outside].any()
    assert torch.equal(out.faces[0], torch.tensor([_FACE]))
    if method == "pixelate":  # 4 cells across the shorter side: constant blocks at the centre
        cell = out.images[0, :, 30:33, 51:54].float()  # inside one 7 x 7 px cell
        assert cell.std(dim=(1, 2)).max() < 1.0


def test_anonymize_video_holds_missed_faces() -> None:
    video = _video(10)
    faces = _Faces(vx=2.0, missing=(6, 7))
    plain = pose.anonymize(video, faces=faces)
    held = pose.anonymize(video, faces=faces, video=True, hold=3)
    moved = [_FACE[0] + 2.0 * 7, _FACE[1], _FACE[2] + 2.0 * 7, _FACE[3]]
    assert _changed(plain, video, 7, moved) == 0  # missed: shown
    assert _changed(held, video, 7, moved) > 20  # tracked: covered at the predicted place
    assert [len(f) for f in held.faces] == [1] * 10  # one region per frame (the tracked face is not drawn twice)
    late = pose.anonymize(video, faces=_Faces(vx=2.0, missing=(6, 7, 8, 9)), video=True, hold=2)
    assert [len(f) for f in late.faces[6:]] == [1, 1, 0, 0]


class _FaceRows(_Faces):
    """Faces from a function of the frame index: `rows(t) -> [(box, score)]`."""

    def __init__(self, rows: Any) -> None:
        self.rows = rows

    def __call__(self, x: torch.Tensor) -> list[Any]:
        out = []
        for k in range(x.shape[0]):
            rows = self.rows(_frame(x[k]))
            boxes = torch.tensor([r[0] for r in rows], dtype=torch.float32).reshape(-1, 4)
            out.append(SimpleNamespace(boxes=boxes, scores=torch.tensor([r[1] for r in rows], dtype=torch.float32)))
        return out


@pytest.mark.parametrize("side", ["left", "right", "top"])
def test_anonymize_covers_faces_cut_by_the_image_border(side: str) -> None:
    """A face half outside the image: its visible part is covered like the same part of a whole face."""
    box = {
        "left": [-10.0, 20.0, 14.0, 44.0],
        "right": [W - 14.0, 20.0, W + 10.0, 44.0],
        "top": [40.0, -12.0, 60.0, 12.0],
    }
    out = pose.anonymize(_video(1), faces=_FaceRows(lambda _: [(box[side], 0.9)]))
    inner = {
        "left": (slice(24, 41), slice(0, 12)),
        "right": (slice(24, 41), slice(W - 12, W)),
        "top": (slice(0, 10), slice(44, 57)),
    }
    assert out.mask[0][inner[side]].all()


def test_anonymize_blurs_a_face_sliver_at_the_border_with_the_face_cell_size() -> None:
    """Only 4 px of a 24 px wide face are in the image: the cells are the face's (not 8 across the sliver)."""
    video = _video(1)
    out = pose.anonymize(video, faces=_FaceRows(lambda _: [([-20.0, 20.0, 4.0, 44.0], 0.9)]), method="pixelate")
    before = (video[0, :, 26:38, 0:4] * 255).std(dim=(1, 2)).mean()
    assert out.images[0, :, 26:38, 0:4].float().std(dim=(1, 2)).mean() < 0.5 * before


def test_anonymize_video_holds_flickering_and_weak_faces() -> None:
    """A face seen every other frame, or only at a score just above `score_threshold`, is held in the frames between."""
    video = _video(10)
    flicker = pose.anonymize(video, faces=_FaceRows(lambda t: [(_FACE, 0.9)] if t % 2 else []), video=True)
    assert [bool(m[32, 50]) for m in flicker.mask[1:]] == [True] * 9
    weak = pose.anonymize(video, faces=_FaceRows(lambda t: [(_FACE, 0.55)] if t < 5 else []), video=True)
    assert [bool(m[32, 50]) for m in weak.mask] == [True] * 10


def test_anonymize_warns_when_a_loaded_face_model_cuts_above_score_threshold() -> None:
    """A loaded face model keeps its own threshold (RetinaFace 0.8): weaker faces would silently stay visible."""
    image = _video(1)[0]
    strict = _Faces()
    strict.options = {"score_threshold": 0.8}
    with pytest.warns(UserWarning, match="score_threshold=0.8"):
        pose.anonymize(image, faces=strict)
    strict.options = {"score_threshold": 0.1}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pose.anonymize(image, faces=strict, video=True)


class _AnchorLimited:
    """Like RetinaFace: finds the face of a `_BIG` px image only where it is at most 500 px in the model input."""

    device = torch.device("cpu")
    options: dict[str, float] = {}  # noqa: RUF012

    def __call__(self, x: torch.Tensor) -> list[Any]:
        box = [v * x.shape[-1] / _BIG for v in _BIG_FACE]
        found = box[2] - box[0] <= 500
        boxes = torch.tensor([box] if found else []).reshape(-1, 4)
        return [SimpleNamespace(boxes=boxes, scores=torch.full((int(found),), 0.9))] * x.shape[0]


_BIG, _BIG_FACE = 1200, [200.0, 250.0, 750.0, 800.0]


def test_anonymize_finds_faces_larger_than_the_detector_anchors_on_a_smaller_copy() -> None:
    """A 550 px face in a 1200 px image, missed at full size: found on the 1024 px copy and covered."""
    out = pose.anonymize(torch.rand(3, _BIG, _BIG, generator=torch.Generator().manual_seed(0)), faces=_AnchorLimited())
    assert len(out.faces[0]) == 1
    np.testing.assert_allclose(out.faces[0][0].numpy(), _BIG_FACE, atol=2.0)
    assert out.mask[0, 525, 475]


def test_anonymize_single_image_and_bad_options() -> None:
    image = _video(1)[0]
    out = pose.anonymize(image, faces=_Faces())
    assert out.images.shape == (1, 3, H, W)
    for kw in ({"blocks": 1}, {"margin": -0.1}, {"method": "smear"}, {"score_threshold": 0.0}, {"hold": -1}):
        with pytest.raises(InputError):
            pose.anonymize(image, faces=_Faces(), **kw)
