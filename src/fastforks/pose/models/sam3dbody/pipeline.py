"""SAM 3D Body's "full" inference of the people of one image, after Meta's `run_inference`.

1. The body decoder on every person crop (box x 1.25, square, 512 px); it also finds the two hands.
2. The hand decoder on the two hand crops of every person (box x 0.9; the left hand mirrored, so both are right hands).
   Skipped for people whose two crops are both too small for step 3: their hand results would go unused.
3. A hand result is used if its wrist rotation agrees with the body's, the crop is large enough, all its keypoints lie
   inside the crop and its wrist lands near the body's wrist.
4. The body decoder runs again, prompted with the wrists of the accepted hand results and the elbows. A person alone
   gets only the usable prompts (none: no second pass); of several, each gets four, the unusable ones as the dummy.
   So a person's result depends a little on whether others are in the call (the reference's rule).
5. The hand pose, hand scales and shape of the accepted hands replace the body's, the wrists are re-solved against
   the new forearms, and the body model is posed once more.

The camera is the call's `intrinsics` `[3, 3]`; without them a pinhole with focal length `sqrt(H^2 + W^2)` pixels and
the principal point in the image centre (the reference's default without a field-of-view estimator). As the reference,
the box condition and the depth use fx, the rays and the projection fx and fy. The mirrored left-hand pass mirrors the
camera too (cx -> W - cx, skew negated); the reference reuses the unmirrored one, the same for a centred camera. The
reference's wrist distance of one hand is divided by the other hand's crop size; that is reproduced here.
"""

from __future__ import annotations

import functools
import itertools
import math
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F

from fastforks._core.preprocess import IMAGENET_MEAN, IMAGENET_STD
from fastforks._core.upload import to_device
from fastforks.shared.topdown import crop

from . import body
from .params import (
    ASPECT,
    BODY_PADDING,
    CHUNK,
    CROP_EDGE,
    ELBOWS,
    GRID,
    HAND_CONT,
    HAND_FACTOR,
    HAND_PADDING,
    HAND_PIXELS,
    HAND_SHAPE,
    HAND_WRISTS,
    INVALID,
    LEFT_SCALE,
    LEFT_WRIST,
    LOWARMS,
    MIN_SIDE,
    RIGHT_SCALE,
    RIGHT_WRIST,
    SHARED_SCALE,
    SIZE,
    TWISTS,
    WRIST_ANGLE,
    WRIST_DISTANCE,
    WRIST_PARAMS,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.shared.cuda_graphs import GraphCache

    from .mhr import MHR
    from .net import SAM3DBody


class Region(NamedTuple):
    """Square crops of an image."""

    centre: torch.Tensor  # [P, 2]
    side: torch.Tensor  # [P]
    affine: torch.Tensor  # [P, 2, 3]: image -> crop pixels


def region(boxes: torch.Tensor, padding: float) -> Region:
    """The crops of `x0, y0, x1, y1` boxes `[P, 4]`."""
    centre = (boxes[:, :2] + boxes[:, 2:]) * 0.5
    w, h = ((boxes[:, 2:] - boxes[:, :2]) * padding).unbind(1)
    side = torch.maximum(h, w / ASPECT).clamp(min=MIN_SIDE)  # widened / heightened to 3 : 4, then the longer side
    s = SIZE / side
    affine = boxes.new_zeros(boxes.shape[0], 2, 3)
    affine[:, 0, 0] = affine[:, 1, 1] = s
    affine[:, :, 2] = SIZE / 2 - s[:, None] * centre
    return Region(centre, side, affine)


@functools.cache
def _cells(device: torch.device) -> torch.Tensor:
    """The crop pixel at each feature cell `[1, GRID]` (an antialiased resize of the pixel ramp), made once."""
    ramp = torch.arange(SIZE, dtype=torch.float32).view(1, 1, 1, SIZE)
    with torch.inference_mode(False):  # a cached tensor also serves calls outside inference mode
        cells = F.interpolate(ramp, size=(1, GRID), mode="bilinear", antialias=True, align_corners=False)
        return to_device(cells.view(1, GRID), device)


def rays(intrinsics: torch.Tensor, where: Region) -> tuple[torch.Tensor, torch.Tensor]:
    """(viewing rays `[P, 2, 32, 32]` at the feature cells, the box condition `[P, 3]`) of crops.

    `intrinsics`: one camera `[3, 3]` or one per crop `[P, 3, 3]`.
    """
    cells = _cells(where.affine.device)
    out = []
    for axis in (0, 1):
        pixel = (cells - where.affine[:, axis, 2:]) / where.affine[:, axis, axis, None]
        out.append((pixel - intrinsics[..., axis, 2, None]) / intrinsics[..., axis, axis, None])
    p = where.side.shape[0]
    x = out[0][:, None, :].expand(p, GRID, GRID)
    y = out[1][:, :, None].expand(p, GRID, GRID)
    offset = where.centre - intrinsics[..., :2, 2]
    condition = torch.cat((offset, where.side[:, None]), 1) / intrinsics[..., 0, 0, None]
    return torch.stack((x, y), 1), condition


def mirrored_camera(intrinsics: torch.Tensor, width: int) -> torch.Tensor:
    """The cameras `[..., 3, 3]` of the mirrored image (x -> W - x): cx -> W - cx, the skew negated."""
    flipped = intrinsics.clone()
    flipped[..., 0, 1] = -intrinsics[..., 0, 1]
    flipped[..., 0, 2] = width - intrinsics[..., 0, 2]
    return flipped


def pixels(points: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """Pixels `[..., N, 2]` of camera-frame points `[..., N, 3]`: `K p / z` as products.

    `intrinsics`: one camera `[3, 3]` or one per person `[P, 3, 3]`.
    """
    k = intrinsics[..., None, :, :]
    xy = points[..., :2] * k.diagonal(dim1=-2, dim2=-1)[..., :2] + points[..., 2:] * k[..., :2, 2]
    xy[..., 0] += points[..., 1] * k[..., 0, 1]  # skew
    return xy / points[..., 2:]


class Estimator:
    """The networks and body model of one loaded variant."""

    def __init__(
        self,
        net: SAM3DBody,
        backbone: Callable[[torch.Tensor], torch.Tensor],
        mhr: MHR,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        """`backbone`: normalised crops `[B, 3, 512, 512]` in `dtype` -> `[B, 5 + 1024, 1280]` (DINOv3 ViT-H+)."""
        self.net = net
        self.backbone = backbone
        self.dtype = dtype
        self.head = net.pose_head(hand=False)
        self.rigs = {hand: body.Rig(net.pose_head(hand=hand), mhr, hand=hand) for hand in (False, True)}
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
        # CUDA graphs of a decoder pass, body and hand branch (set by a runner)
        self.graphs: dict[bool, GraphCache] | None = None

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Backbone features plus the "no mask" embedding `[B, 1280, 32, 32]` of normalised crops `[B, 3, 512, 512]`."""
        tokens = self.backbone(x.to(self.dtype))[:, 5:].float()
        grid = tokens.transpose(1, 2).reshape(tokens.shape[0], -1, GRID, GRID)
        return grid + self.net.prompt_encoder.mask(None, grid.shape[0])

    def features(
        self, images: torch.Tensor, where: Region, counts: list[int], *, mirrored: bool = False
    ) -> torch.Tensor:
        """`embed` of the crops of `images` (`mirrored`: left to right), `counts` of them from each."""
        parts = zip(images.split(1), where.centre.split(counts), where.side.split(counts), strict=True)
        cut = [
            crop(image.flip(-1) if mirrored else image, centre, side[:, None].expand(-1, 2), SIZE, SIZE)
            for image, centre, side in parts
            if len(side)
        ]
        pixels = torch.cat(cut) if len(cut) > 1 else cut[0]
        x = (pixels / 255 - self.mean) / self.std
        return torch.cat([self.embed(chunk) for chunk in x.split(CHUNK)])

    def decode(  # noqa: PLR0913 - one decoder pass: its inputs
        self,
        embeddings: torch.Tensor,
        where: Region,
        intrinsics: torch.Tensor,
        keypoints: torch.Tensor | None = None,
        previous: torch.Tensor | None = None,
        *,
        hand: bool = False,
        usable: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """One decoder pass: the final read-out (parameters, posed keypoints, camera) and `hand_box` `[P, 2, 4]`.

        Without `keypoints` the prompt is the reference's dummy (a single invalid point). `usable` `[P, K]`: a prompt
        that is False is as if it were not passed (needs `previous`).
        """
        p = embeddings.shape[0]
        if keypoints is None:
            keypoints = embeddings.new_zeros(p, 1, 3)
            keypoints[..., 2] = INVALID
        view, condition = rays(intrinsics, where)
        inputs = (embeddings, view, condition, keypoints, intrinsics.expand(p, 3, 3), *where)
        inputs += tuple(t for t in (previous, usable) if t is not None)
        if self.graphs is not None:
            out = self.graphs[hand].run(tuple(t.shape for t in inputs), *inputs)
            if out is not None:
                return out
        return (self._hand if hand else self._body)(*inputs)

    def _body(self, *inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        return self._pass(*inputs, hand=False)

    def _hand(self, *inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        return self._pass(*inputs, hand=True)

    def _pass(  # noqa: PLR0913, PLR0917 - `decode`'s tensors (the inputs of a CUDA graph)
        self,
        embeddings: torch.Tensor,
        view: torch.Tensor,
        condition: torch.Tensor,
        keypoints: torch.Tensor,
        intr: torch.Tensor,
        centre: torch.Tensor,
        side: torch.Tensor,
        affine: torch.Tensor,
        previous: torch.Tensor | None = None,
        usable: torch.Tensor | None = None,
        *,
        hand: bool,
    ) -> dict[str, torch.Tensor]:
        """`decode` past its host-side inputs: device work only, no host sync."""
        net = self.net
        rig = self.rigs[hand]
        head = net.pose_head(hand=hand)
        camera = net.camera_head(hand=hand)

        def predict(token: torch.Tensor) -> dict[str, torch.Tensor]:
            raw = head.proj(token) + net.table("init_pose", hand=hand)
            cam = camera.proj(token) + net.table("init_camera", hand=hand)
            parts = rig.split(raw)
            posed = rig.pose(parts)
            seen = body.project(
                posed["keypoints_3d"],
                cam,
                intr,
                centre,
                side,
                affine,
                factor=HAND_FACTOR if hand else 1.0,
                crop=SIZE,
            )
            return {**parts, **posed, **seen, "camera": cam}

        tokens, out = net.decode(embeddings, view, condition, keypoints, predict, previous, usable, hand=hand)
        out["hand_box"] = net.bbox_embed(tokens).sigmoid()
        return out

    def __call__(
        self,
        images: torch.Tensor,
        boxes: torch.Tensor,
        intrinsics: torch.Tensor | None = None,
        counts: list[int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Everything about the people in `boxes` `[P, 4]` of the images `[B, 3, H, W]` (RGB in `[0, 1]`).

        `counts`: the people of each image, in box order (default: one image). `intrinsics` `[3, 3]` or `[B, 3, 3]`
        float32 pixels are the cameras; `None`: the default one (module docstring).
        """
        people = boxes.shape[0]
        counts = counts or [people]
        height, width = images.shape[-2:]
        if intrinsics is None:
            focal = math.hypot(height, width)
            intrinsics = boxes.new_tensor(((focal, 0.0, width / 2), (0.0, focal, height / 2), (0.0, 0.0, 1.0)))
            flipped = intrinsics  # centred: its own mirror image
        else:
            if intrinsics.dim() == 3 and len(counts) > 1:  # noqa: PLR2004 - a camera per image: one per person
                intrinsics = torch.cat([k.expand(n, 3, 3) for k, n in zip(intrinsics, counts, strict=True)])
            flipped = mirrored_camera(intrinsics, width)
        intrinsics, flipped = intrinsics.expand(people, 3, 3), flipped.expand(people, 3, 3)
        where = region(boxes, BODY_PADDING)
        embeddings = self.features(images, where, counts)
        first = self.decode(embeddings, where, intrinsics)

        # the hand boxes of the first pass, as squares in the image
        found = first["hand_box"] * SIZE
        scale = where.affine[:, 0, 0, None, None]
        centre = (found[..., :2] - where.affine[:, None, :, 2]) / scale
        side = found[..., 2:].amax(-1, keepdim=True) / scale
        squares = torch.cat((centre - side / 2, centre + side / 2), -1)  # [P, left / right, 4]
        left, right = squares.unbind(1)
        mirrored = torch.stack((width - left[:, 2] - 1, left[:, 1], width - left[:, 0] - 1, left[:, 3]), 1)
        left_at, right_at = region(mirrored, HAND_PADDING), region(right, HAND_PADDING)
        sides = torch.stack((left_at.side, right_at.side), 1)
        accepted = sides > HAND_PIXELS
        wrists = first["keypoints_2d"][:, [LEFT_WRIST, RIGHT_WRIST]]
        hands = self._hands(images, counts, left_at, right_at, (flipped, intrinsics), self._rows(accepted))
        left_centre = torch.stack((width - left_at.centre[:, 0] - 1, left_at.centre[:, 1]), 1)
        wrist_before = self._local_wrists(first["body_pose"])
        if hands is not None:
            lhand, rhand = hands
            fused = self._fused_wrists(first["joint_rotations"], lhand, rhand)
            accepted &= body.angle_between(wrist_before, fused) < WRIST_ANGLE
            accepted &= torch.stack([h["keypoints_crop"].abs().amax((1, 2)) < CROP_EDGE for h in hands], 1)
            body_wrists = wrists
            wrists = torch.stack([h["keypoints_2d"][:, RIGHT_WRIST] for h in hands], 1)
            wrists[:, 0, 0] = width - wrists[:, 0, 0] - 1
            distance = (wrists - body_wrists).norm(dim=-1) / sides.flip(1)  # crossed, as the reference
            accepted &= distance < WRIST_DISTANCE

        out = self._prompted(embeddings, where, intrinsics, first, wrists, accepted, counts)
        if hands is not None:
            self._merge(out, *hands, wrist_before, accepted)

        final = self.rigs[False].pose(out, mesh=True)
        translation = out["translation"]
        points = final["keypoints_3d"] + translation[:, None]
        half = sides[..., None] / 2
        centres = torch.stack((left_centre, right_at.centre), 1)
        return {
            "keypoints": pixels(points, intrinsics),
            "keypoints_3d": final["keypoints_3d"],
            "vertices": final["vertices"],
            "translation": translation,
            "focal": out["focal"],
            "global_rot": out["global_rot"],
            "body_pose": out["body_pose"],
            "hand_pose": out["hand"],
            "scale_params": out["scale"],
            "shape_params": out["shape"],
            "expression_params": out["face"],
            "model_params": final["model_params"],
            "joint_coords": final["joint_coords"],
            "joint_rotations": final["joint_rotations"],
            "hand_boxes": torch.cat((centres - half, centres + half), -1),
            "hands_used": accepted,
        }

    @staticmethod
    def _rows(large: torch.Tensor) -> torch.Tensor:
        """The people whose hand crops are read: at least one is `large` `[P, left / right]` enough to be used."""
        return large.any(1).nonzero()[:, 0]

    def _hands(  # noqa: PLR0913, PLR0917 - the images and both sides' crops
        self,
        images: torch.Tensor,
        counts: list[int],
        left: Region,
        right: Region,
        cameras: tuple[torch.Tensor, torch.Tensor],
        rows: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None:
        """The hand decoder's left and right hands of the people `rows`, both sides as one batch (None: no rows).

        `left` is in the mirrored image, `cameras` `[P, 3, 3]` are the mirrored and the plain ones. The other people's
        rows are 0.
        Both hands of a person or none: `_merge` averages the shape and scale of the two.
        """
        n, people = rows.shape[0], left.side.shape[0]
        if n == 0:
            return None
        if n < people:
            left, right = (Region(*(t[rows] for t in at)) for at in (left, right))
            cameras = (cameras[0][rows], cameras[1][rows])
            if len(counts) == 1:
                counts = [n]
            else:
                read = set(rows.tolist())
                ends = itertools.accumulate(counts)
                counts = [len(read.intersection(range(e - c, e))) for c, e in zip(counts, ends, strict=True)]
        both = Region(*(torch.cat(pair) for pair in zip(left, right, strict=True)))
        found = (self.features(images, left, counts, mirrored=True), self.features(images, right, counts))
        out = self.decode(torch.cat(found), both, torch.cat(cameras), hand=True)
        if n < people:
            index = torch.cat((rows, rows + people))
            out = {k: v.new_zeros(2 * people, *v.shape[1:]).index_copy_(0, index, v) for k, v in out.items()}
        lhand, rhand = ({k: v[s] for k, v in out.items()} for s in (slice(people), slice(people, None)))
        self._unmirror(lhand)
        return lhand, rhand

    def _unmirror(self, hand: dict[str, torch.Tensor]) -> None:
        """Turn the right-hand prediction of a mirrored crop into the left hand's parameters, in place."""
        head = self.head
        scale = hand["scale"].clone()
        scale[:, LEFT_SCALE] = (
            head.scale_mean[RIGHT_SCALE]
            + head.scale_comps[RIGHT_SCALE, RIGHT_SCALE] * scale[:, RIGHT_SCALE]
            - head.scale_mean[LEFT_SCALE]
        ) / head.scale_comps[LEFT_SCALE, LEFT_SCALE]
        hand["scale"] = scale
        rotations = hand["joint_rotations"].clone()
        left, right = HAND_WRISTS
        rotations[:, left] = rotations[:, right]
        rotations[:, left, 1:] *= -1
        hand["joint_rotations"] = rotations
        pose = hand["hand"].clone()
        pose[:, :HAND_CONT] = pose[:, HAND_CONT:]
        hand["hand"] = pose

    @staticmethod
    def _local_wrists(body_pose: torch.Tensor) -> torch.Tensor:
        """The wrists' local rotations `[P, left / right, 3, 3]` of body pose parameters."""
        return body.matrix_xzy(body_pose[:, list(WRIST_PARAMS)].reshape(-1, 2, 3))

    def _fused_wrists(
        self, joint_rotations: torch.Tensor, lhand: dict[str, torch.Tensor], rhand: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """The local wrist rotations that give the body's forearms the hand decoder's global wrist rotations."""
        zero = joint_rotations[:, list(LOWARMS)] @ self.head.joint_rotation[list(TWISTS)]
        left, right = HAND_WRISTS
        wanted = torch.stack((lhand["joint_rotations"][:, left], rhand["joint_rotations"][:, right]), 1)
        return zero.transpose(-1, -2) @ wanted

    def _prompted(  # noqa: PLR0913, PLR0917 - what the first pass and the hands found
        self,
        embeddings: torch.Tensor,
        where: Region,
        intrinsics: torch.Tensor,
        first: dict[str, torch.Tensor],
        wrists: torch.Tensor,
        accepted: torch.Tensor,
        counts: list[int],
    ) -> dict[str, torch.Tensor]:
        """The body decoder again, prompted with the accepted hands' wrists and elbows (right, left, right, left).

        As the reference: the people of an image keep four prompts each, unusable ones become the dummy; a person alone
        in an image has only the usable ones, and without any keeps the first pass.
        """
        elbows = first["keypoints_2d"][:, list(ELBOWS)]
        points = torch.stack((wrists[:, 1], wrists[:, 0], elbows[:, 1], elbows[:, 0]), 1)  # [P, 4, 2]
        points = torch.cat((points, torch.ones_like(points[..., :1])), -1) @ where.affine.transpose(1, 2)
        points = points / SIZE - 0.5
        labels = points.new_tensor((RIGHT_WRIST, LEFT_WRIST, ELBOWS[1], ELBOWS[0]))
        use = accepted[:, [1, 0, 1, 0]]
        inside = points.abs() < CROP_EDGE
        prompt = torch.cat(((points + 0.5).clamp(0, 1), labels.expand(points.shape[0], 4)[..., None]), -1)
        previous = torch.cat([first[k] for k in ("pose_raw", "shape", "scale", "hand", "face", "camera")], 1)
        if points.shape[0] > 1:
            dummy = prompt.new_tensor((0.0, 0.0, INVALID))
            valid = (points.abs() <= CROP_EDGE).all(-1) & use
            prompt = torch.where(valid[..., None], prompt, dummy)
            if 1 in counts:  # people alone in their image: their unusable prompts are hidden from the other tokens
                alone = torch.tensor([n == 1 for n in counts for _ in range(n)], device=points.device)
                usable = (inside.all(-1) & use) | ~alone[:, None]
                out = self.decode(embeddings, where, intrinsics, prompt, previous, usable=usable)
                keep = usable.any(1)
                return {k: torch.where(keep.view(-1, *[1] * (v.dim() - 1)), v, first[k]) for k, v in out.items()}
        else:
            prompt = prompt[:, inside.all(-1)[0] & use[0]]
            if not prompt.shape[1]:
                return first
        return self.decode(embeddings, where, intrinsics, prompt, previous)

    def _merge(
        self,
        out: dict[str, torch.Tensor],
        lhand: dict[str, torch.Tensor],
        rhand: dict[str, torch.Tensor],
        wrist_before: torch.Tensor,
        accepted: torch.Tensor,
    ) -> None:
        """Put the accepted hands into the body's parameters (in place) and re-solve the wrists."""
        half = HAND_CONT
        hands = torch.cat((lhand["hand"][:, :half], rhand["hand"][:, half:]), 1)
        scale = out["scale"].clone()
        scale[:, LEFT_SCALE] = lhand["scale"][:, LEFT_SCALE]
        scale[:, RIGHT_SCALE] = rhand["scale"][:, RIGHT_SCALE]
        shape = out["shape"].clone()
        shape[:, HAND_SHAPE:] = (lhand["shape"][:, HAND_SHAPE:] + rhand["shape"][:, HAND_SHAPE:]) / 2
        scale[:, SHARED_SCALE:] = (lhand["scale"][:, SHARED_SCALE:] + rhand["scale"][:, SHARED_SCALE:]) / 2
        posed = self.rigs[False].pose({**out, "hand": hands, "scale": scale, "shape": shape})
        wrist = self._fused_wrists(posed["joint_rotations"], lhand, rhand)
        angles = body.fix_wrist(body.angles_xzy(wrist))
        valid = (body.angle_between(wrist_before, wrist) < WRIST_ANGLE) & accepted  # [P, left / right]

        pose = out["body_pose"].clone()
        index = list(WRIST_PARAMS)
        pose[:, index] = torch.where(valid[..., None], angles, pose[:, index].reshape(-1, 2, 3)).reshape(-1, 6)
        both = out["hand"].reshape(-1, 2, half)
        merged = torch.where(valid[..., None], hands.reshape(-1, 2, half), both).reshape(-1, 2 * half)
        new_scale = out["scale"].clone()
        for side, i in enumerate((LEFT_SCALE, RIGHT_SCALE)):
            new_scale[:, i] = torch.where(valid[:, side], scale[:, i], new_scale[:, i])
        count = valid.sum(1, keepdim=True)
        new_shape = out["shape"].clone()
        for target, key, start in ((new_scale, "scale", SHARED_SCALE), (new_shape, "shape", HAND_SHAPE)):
            mixed = lhand[key][:, start:] * valid[:, :1] + rhand[key][:, start:] * valid[:, 1:]
            target[:, start:] = torch.where(count > 0, mixed / (count + 1e-8), target[:, start:])
        out.update(body_pose=pose, hand=merged, scale=new_scale, shape=new_shape)
