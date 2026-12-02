"""SAM 3D Body's "full" inference of the people of one image, after Meta's `run_inference`.

1. The body decoder on every person crop (box x 1.25, square, 512 px); it also finds the two hands.
2. The hand decoder on the two hand crops of every person (box x 0.9; the left hand mirrored, so both are right hands).
3. A hand result is used if its wrist rotation agrees with the body's, the crop is large enough, all its keypoints lie
   inside the crop and its wrist lands near the body's wrist.
4. The body decoder runs again, prompted with the wrists of the accepted hand results and the elbows.
5. The hand pose, hand scales and shape of the accepted hands replace the body's, the wrists are re-solved against
   the new forearms, and the body model is posed once more.

The camera is a pinhole with focal length `sqrt(H^2 + W^2)` pixels and the principal point in the image centre (the
reference's default without a field-of-view estimator). The reference's wrist distance of one hand is divided by the
other hand's crop size; that is reproduced here.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F

from fastforks._core.preprocess import IMAGENET_MEAN, IMAGENET_STD
from fastforks.shared.topdown import crop

from . import body
from .net import CROP_EDGE, GRID, INVALID

if TYPE_CHECKING:
    from collections.abc import Callable

    from .mhr import MHR
    from .net import SAM3DBody

SIZE = 512  # fixed: the crops the network was trained on
BODY_PADDING, HAND_PADDING = 1.25, 0.9  # fixed: crop side per box side (reference)
ASPECT = 0.75  # fixed: boxes are widened to this width / height before they are squared (reference)
HAND_FACTOR = 10.0  # fixed: camera scale factor of the hand branch (model_config.yaml)
WRIST_ANGLE = 1.4  # fixed: largest wrist rotation between body and hand decoder, radians (reference)
HAND_PIXELS = 64.0  # fixed: smallest hand crop, image pixels (reference)
WRIST_DISTANCE = 0.25  # fixed: largest wrist distance between body and hand decoder, per crop size (reference)
CHUNK = 8  # fixed: people per backbone call (memory bound)
_ELBOWS = (7, 8)  # fixed: MHR70 left, right elbow
_RIGHT_WRIST, _LEFT_WRIST = 41, 62  # fixed: MHR70
_LOWARMS, _TWISTS = (76, 40), (77, 41)  # fixed: MHR joints left, right: forearm, wrist twist
_HAND_WRISTS = (78, 42)  # fixed: MHR wrist joints left, right
_WRIST_PARAMS = (41, 43, 42, 31, 33, 32)  # fixed: body pose entries of the left, right wrist (x, z, y)
_RIGHT_SCALE, _LEFT_SCALE, _SHARED_SCALE, _HAND_SHAPE = 8, 9, 18, 40  # fixed: MHR scale / shape components


class Region(NamedTuple):
    """Square crops of an image."""

    centre: torch.Tensor  # [P, 2]
    side: torch.Tensor  # [P]
    affine: torch.Tensor  # [P, 2, 3]: image -> crop pixels


def region(boxes: torch.Tensor, padding: float) -> Region:
    """The crops of `x0, y0, x1, y1` boxes `[P, 4]`."""
    centre = (boxes[:, :2] + boxes[:, 2:]) * 0.5
    w, h = ((boxes[:, 2:] - boxes[:, :2]) * padding).unbind(1)
    side = torch.maximum(h, w / ASPECT)  # widened / heightened to 3 : 4, then squared on the longer side
    s = SIZE / side
    affine = boxes.new_zeros(boxes.shape[0], 2, 3)
    affine[:, 0, 0] = affine[:, 1, 1] = s
    affine[:, :, 2] = SIZE / 2 - s[:, None] * centre
    return Region(centre, side, affine)


def rays(intrinsics: torch.Tensor, where: Region) -> tuple[torch.Tensor, torch.Tensor]:
    """(viewing rays `[P, 2, 32, 32]` at the feature cells, the box condition `[P, 3]`) of crops."""
    ramp = torch.arange(SIZE, dtype=torch.float32).view(1, 1, 1, SIZE)
    cells = F.interpolate(ramp, size=(1, GRID), mode="bilinear", antialias=True, align_corners=False)
    cells = cells.view(1, GRID).to(where.affine.device)
    out = []
    for axis in (0, 1):
        pixel = (cells - where.affine[:, axis, 2:]) / where.affine[:, axis, axis, None]
        out.append((pixel - intrinsics[axis, 2]) / intrinsics[axis, axis])
    p = where.side.shape[0]
    x = out[0][:, None, :].expand(p, GRID, GRID)
    y = out[1][:, :, None].expand(p, GRID, GRID)
    offset = where.centre - intrinsics[:2, 2]
    condition = torch.cat((offset, where.side[:, None]), 1) / intrinsics[0, 0]
    return torch.stack((x, y), 1), condition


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

    def features(self, image: torch.Tensor, where: Region) -> torch.Tensor:
        """Backbone features plus the "no mask" embedding `[P, 1280, 32, 32]` of the crops of `image`."""
        pixels = crop(image, where.centre, where.side[:, None].expand(-1, 2), SIZE, SIZE)
        x = (pixels / 255 - self.mean) / self.std
        out = [self.backbone(chunk.to(self.dtype))[:, 5:].float() for chunk in x.split(CHUNK)]
        tokens = torch.cat(out)
        grid = tokens.transpose(1, 2).reshape(tokens.shape[0], -1, GRID, GRID)
        return grid + self.net.prompt_encoder.mask(None, grid.shape[0])

    def decode(  # noqa: PLR0913 - one decoder pass: its inputs
        self,
        embeddings: torch.Tensor,
        where: Region,
        intrinsics: torch.Tensor,
        keypoints: torch.Tensor | None = None,
        previous: torch.Tensor | None = None,
        *,
        hand: bool = False,
    ) -> dict[str, torch.Tensor]:
        """One decoder pass: the final read-out (parameters, posed keypoints, camera) and `hand_box` `[P, 2, 4]`.

        Without `keypoints` the prompt is the reference's dummy (a single invalid point).
        """
        net = self.net
        rig = self.rigs[hand]
        p = embeddings.shape[0]
        if keypoints is None:
            keypoints = embeddings.new_zeros(p, 1, 3)
            keypoints[..., 2] = INVALID
        view, condition = rays(intrinsics, where)
        intr = intrinsics.expand(p, 3, 3)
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
                where.centre,
                where.side,
                where.affine,
                factor=HAND_FACTOR if hand else 1.0,
                crop=SIZE,
            )
            return {**parts, **posed, **seen, "camera": cam}

        tokens, out = net.decode(embeddings, view, condition, keypoints, predict, previous, hand=hand)
        out["hand_box"] = net.bbox_embed(tokens).sigmoid()
        return out

    def __call__(self, image: torch.Tensor, boxes: torch.Tensor) -> dict[str, torch.Tensor]:
        """Everything about the people in `boxes` `[P, 4]` of one image `[1, 3, H, W]` (RGB in `[0, 1]`)."""
        height, width = image.shape[-2:]
        focal = math.hypot(height, width)
        intrinsics = boxes.new_tensor(((focal, 0.0, width / 2), (0.0, focal, height / 2), (0.0, 0.0, 1.0)))
        where = region(boxes, BODY_PADDING)
        embeddings = self.features(image, where)
        first = self.decode(embeddings, where, intrinsics)

        # the hand boxes of the first pass, as squares in the image
        found = first["hand_box"] * SIZE
        scale = where.affine[:, 0, 0, None, None]
        centre = (found[..., :2] - where.affine[:, None, :, 2]) / scale
        side = found[..., 2:].amax(-1, keepdim=True) / scale
        squares = torch.cat((centre - side / 2, centre + side / 2), -1)  # [P, left / right, 4]
        left, right = squares.unbind(1)
        mirrored = torch.stack((width - left[:, 2] - 1, left[:, 1], width - left[:, 0] - 1, left[:, 3]), 1)
        hands = []
        for picture, box in ((image.flip(-1), mirrored), (image, right)):
            at = region(box, HAND_PADDING)
            out = self.decode(self.features(picture, at), at, intrinsics, hand=True)
            hands.append((at, out))
        (left_at, lhand), (right_at, rhand) = hands
        self._unmirror(lhand)
        left_centre = torch.stack((width - left_at.centre[:, 0] - 1, left_at.centre[:, 1]), 1)
        left_at = left_at._replace(centre=left_centre)

        wrist_before = self._local_wrists(first["body_pose"])
        accepted = (
            body.angle_between(wrist_before, self._fused_wrists(first["joint_rotations"], lhand, rhand)) < WRIST_ANGLE
        )
        accepted &= torch.stack((left_at.side, right_at.side), 1) > HAND_PIXELS
        accepted &= torch.stack([h["keypoints_crop"].abs().amax((1, 2)) < CROP_EDGE for h in (lhand, rhand)], 1)
        wrists = torch.stack((lhand["keypoints_2d"][:, _RIGHT_WRIST], rhand["keypoints_2d"][:, _RIGHT_WRIST]), 1)
        wrists[:, 0, 0] = width - wrists[:, 0, 0] - 1
        body_wrists = first["keypoints_2d"][:, [_LEFT_WRIST, _RIGHT_WRIST]]
        distance = (wrists - body_wrists).norm(dim=-1)
        distance /= torch.stack((right_at.side, left_at.side), 1)  # crossed, as the reference
        accepted &= distance < WRIST_DISTANCE

        out = self._prompted(embeddings, where, intrinsics, first, wrists, accepted)
        self._merge(out, lhand, rhand, wrist_before, accepted)

        final = self.rigs[False].pose(out, mesh=True)
        translation = out["translation"]
        points = final["keypoints_3d"] + translation[:, None]
        pixels = points[..., :2] * focal + points[..., 2:] * points.new_tensor((width / 2, height / 2))
        sides = torch.stack((left_at.side, right_at.side), 1)[..., None]
        centres = torch.stack((left_at.centre, right_at.centre), 1)
        return {
            "keypoints": pixels / points[..., 2:],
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
            "hand_boxes": torch.cat((centres - sides / 2, centres + sides / 2), -1),
            "hands_used": accepted,
        }

    def _unmirror(self, hand: dict[str, torch.Tensor]) -> None:
        """Turn the right-hand prediction of a mirrored crop into the left hand's parameters, in place."""
        head = self.head
        scale = hand["scale"].clone()
        scale[:, _LEFT_SCALE] = (
            head.scale_mean[_RIGHT_SCALE]
            + head.scale_comps[_RIGHT_SCALE, _RIGHT_SCALE] * scale[:, _RIGHT_SCALE]
            - head.scale_mean[_LEFT_SCALE]
        ) / head.scale_comps[_LEFT_SCALE, _LEFT_SCALE]
        hand["scale"] = scale
        rotations = hand["joint_rotations"].clone()
        left, right = _HAND_WRISTS
        rotations[:, left] = rotations[:, right]
        rotations[:, left, 1:] *= -1
        hand["joint_rotations"] = rotations
        pose = hand["hand"].clone()
        pose[:, : body.HAND_CONT] = pose[:, body.HAND_CONT :]
        hand["hand"] = pose

    @staticmethod
    def _local_wrists(body_pose: torch.Tensor) -> torch.Tensor:
        """The wrists' local rotations `[P, left / right, 3, 3]` of body pose parameters."""
        return body.matrix_xzy(body_pose[:, list(_WRIST_PARAMS)].reshape(-1, 2, 3))

    def _fused_wrists(
        self, joint_rotations: torch.Tensor, lhand: dict[str, torch.Tensor], rhand: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """The local wrist rotations that give the body's forearms the hand decoder's global wrist rotations."""
        zero = joint_rotations[:, list(_LOWARMS)] @ self.head.joint_rotation[list(_TWISTS)]
        left, right = _HAND_WRISTS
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
    ) -> dict[str, torch.Tensor]:
        """The body decoder again, prompted with the accepted hands' wrists and elbows (right, left, right, left)."""
        elbows = first["keypoints_2d"][:, list(_ELBOWS)]
        points = torch.stack((wrists[:, 1], wrists[:, 0], elbows[:, 1], elbows[:, 0]), 1)  # [P, 4, 2]
        points = torch.cat((points, torch.ones_like(points[..., :1])), -1) @ where.affine.transpose(1, 2)
        points = points / SIZE - 0.5
        labels = points.new_tensor((_RIGHT_WRIST, _LEFT_WRIST, _ELBOWS[1], _ELBOWS[0]))
        use = accepted[:, [1, 0, 1, 0]]
        inside = points.abs() < CROP_EDGE
        prompt = torch.cat(((points + 0.5).clamp(0, 1), labels.expand(points.shape[0], 4)[..., None]), -1)
        if points.shape[0] > 1:  # a batch keeps four prompts a person; unusable ones become the dummy
            dummy = prompt.new_tensor((0.0, 0.0, INVALID))
            valid = (points.abs() <= CROP_EDGE).all(-1) & use
            prompt = torch.where(valid[..., None], prompt, dummy)
        else:
            prompt = prompt[:, inside.all(-1)[0] & use[0]]
            if not prompt.shape[1]:
                return first
        previous = torch.cat([first[k] for k in ("pose_raw", "shape", "scale", "hand", "face", "camera")], 1)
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
        half = body.HAND_CONT
        hands = torch.cat((lhand["hand"][:, :half], rhand["hand"][:, half:]), 1)
        scale = out["scale"].clone()
        scale[:, _LEFT_SCALE] = lhand["scale"][:, _LEFT_SCALE]
        scale[:, _RIGHT_SCALE] = rhand["scale"][:, _RIGHT_SCALE]
        shape = out["shape"].clone()
        shape[:, _HAND_SHAPE:] = (lhand["shape"][:, _HAND_SHAPE:] + rhand["shape"][:, _HAND_SHAPE:]) / 2
        scale[:, _SHARED_SCALE:] = (lhand["scale"][:, _SHARED_SCALE:] + rhand["scale"][:, _SHARED_SCALE:]) / 2
        posed = self.rigs[False].pose({**out, "hand": hands, "scale": scale, "shape": shape})
        wrist = self._fused_wrists(posed["joint_rotations"], lhand, rhand)
        angles = body.fix_wrist(body.angles_xzy(wrist))
        valid = (body.angle_between(wrist_before, wrist) < WRIST_ANGLE) & accepted  # [P, left / right]

        pose = out["body_pose"].clone()
        index = list(_WRIST_PARAMS)
        pose[:, index] = torch.where(valid[..., None], angles, pose[:, index].reshape(-1, 2, 3)).reshape(-1, 6)
        both = out["hand"].reshape(-1, 2, half)
        merged = torch.where(valid[..., None], hands.reshape(-1, 2, half), both).reshape(-1, 2 * half)
        new_scale = out["scale"].clone()
        for side, i in enumerate((_LEFT_SCALE, _RIGHT_SCALE)):
            new_scale[:, i] = torch.where(valid[:, side], scale[:, i], new_scale[:, i])
        count = valid.sum(1, keepdim=True)
        new_shape = out["shape"].clone()
        for target, key, start in ((new_scale, "scale", _SHARED_SCALE), (new_shape, "shape", _HAND_SHAPE)):
            mixed = lhand[key][:, start:] * valid[:, :1] + rhand[key][:, start:] * valid[:, 1:]
            target[:, start:] = torch.where(count > 0, mixed / (count + 1e-8), target[:, start:])
        out.update(body_pose=pose, hand=merged, scale=new_scale, shape=new_shape)
