"""The SOMA body model's assets in NumPy: the template rig (mid level of detail), the identity PCA and the twist table.

Adapted from `py-soma-x` 0.3.3 (`NVlabs/SOMA-X`, Apache-2.0, NVIDIA CORPORATION & AFFILIATES): `body/soma.py`,
`body/identity_model.py`, `procedural_transforms.py` and `geometry/rig_utils.py`. Changed: NumPy; only the "soma"
identity model, the mid level of detail, reference pose 0.2.0 and the `legacy_pose021` twist reference (Body Pose's);
the template rig's ASCII USD file is read here, without `usd-core`.

The assets are those of `nvidia/SOMA-X` v0.3.3: `SOMA_neutral.npz`, `SOMA_template_rig.usda` and
`SOMA_procedural_transforms.json`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np

REFERENCE_POSE = "0.2.0"  # fixed: the pose Body Pose's rotations are relative to
CM = np.float32(0.01)  # fixed: the assets are in centimetres; the model works in metres
_MESH = "c_skin_mid"
_FEET = ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")
_SCALED = tuple(f"{s}{n}" for s in ("Left", "Right") for n in ("Arm", "ForeArm", "Hand", "Shin"))
_FINGERS = tuple(f"{s}Hand{n}" for s in ("Left", "Right") for n in ("Thumb", "Index", "Middle", "Ring", "Pinky"))
_BONE_SCALES = 56  # fixed: the checkpoint's body and finger scales; the four feet scales are 1
_FLAT = 1e-8  # fixed: a shorter projection does not orient a twist segment


class Twist(NamedTuple):
    """The 32 twist joints: where each hangs and how its angle comes from the public joints' world rotations."""

    joints: np.ndarray  # [32] target joint
    parents: np.ndarray  # [32] its target parent
    matrix: np.ndarray  # [32, 78] angle = matrix @ per-joint twist
    signs: np.ndarray  # [32]
    start: np.ndarray  # [8] public joint where each segment starts
    end: np.ndarray  # [8]
    parent: np.ndarray  # [8]
    reverse: np.ndarray  # [8] bool
    bind: np.ndarray  # [78, 4] quaternions x, y, z, w
    align: np.ndarray  # [8, 4]


class Rig(NamedTuple):
    """The template rig: 110 joints, of which 78 are public (the others are twist joints). World matrices in cm."""

    parents: np.ndarray  # [110]; the root is its own parent
    public: np.ndarray  # [78] target index of each public joint
    public_parents: np.ndarray  # [78] public index
    to_public: np.ndarray  # [110] the public joint each joint's weights fold onto
    bind_world: np.ndarray  # [110, 4, 4]
    bind_local: np.ndarray  # [110, 4, 4]
    weights: np.ndarray  # [V, 110]
    public_weights: np.ndarray  # [V, 78]
    shape: np.ndarray  # [V, 3] the template mesh, cm
    faces: np.ndarray  # [F, 3]
    orient: np.ndarray  # [78, 3, 3] the reference pose's world rotations
    scale_joints: np.ndarray  # [60] public joint of each bone scale
    positions: np.ndarray  # [110, 110] the joint positions from the public joints' positions
    excluded: np.ndarray  # vertices the skeleton fit ignores (mouth bag, eye bags)
    mean: np.ndarray  # [V, 3] identity mean, cm
    basis: np.ndarray  # [128, 3V] identity directions, scaled by the standard deviations
    twist: Twist


def _usd_block(text: str, name: str) -> str:
    """The lines of `def <type> "<name>"` up to the next `def`."""
    found = re.search(rf'^\s*def \w+ "{re.escape(name)}"', text, re.MULTILINE)
    if not found:
        msg = f"the SOMA template rig has no prim {name!r}"
        raise ValueError(msg)
    end = re.compile(r'^\s*def \w+ "', re.MULTILINE).search(text, found.end())
    return text[found.end() : end.start() if end else len(text)]


def _usd_value(block: str, name: str) -> str:
    found = re.search(rf"^[^\n=]*\s{re.escape(name)} = (\[[^\n]*\])", block, re.MULTILINE)
    if not found:
        msg = f"the SOMA template rig has no attribute {name!r}"
        raise ValueError(msg)
    value = found.group(1)
    return value[: value.rindex("]") + 1]


def _numbers(block: str, name: str, dtype: type) -> np.ndarray:
    return np.array(_usd_value(block, name)[1:-1].translate(str.maketrans("", "", "()")).split(","), dtype)


def _tokens(block: str, name: str) -> list[str]:
    return re.findall(r'"([^"]*)"', _usd_value(block, name))


class Template(NamedTuple):
    """The template rig's USD file. Matrices `[J, 4, 4]` for column vectors, in cm."""

    names: list[str]
    parents: np.ndarray  # the root is its own parent
    bind_world: np.ndarray
    rest_local: np.ndarray  # the T pose
    shape: np.ndarray  # [V, 3]
    weights: np.ndarray  # [V, J]


def read_template(text: str) -> Template:
    """The skeleton and the mid mesh of the template rig's ASCII USD (float32)."""
    skeleton, mesh = _usd_block(text, "Root"), _usd_block(text, _MESH)
    paths = _tokens(skeleton, "joints")
    index = {p: i for i, p in enumerate(paths)}
    parents = np.array([index.get(p.rpartition("/")[0], 0) for p in paths])
    bind, rest = (
        _numbers(skeleton, name, np.float32).reshape(len(paths), 4, 4).swapaxes(1, 2)
        for name in ("bindTransforms", "restTransforms")
    )
    shape = _numbers(mesh, "points", np.float32).reshape(-1, 3)
    joints = _numbers(mesh, "primvars:skel:jointIndices", np.int64).reshape(len(shape), -1)
    values = _numbers(mesh, "primvars:skel:jointWeights", np.float32).reshape(len(shape), -1)
    mapped = np.array([index[p] for p in _tokens(mesh, "skel:joints")])[joints]
    weights = np.zeros((len(shape), len(paths)), np.float32)
    rows = np.broadcast_to(np.arange(len(shape))[:, None], mapped.shape)
    keep = values > 0
    np.add.at(weights, (rows[keep], mapped[keep]), values[keep])
    names = [p.rpartition("/")[2] for p in paths]
    return Template(names, parents, bind, rest, shape, weights)


def inverse(t: np.ndarray) -> np.ndarray:
    """The inverse of rigid transforms `[..., 4, 4]`."""
    out = np.zeros_like(t)
    r = np.swapaxes(t[..., :3, :3], -1, -2)
    out[..., :3, :3] = r
    out[..., :3, 3] = -(r @ t[..., :3, 3:])[..., 0]
    out[..., 3, 3] = 1
    return out


def to_local(world: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """World transforms `[..., J, 4, 4]` -> relative to the parent; a joint that is its own parent keeps its world."""
    out = inverse(world)[..., parents, :, :] @ world
    own = parents == np.arange(len(parents))
    out[..., own, :, :] = world[..., own, :, :]
    return out


def quaternion(r: np.ndarray) -> np.ndarray:
    """Rotations `[..., 3, 3]` -> unit quaternions x, y, z, w with w >= 0, from the largest component."""
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = (r[..., i, j] for i in range(3) for j in range(3))
    squared = np.stack((1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22, 1 + m00 + m11 + m22), -1)
    xx, yy, zz, ww = (squared[..., i] for i in range(4))
    xy, xz, yz = m01 + m10, m02 + m20, m12 + m21
    xw, yw, zw = m21 - m12, m02 - m20, m10 - m01
    rows = ((xx, xy, xz, xw), (xy, yy, yz, yw), (xz, yz, zz, zw), (xw, yw, zw, ww))
    candidates = np.stack([np.stack(row, -1) for row in rows], -2)
    best = squared.argmax(-1)[..., None, None]
    return standard(np.take_along_axis(candidates, best, -2)[..., 0, :])


def standard(q: np.ndarray) -> np.ndarray:
    """Normalise quaternions and make w >= 0."""
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    return np.where(q[..., 3:] < 0, -q, q)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def segment_frames(bind: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Quaternions `[S, 4]` of each segment's frame: x along the bone, y from the start joint's y axis."""
    out = np.zeros((len(start), 3, 3), bind.dtype)
    for k, (s, e) in enumerate(zip(start, end, strict=True)):
        r = bind[s, :3, :3]
        span = _unit(bind[e, :3, 3] - bind[s, :3, 3])
        x = span if r[:, 0] @ span >= 0 else -span
        for axis in (r[:, 1], r[:, 2], np.array((0, 1, 0)), np.array((0, 0, 1))):
            y = axis - (axis @ x) * x
            if np.linalg.norm(y) > _FLAT:
                break
        y = _unit(y)
        z = _unit(np.cross(x, y))
        out[k] = np.stack((x, _unit(np.cross(z, x)), z), 1)
    return quaternion(out)


def _nearest_public(parents: np.ndarray, public: dict[int, int], joint: int) -> int:
    while joint not in public and parents[joint] != joint:
        joint = int(parents[joint])
    return public.get(joint, 0)


def _t_pose(mesh: Template) -> np.ndarray:
    """The T pose's world transforms from the template's rest transforms."""
    out = mesh.rest_local.copy()
    for j, p in enumerate(mesh.parents):
        if p != j:
            out[j] = out[p] @ mesh.rest_local[j]
    return out


def _twist(definition: dict, mesh: Template, public_names: list[str], public_parents: np.ndarray) -> Twist:
    names, parents = mesh.names, mesh.parents
    target = {n: i for i, n in enumerate(names)}
    source = {n: i for i, n in enumerate(public_names)}
    segments = definition["segments"]
    twist = [j for s in segments for j in s["twist_joints"]]
    row = {n: i for i, n in enumerate(twist)}
    matrix = np.zeros((len(twist), len(public_names)), np.float32)
    for e in definition["parameter_matrices"]["rotation"]["entries"]:
        matrix[row[e["row"]], source[e["column"]]] += e["value"]
    if definition["rotation_extraction"] != "aligned_x_swing_twist" or any(s["source_axis"] != "x" for s in segments):
        msg = "only the x-axis aligned swing-twist extraction of SOMA-X v0.3.3 is implemented"
        raise ValueError(msg)
    start, end = (np.array([source[s[k]] for s in segments]) for k in ("start_joint", "end_joint"))
    parent = np.array(
        [
            source[s["parent_joint"]] if s.get("parent_joint") else public_parents[j]
            for s, j in zip(segments, start, strict=True)
        ]
    )
    joints = np.array([target[n] for n in twist])
    # `legacy_pose021`: the extraction's reference is the T pose, not the bind pose
    reference = _t_pose(mesh)[[target[n] for n in public_names]]
    return Twist(
        joints=joints,
        parents=parents[joints],
        matrix=matrix,
        signs=np.array([s["source_sign"] for s in segments for _ in s["twist_joints"]], np.float32),
        start=start,
        end=end,
        parent=parent,
        reverse=np.array([s["reverse"] for s in segments]),
        bind=quaternion(reference[:, :3, :3]),
        align=segment_frames(reference, start, end),
    )


def _positions(definition: dict, names: list[str]) -> np.ndarray:
    target = {n: i for i, n in enumerate(names)}
    matrix = np.eye(len(names), dtype=np.float32)
    entries = definition["parameter_matrices"]["translation"]["entries"]
    for name in {e["row"] for e in entries}:
        matrix[target[name]] = 0
    for e in entries:
        matrix[target[e["row"]], target[e["column"]]] += e["value"]
    return matrix


def build(neutral: dict[str, np.ndarray], template: str, definition: dict) -> Rig:
    """The rig from `SOMA_neutral.npz`'s arrays, the template rig's text and the twist definition."""
    mesh = read_template(template)
    names, parents, bind, weights = mesh.names, mesh.parents, mesh.bind_world, mesh.weights
    public_names = list(definition["public_rig_derivation"]["main_joint_names"])
    target = {n: i for i, n in enumerate(names)}
    public = np.array([target[n] for n in public_names])
    index = {int(t): i for i, t in enumerate(public)}
    to_public = np.array([_nearest_public(parents, index, j) for j in range(len(names))])
    public_parents = np.array(
        [0 if parents[t] == t else _nearest_public(parents, index, int(parents[t])) for t in public]
    )
    public_weights = np.zeros((len(weights), len(public)), np.float32)
    for j, p in enumerate(to_public):
        public_weights[:, p] += weights[:, j]
    order = {str(n): i for i, n in enumerate(neutral[f"t_pose_world__v{REFERENCE_POSE}__joint_names"])}
    orient = neutral[f"t_pose_world__v{REFERENCE_POSE}"][[order[n] for n in public_names]][:, :3, :3]
    scaled = [i for i, n in enumerate(public_names) if n in _SCALED or n.startswith(_FINGERS)]
    if len(scaled) != _BONE_SCALES:
        msg = f"expected {_BONE_SCALES} scaled bones in the SOMA rig, got {len(scaled)}"
        raise ValueError(msg)
    basis = neutral["shapedirs"].reshape(len(neutral["shapedirs"]), -1).astype(np.float32)
    return Rig(
        parents=parents,
        public=public,
        public_parents=public_parents,
        to_public=to_public,
        bind_world=bind,
        bind_local=to_local(bind, parents),
        weights=weights,
        public_weights=public_weights,
        shape=mesh.shape,
        faces=np.asarray(neutral["triangles"]),
        orient=np.ascontiguousarray(orient, np.float32),
        scale_joints=np.array(scaled + [public_names.index(n) for n in _FEET]),
        positions=_positions(definition, names),
        excluded=np.concatenate((neutral["segment_eye_bags"], neutral["segment_mouth_bag"])).astype(np.int64),
        mean=neutral["mean"].reshape(-1, 3).astype(np.float32),
        basis=basis * np.sqrt(neutral["eigenvalues"].astype(np.float32))[:, None],
        twist=_twist(definition, mesh, public_names, public_parents),
    )


def load(folder: str | Path) -> Rig:
    """The rig from a folder holding the three `nvidia/SOMA-X` files."""
    folder = Path(folder)
    with np.load(folder / "SOMA_neutral.npz", allow_pickle=False) as data:
        neutral = {k: data[k] for k in data.files}
    template = (folder / "SOMA_template_rig.usda").read_text(encoding="utf-8")
    definition = json.loads((folder / "SOMA_procedural_transforms.json").read_text(encoding="utf-8"))
    return build(neutral, template, definition)
