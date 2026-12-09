"""The MHR body model with its skeleton and skinning in `kernels.mhr_rig` (CUDA)."""

from __future__ import annotations

import torch

from fastforks._core.kernels import linear
from fastforks.kernels import mhr_rig

from .mhr import MHR

_MAX_JOINTS = 160  # fixed: the kernel's per-thread float64 state table (mhr_rig.cu)


class FastMHR(MHR):
    """`MHR` with `skeleton` (float64, no host round trip) and `skin` (CSR gather) as kernels.

    `skeleton` also leaves the skin matrices `state * inverse_bind` (`[B, J, 3 x 4]`) for `skin`.
    """

    def __init__(self, sd: dict[str, torch.Tensor], device: torch.device) -> None:
        """Upload the skeleton tables (float64) and build the per-vertex skin lists."""
        super().__init__(sd, device)
        self.lib = mhr_rig.load(device)
        parents = sd["character_torch.skeleton.joint_parents"].tolist()
        if len(parents) > _MAX_JOINTS:
            msg = f"the rig kernel supports {_MAX_JOINTS} joints, got {len(parents)}"
            raise ValueError(msg)
        depth = [0] * len(parents)
        for d, (joints, _) in enumerate(self.levels, 1):
            for j in joints.tolist():
                depth[j] = d
        self.depth = torch.tensor(depth, dtype=torch.int32, device=device)
        self.max_depth = len(self.levels)
        self.parent = torch.tensor(parents, dtype=torch.int32, device=device)
        self.offsets_d = self.offsets.to(device)
        self.prerot_d = self.prerotations.to(device)
        self._lists = None
        self._skin_m: torch.Tensor | None = None

    def subset(self, vertices: torch.Tensor) -> FastMHR:
        """As `MHR.subset`; the vertex lists follow the new mesh."""
        out = super().subset(vertices)
        out._lists = None  # noqa: SLF001  # ty: ignore[unresolved-attribute]
        return out  # ty: ignore[invalid-return-type]

    def _vertex_lists(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(offsets `[V + 1]`, joints, weights) of the skin entries sorted by vertex."""
        if self._lists is None:
            vertices = self.base_shape.shape[0]
            vertex, idx = self.skin_vertex.sort(stable=True)
            offs = torch.zeros(vertices + 1, dtype=torch.int64, device=vertex.device)
            offs[1:] = torch.bincount(vertex, minlength=vertices).cumsum(0)
            self._lists = (offs.int(), self.skin_joint[idx].int(), self.skin_weight[idx].float().contiguous())
        return self._lists

    def skeleton(self, joints: torch.Tensor) -> torch.Tensor:
        """Global skeleton states `[B, J, 8]` of joint parameters `[B, J, 7]`; also the skin matrices for `skin`."""
        b, j, _ = joints.shape
        assert joints.dtype == torch.float32  # noqa: S101
        assert j == self.depth.shape[0]  # noqa: S101
        joints = joints.contiguous()
        state = joints.new_empty((b, j, 8))
        self._skin_m = joints.new_empty((b, j, 12))
        self.lib.launch(
            "skeleton", (b, 1, 1), (128, 1, 1), joints, self.offsets_d, self.prerot_d, self.depth, self.parent,
            self.inverse_bind.contiguous(), state, self._skin_m, j, self.max_depth,
        )  # fmt: skip
        return state

    def skin(self, state: torch.Tensor, vertices: torch.Tensor) -> torch.Tensor:
        """Linear blend skinning of unposed `vertices` `[B, V, 3]` (uses the matrices of the last `skeleton`)."""
        assert self._skin_m is not None  # noqa: S101
        assert self._skin_m.shape[0] == vertices.shape[0]  # noqa: S101
        b, v, _ = vertices.shape
        offs, joint, weight = self._vertex_lists()
        out = torch.empty_like(vertices)
        self.lib.launch(
            "skin",
            *linear(b * v),
            vertices.contiguous(),
            self._skin_m,
            offs,
            joint,
            weight,
            out,
            v,
            state.shape[1],
            b * v,
        )
        return out
