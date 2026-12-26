from abc import ABC, abstractmethod

import torch
from torch import Tensor


class BaseCamera(ABC):
    MAX_NPARAMS: int = 8

    PARAMS_IDX: dict[str, int]
    NAME: str
    NUM_F: int
    num_k = 0  # must be overridden with the number of distortion parameters

    @property
    @abstractmethod
    def id(self) -> str:
        """Unique identifier for the camera model."""

    @abstractmethod
    def validate_params(self, params: Tensor) -> bool:
        """Check if the parameters are valid based on the model."""

    @abstractmethod
    def project(
        self, params: Tensor, points_3d: Tensor
    ) -> tuple[Tensor, Tensor | None]:
        """Project 3D points in the reference of the camera to image coordinates.

        Args:
            params: (..., D) intrinsic parameters.
            points_3d: (..., N, 3) 3D points in the reference of each camera.

        Returns:
            (..., N, 2) image coordinates.
        """

    @abstractmethod
    def unproject(
        self, params: Tensor, points_2d: Tensor
    ) -> tuple[Tensor, Tensor | None]:
        """Unproject image coordinates to unit bearing vectors in the camera frame.

        Args:
            params: (..., D) intrinsic parameters.
            points_2d: (..., N, 2) image coordinates.

        Returns:
            (..., N, 3) unit bearing vectors in the camera frame.
            (..., N) boolean mask of valid unprojections. If None, all unprojections are
                valid.
        """

    @abstractmethod
    def fit(
        self,
        im_coords: Tensor,
        bearings: Tensor,
        cxcy: Tensor | None = None,
        covs: Tensor | None = None,
        params0: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Fit instrinsics with a set of 2D-bearing correspondences.

        Args:
            im_coords: (..., N, 2) image coordinates.
            bearings: (..., N, 3) unit bearing vectors.
            cxcy: (..., 2) known principal points.
            covs: (..., N, 2) diagonal elements of the covariances expressed in the
                tangent space of the input bearings.
            params0: (..., D) approximate estimation of the intrinsic parameters that
                may be needed (depending on the camera model) to propagate the
                covariances from the tangent space to the error space.

        Returns:
            (..., D) intrinsic parameters.
            (...,) integer tensor indicating success. 0 if successful. Otherwise, an
                illegal value was found (<0) or the system is singular (>0).
        """

    @abstractmethod
    def jac_bearings_wrt_params(
        self, params: Tensor, bearings: Tensor, im_coords: Tensor
    ) -> Tensor:
        """Compute the Jacobian of the bearings wrt the intrinsic parameters.

        Args:
            params: (..., D) intrinsic parameters.
            bearings: (..., N, 3) unit bearing vectors.
            im_coords: (..., N, 2) image coordinates.

        Returns:
            (..., N, 3, D) Jacobians.
        """

    def get_vfov(self, params: Tensor, h: Tensor | int) -> tuple[Tensor, Tensor]:
        """Model-agnostic way of computing the vertical field of view.

        This method assumes that the origin (0, 0) of image coordinates is located at
        the *top-left* corner of the top-left pixel.

        Args:
            params: (..., D) intrinsic parameters.
            h: (...,) image height in pixels. If int, it is assumed to be the
                same for all cameras.

        Returns:
            (...,) vfov: vertical field of view in radians.
            (...,) valid: boolean mask for flagging invalid vfovs (stemming from invalid
                unprojections).
        """
        self.validate_params(params)
        if isinstance(h, int):
            h = params.new_full(params.shape[:-1], h)
        assert h.shape == params.shape[:-1]
        # extreme vertical image coordinates: (cx, 0) and (cx, h)
        cx = params[..., self.PARAMS_IDX["cx"]]
        im_coords = params.new_zeros((*params.shape[:-1], 2, 2))
        im_coords[..., 0] = cx.unsqueeze(-1)
        im_coords[..., 1, 1] = h
        # unproject
        bearings, valid = self.unproject(params, im_coords)  # (..., 2, 3)
        valid = (
            h.new_ones(h.shape, dtype=torch.bool)
            if valid is None
            else valid.all(dim=-1)
        )
        # vfov = sum of angles between each ray and the optical axis ([0, 0, 1])
        angles = torch.acos(bearings[..., 2].clamp(-1, 1))  # (..., 2)
        vfov = angles.sum(dim=-1)
        return vfov, valid

    def get_optim_update(self, params: Tensor, delta: Tensor) -> Tensor:
        """If needed, undo reparameterization in delta and apply the update.

        During optimization, some cameras may have parameters with a constrained domain,
        such as the parameter ξ (>0) of the UCM camera model. Because of that, during
        the optimization these parameters are reparameterized so that this domain is not
        violated. This method should be overridden by camera models that need to undo
        this reparameterization before applying the update.

        Args:
            params: (..., D) intrinsic parameters.
            delta: (..., D) update.

        Returns:
            (..., D) updated intrinsic parameters.
        """
        return params + delta

    def get_optim_jac(self, jac: Tensor, params: Tensor) -> Tensor:
        """If needed, apply chain rule for reparameterized parameters.

        Args:
            jac: (..., N, D) Jacobian.
            params: (..., D) intrinsic parameters.

        Returns:
            (..., N, D) updated Jacobian.
        """
        return jac
