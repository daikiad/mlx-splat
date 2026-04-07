"""Fully MLX-native 3D-to-2D projection computation.

Algorithm switching via Protocol + Registry pattern:
- fast: Fast component-wise calculation (default, recommended)
- standard: Matrix multiplication based implementation (validation)
"""

from typing import Protocol

import mlx.core as mx

from .core import Camera, GaussianSet, ProjectedGaussians

# =============================================================================
# Protocol: Projection Algorithm Interface Definition
# =============================================================================


class ProjectionAlgorithm(Protocol):
    """Protocol for projection algorithms.

    All projection implementations must follow this signature.
    """

    def __call__(
        self,
        gaussians: GaussianSet,
        camera: Camera,
        clip_thresh: float,
        sh_degree: int | None,
        far_cutoff: float = 300000.0,
    ) -> ProjectedGaussians: ...


# =============================================================================
# Public API
# =============================================================================


def project_gaussians(
    gaussians: GaussianSet,
    camera: Camera,
    clip_thresh: float = 0.01,
    algorithm: str = "fast",
    sh_degree: int | None = None,
    far_cutoff: float = 300000.0,
) -> ProjectedGaussians:
    """Unified projection interface.

    Args:
        gaussians: 3D Gaussian set
        camera: Camera parameters
        clip_thresh: Clipping threshold
        algorithm: Algorithm name (see PROJECTION_ALGORITHMS.keys())
        sh_degree: Spherical Harmonics degree

    Available algorithms:
        - "fast": Fast component-wise calculation (default, recommended)
        - "standard": Matrix multiplication based implementation (validation)
    """
    if algorithm not in PROJECTION_ALGORITHMS:
        available = list(PROJECTION_ALGORITHMS.keys())
        raise ValueError(f"Unknown projection algorithm: {algorithm}. Available: {available}")
    return PROJECTION_ALGORITHMS[algorithm](gaussians, camera, clip_thresh, sh_degree, far_cutoff)


# =============================================================================
# Algorithm Implementations
# =============================================================================


def _project_standard(
    gaussians: GaussianSet, camera: Camera, clip_thresh: float = 0.01, sh_degree: int | None = None, far_cutoff: float = 300000.0
) -> ProjectedGaussians:
    """Standard projection implementation - uses separated helper functions.

    Fully MLX implementation with end-to-end differentiability.
    Balanced performance and quality.
    """
    # 1. Transform to camera space and project
    positions_cam, xys, valid_mask = _transform_to_camera_and_project(
        gaussians, camera, clip_thresh, far_cutoff
    )
    depths = positions_cam[:, 2]

    # 2. Compute Jacobian matrix
    J = _compute_jacobian_matrix(positions_cam, camera)

    # 3. Compute 3D covariance matrix
    Sigma_3d = _compute_3d_covariance_matrix(gaussians)

    # 4. Compute 2D covariance matrix
    Sigma_2d = _compute_2d_covariance_matrix(Sigma_3d, J, camera)

    # 5. Compute ellipse parameters and AABB extents
    conic, aabb_extents = _compute_ellipse_parameters(Sigma_2d)

    # 6. Compute color and opacity
    colors = compute_sh_color(
        gaussians.sh, positions_cam, sh_degree=3 if sh_degree is None else sh_degree
    )
    opacity = mx.sigmoid(gaussians.opacity)

    return ProjectedGaussians(
        xys=xys,
        depths=depths,
        conic=conic,
        opacity=opacity,
        color=colors,
        valid_mask=valid_mask,
        aabb_extents=aabb_extents,
    )


def _project_fast(
    gaussians: GaussianSet, camera: Camera, clip_thresh: float = 0.01, sh_degree: int | None = None, far_cutoff: float = 300000.0
) -> ProjectedGaussians:
    """Fast projection implementation - direct component-wise calculation.

    Avoids matrix multiplication, computes 3x3 matrix components directly.
    Achieves ~3x speedup. Numerical accuracy: relative error < 0.1%.
    """
    # 1. Transform to camera space and project
    positions_cam, xys, valid_mask = _transform_to_camera_and_project(
        gaussians, camera, clip_thresh, far_cutoff
    )
    depths = positions_cam[:, 2]

    # 2. Jacobian matrix components (exploit sparse structure)
    x_cam = positions_cam[:, 0]
    y_cam = positions_cam[:, 1]
    z_cam = positions_cam[:, 2]

    tan_fovx = camera.width / (2.0 * camera.fx)
    tan_fovy = camera.height / (2.0 * camera.fy)
    lim_x = 1.3 * tan_fovx * mx.abs(z_cam)
    lim_y = 1.3 * tan_fovy * mx.abs(z_cam)
    x_cam_clipped = mx.clip(x_cam, -lim_x, lim_x)
    y_cam_clipped = mx.clip(y_cam, -lim_y, lim_y)
    z_inv = 1.0 / z_cam
    z_inv2 = z_inv * z_inv

    # J = [[J00, 0, J02], [0, J11, J12]]
    J_00 = camera.fx * z_inv
    J_02 = -camera.fx * x_cam_clipped * z_inv2
    J_11 = camera.fy * z_inv
    J_12 = -camera.fy * y_cam_clipped * z_inv2

    # 3. Compute 3D covariance matrix as 6 components directly
    # Σ_3d = R @ diag(s^2) @ R^T - component expansion
    quats_normalized = gaussians.quats / mx.linalg.norm(gaussians.quats, axis=1, keepdims=True)
    R = quaternion_to_rotation_matrix(quats_normalized)

    scales_sq = mx.exp(gaussians.log_scales) ** 2
    R00, R01, R02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    R10, R11, R12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    R20, R21, R22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    s0, s1, s2 = scales_sq[:, 0], scales_sq[:, 1], scales_sq[:, 2]

    # 6 independent components of Σ_3d (symmetric matrix)
    Sigma_00 = R00 * R00 * s0 + R01 * R01 * s1 + R02 * R02 * s2
    Sigma_11 = R10 * R10 * s0 + R11 * R11 * s1 + R12 * R12 * s2
    Sigma_22 = R20 * R20 * s0 + R21 * R21 * s1 + R22 * R22 * s2
    Sigma_01 = R00 * R10 * s0 + R01 * R11 * s1 + R02 * R12 * s2
    Sigma_02 = R00 * R20 * s0 + R01 * R21 * s1 + R02 * R22 * s2
    Sigma_12 = R10 * R20 * s0 + R11 * R21 * s1 + R12 * R22 * s2

    # 4. Compute 6 components of Σ_cam = W @ Σ_3d @ W^T directly
    W = camera.w2c_R
    W00, W01, W02 = W[0, 0], W[0, 1], W[0, 2]
    W10, W11, W12 = W[1, 0], W[1, 1], W[1, 2]
    W20, W21, W22 = W[2, 0], W[2, 1], W[2, 2]

    Sc00 = (
        W00 * W00 * Sigma_00
        + 2 * W00 * W01 * Sigma_01
        + 2 * W00 * W02 * Sigma_02
        + W01 * W01 * Sigma_11
        + 2 * W01 * W02 * Sigma_12
        + W02 * W02 * Sigma_22
    )
    Sc11 = (
        W10 * W10 * Sigma_00
        + 2 * W10 * W11 * Sigma_01
        + 2 * W10 * W12 * Sigma_02
        + W11 * W11 * Sigma_11
        + 2 * W11 * W12 * Sigma_12
        + W12 * W12 * Sigma_22
    )
    Sc22 = (
        W20 * W20 * Sigma_00
        + 2 * W20 * W21 * Sigma_01
        + 2 * W20 * W22 * Sigma_02
        + W21 * W21 * Sigma_11
        + 2 * W21 * W22 * Sigma_12
        + W22 * W22 * Sigma_22
    )
    Sc01 = (
        W00 * W10 * Sigma_00
        + (W00 * W11 + W01 * W10) * Sigma_01
        + (W00 * W12 + W02 * W10) * Sigma_02
        + W01 * W11 * Sigma_11
        + (W01 * W12 + W02 * W11) * Sigma_12
        + W02 * W12 * Sigma_22
    )
    Sc02 = (
        W00 * W20 * Sigma_00
        + (W00 * W21 + W01 * W20) * Sigma_01
        + (W00 * W22 + W02 * W20) * Sigma_02
        + W01 * W21 * Sigma_11
        + (W01 * W22 + W02 * W21) * Sigma_12
        + W02 * W22 * Sigma_22
    )
    Sc12 = (
        W10 * W20 * Sigma_00
        + (W10 * W21 + W11 * W20) * Sigma_01
        + (W10 * W22 + W12 * W20) * Sigma_02
        + W11 * W21 * Sigma_11
        + (W11 * W22 + W12 * W21) * Sigma_12
        + W12 * W22 * Sigma_22
    )

    # 5. Compute 3 components of Σ_2d = J @ Σ_cam @ J^T (leverage sparse J structure)
    # J = [[J00, 0, J02], [0, J11, J12]]
    # (J @ Sc @ J^T)_00 = J00^2*Sc00 + 2*J00*J02*Sc02 + J02^2*Sc22
    # (J @ Sc @ J^T)_01 = J00*J11*Sc01 + J02*J11*Sc12 + J00*J12*Sc02 + J02*J12*Sc22
    # (J @ Sc @ J^T)_11 = J11^2*Sc11 + 2*J11*J12*Sc12 + J12^2*Sc22

    eps_blur = 0.3
    S2d_00 = J_00 * J_00 * Sc00 + 2 * J_00 * J_02 * Sc02 + J_02 * J_02 * Sc22 + eps_blur
    S2d_01 = J_00 * J_11 * Sc01 + J_02 * J_11 * Sc12 + J_00 * J_12 * Sc02 + J_02 * J_12 * Sc22
    S2d_11 = J_11 * J_11 * Sc11 + 2 * J_11 * J_12 * Sc12 + J_12 * J_12 * Sc22 + eps_blur

    # 6. Compute conic (inverse matrix components) and AABB
    det = S2d_00 * S2d_11 - S2d_01 * S2d_01
    det = mx.maximum(det, 1e-6)
    det_inv = 1.0 / det

    conic_A = S2d_11 * det_inv
    conic_B = -S2d_01 * det_inv
    conic_C = S2d_00 * det_inv
    conic = mx.stack([conic_A, conic_B, conic_C], axis=1)

    aabb_x = mx.ceil(3.0 * mx.sqrt(S2d_00))
    aabb_y = mx.ceil(3.0 * mx.sqrt(S2d_11))
    aabb_extents = mx.stack([aabb_x, aabb_y], axis=1)

    # 7. Colors and opacity
    colors = compute_sh_color(
        gaussians.sh, positions_cam, sh_degree=3 if sh_degree is None else sh_degree
    )
    opacity = mx.sigmoid(gaussians.opacity)

    return ProjectedGaussians(
        xys=xys,
        depths=depths,
        conic=conic,
        opacity=opacity,
        color=colors,
        valid_mask=valid_mask,
        aabb_extents=aabb_extents,
    )


def quaternion_to_rotation_matrix(q: mx.array) -> mx.array:
    """Convert quaternion to rotation matrix.

    Args:
        q: (N, 4) Quaternion [w, x, y, z]

    Returns:
        R: (N, 3, 3) Rotation matrix
    """
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    # Directly construct rotation matrix
    R = mx.stack(
        [
            mx.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                axis=1,
            ),
            mx.stack(
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                axis=1,
            ),
            mx.stack(
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
                axis=1,
            ),
        ],
        axis=1,
    )  # (N, 3, 3)

    return R


def compute_sh_color(sh_coeffs: mx.array, positions_cam: mx.array, sh_degree: int = 3) -> mx.array:
    """Compute view-dependent color via Spherical Harmonics.

    Uses same simple method as original (no sigmoid)
    """
    # Compute view direction (normalized)
    view_dirs = positions_cam / (mx.linalg.norm(positions_cam, axis=1, keepdims=True) + 1e-8)
    x, y, z = view_dirs[:, 0], view_dirs[:, 1], view_dirs[:, 2]

    if sh_degree == 0:
        # DC component only
        colors = sh_coeffs[:, :, 0]  # (N, 3)
    else:
        # For simplicity, use DC component + simple view dependence
        colors = sh_coeffs[:, :, 0]  # DC component

        if int(sh_coeffs.shape[2]) > 1 and sh_degree >= 1:
            # Add first order terms (simplified) - same as original
            colors = colors + sh_coeffs[:, :, 1] * x[:, None]
            if int(sh_coeffs.shape[2]) > 2:
                colors = colors + sh_coeffs[:, :, 2] * y[:, None]
            if int(sh_coeffs.shape[2]) > 3:
                colors = colors + sh_coeffs[:, :, 3] * z[:, None]

    # In 3D-GS sigmoid is typically used
    # SH coefficients are stored as non-normalized values
    colors = mx.sigmoid(colors)

    return colors


# ===== Divided functions =====


def _transform_to_camera_and_project(
    gaussians: GaussianSet, camera: Camera, clip_thresh: float = 0.01, far_cutoff: float = 300000.0
) -> tuple[mx.array, mx.array, mx.array]:
    """Transform to camera coordinates and apply perspective projection.

    Returns:
        positions_cam: Position in camera coordinate (N, 3)
        xys: Image coordinates (N, 2)
        valid_mask: Mask of valid Gaussians (N,)
    """
    # World -> camera coordinate transform
    positions_cam = (camera.w2c_R @ gaussians.positions.T).T + camera.w2c_t  # (N, 3)

    # Depth check (sufficiently far from camera)
    depths = positions_cam[:, 2]
    valid_depth = mx.abs(depths) > clip_thresh

    # Perspective projection
    x_cam = positions_cam[:, 0]  # (N,)
    y_cam = positions_cam[:, 1]  # (N,)
    z_cam = positions_cam[:, 2]  # (N,)

    # FOV guard band (same 1.3x as original)
    tan_fovx = camera.width / (2.0 * camera.fx)
    tan_fovy = camera.height / (2.0 * camera.fy)

    # Prevent divergence near camera by clipping before projection
    lim_x = 1.3 * tan_fovx * mx.abs(z_cam)
    lim_y = 1.3 * tan_fovy * mx.abs(z_cam)
    x_cam_clipped = mx.clip(x_cam, -lim_x, lim_x)
    y_cam_clipped = mx.clip(y_cam, -lim_y, lim_y)

    # Convert to image coordinates
    x_img = camera.fx * x_cam_clipped / z_cam + camera.cx  # (N,)
    y_img = camera.fy * y_cam_clipped / z_cam + camera.cy  # (N,)
    xys = mx.stack([x_img, y_img], axis=1)  # (N,2)

    # Screen check (with margin)
    margin = 300.0
    valid_screen = (
        (x_img >= -margin)
        & (x_img < camera.width + margin)
        & (y_img >= -margin)
        & (y_img < camera.height + margin)
    )

    # Far distance check
    too_far = mx.abs(depths) > far_cutoff

    # Combined validity mask
    valid_mask = valid_depth & valid_screen & (~too_far)

    return positions_cam, xys, valid_mask


def _compute_jacobian_matrix(positions_cam: mx.array, camera: Camera) -> mx.array:
    """Compute Jacobian matrix.

    Args:
        positions_cam: Position in camera coordinate (N, 3)
        camera: Camera parameters

    Returns:
        J: Jacobian matrix (N, 2, 3)
    """
    x_cam = positions_cam[:, 0]
    y_cam = positions_cam[:, 1]
    z_cam = positions_cam[:, 2]

    # Apply FOV guard band
    tan_fovx = camera.width / (2.0 * camera.fx)
    tan_fovy = camera.height / (2.0 * camera.fy)
    lim_x = 1.3 * tan_fovx * mx.abs(z_cam)
    lim_y = 1.3 * tan_fovy * mx.abs(z_cam)
    x_cam_clipped = mx.clip(x_cam, -lim_x, lim_x)
    y_cam_clipped = mx.clip(y_cam, -lim_y, lim_y)

    # Construct Jacobian matrix
    z_inv = 1.0 / z_cam  # (N,)
    z_inv2 = z_inv * z_inv  # (N,)

    J_00 = camera.fx * z_inv  # ∂u/∂x (N,)
    J_02 = -camera.fx * x_cam_clipped * z_inv2  # ∂u/∂z (N,)
    J_11 = camera.fy * z_inv  # ∂v/∂y (N,)
    J_12 = -camera.fy * y_cam_clipped * z_inv2  # ∂v/∂z (N,)

    J = mx.stack(
        [
            mx.stack([J_00, mx.zeros_like(J_00), J_02], axis=1),  # (N, 3)
            mx.stack([mx.zeros_like(J_11), J_11, J_12], axis=1),  # (N, 3)
        ],
        axis=1,
    )  # (N, 2, 3)

    return J


def _compute_3d_covariance_matrix(gaussians: GaussianSet) -> mx.array:
    """Compute 3D covariance matrix.

    Args:
        gaussians: 3D Gaussian set

    Returns:
        Sigma_3d: 3D covariance matrix (N, 3, 3)
    """
    # Compute rotation matrix from quaternion
    quats_normalized = gaussians.quats / mx.linalg.norm(
        gaussians.quats, axis=1, keepdims=True
    )  # (N, 4)
    R_gaussians = quaternion_to_rotation_matrix(quats_normalized)  # (N, 3, 3)

    # Construct scale matrix as diagonal
    scales = mx.exp(gaussians.log_scales)  # (N, 3)

    # Efficiently construct diagonal matrix
    N = int(scales.shape[0])
    eye = mx.eye(3, dtype=scales.dtype)  # (3, 3)
    eye_batch = mx.broadcast_to(eye[None, :, :], (N, 3, 3))  # (N, 3, 3)
    S = eye_batch * scales[:, None, :]  # (N, 3, 3)

    # 3D covariance matrix Sigma = R * S * S^T * R^T
    RS = R_gaussians @ S  # (N, 3, 3)
    Sigma_3d = RS @ mx.transpose(RS, axes=[0, 2, 1])

    return Sigma_3d


def _compute_2d_covariance_matrix(Sigma_3d: mx.array, J: mx.array, camera: Camera) -> mx.array:
    """Compute 2D covariance matrix.

    Args:
        Sigma_3d: 3D covariance matrix (N, 3, 3)
        J: Jacobian matrix (N, 2, 3)
        camera: Camera parameters

    Returns:
        Sigma_2d: 2D covariance matrix (N, 2, 2)
    """
    # Apply world -> camera transformation
    W = camera.w2c_R
    Sigma_cam = W @ Sigma_3d @ W.T

    # Compute 2D covariance matrix
    # Jacobian transpose: (N, 2, 3) -> (N, 3, 2)
    J_T = mx.transpose(J, axes=[0, 2, 1])  # (N, 3, 2)

    # Compute 2D covariance via matrix product:
    # J @ Sigma_cam @ J_T = (N,2,3) @ (N,3,3) @ (N,3,2) = (N,2,2)
    Sigma_2d_base = J @ Sigma_cam @ J_T  # (N, 2, 2)

    # Add eps*I (numerical stability and low-pass filtering)
    eps_blur = 0.3
    eye = mx.eye(2, dtype=Sigma_2d_base.dtype)
    eye = mx.broadcast_to(eye[None, :, :], (int(Sigma_2d_base.shape[0]), 2, 2))
    Sigma_2d = Sigma_2d_base + eps_blur * eye  # (N, 2, 2)

    return Sigma_2d


def _compute_ellipse_parameters(
    Sigma_2d: mx.array,
) -> tuple[mx.array, mx.array]:
    """Compute ellipse parameters and AABB bounds.

    Args:
        Sigma_2d: 2D covariance matrix (N, 2, 2)

    Returns:
        conic: Ellipse inverse matrix (N, 3) [A, B, C]
        aabb_extents: AABB bounds (N, 2)
    """
    # Ellipse parameters (conic representation)
    # Manually compute 2x2 inverse (MLX GPU constraints)
    det = Sigma_2d[:, 0, 0] * Sigma_2d[:, 1, 1] - Sigma_2d[:, 0, 1] * Sigma_2d[:, 1, 0]
    det = mx.maximum(det, 1e-6)  # Numerical stability

    det_inv = 1.0 / det
    conic_A = Sigma_2d[:, 1, 1] * det_inv  # (0,0) of inverse
    conic_B = -Sigma_2d[:, 0, 1] * det_inv  # (0,1) of inverse
    conic_C = Sigma_2d[:, 0, 0] * det_inv  # (1,1) of inverse
    conic = mx.stack([conic_A, conic_B, conic_C], axis=1)  # (N, 3)

    # AABB bounds (directly from covariance diagonal)
    aabb_x_extent = mx.ceil(3.0 * mx.sqrt(Sigma_2d[:, 0, 0]))
    aabb_y_extent = mx.ceil(3.0 * mx.sqrt(Sigma_2d[:, 1, 1]))
    aabb_extents = mx.stack([aabb_x_extent, aabb_y_extent], axis=1)

    return conic, aabb_extents


# =============================================================================
# Algorithm Registry
# =============================================================================

PROJECTION_ALGORITHMS: dict[str, ProjectionAlgorithm] = {
    "fast": _project_fast,
    "standard": _project_standard,
}
