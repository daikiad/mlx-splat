"""Camera control and OrbitState management.

Provides Arcball camera control, orbit calculations, and coordinate transforms.
"""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

import mlx_splat


@dataclass
class OrbitState:
    """Camera orbit state. R is the rotation matrix [right, up, forward]."""

    distance: float
    target: np.ndarray
    R: np.ndarray  # 3x3 rotation matrix, columns are [right, up, forward]


def rotation_yaw_pitch_roll(yaw: float, pitch: float, roll: float = 0.0) -> np.ndarray:
    """Compute rotation matrix from yaw, pitch, roll (ZYX Euler angles)."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    # Ry (yaw around Y) @ Rx (pitch around X)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
    R_yp = Ry @ Rx
    # Apply roll: rotate right/up around forward axis
    right = R_yp[:, 0]
    up = R_yp[:, 1]
    forward = R_yp[:, 2]
    right_rolled = right * cr + up * sr
    up_rolled = -right * sr + up * cr
    return np.column_stack([right_rolled, up_rolled, forward]).astype(np.float32)


def camera_basis_from_orbit(orbit: OrbitState):
    """Compute camera right, up, forward vectors from R matrix."""
    right = orbit.R[:, 0].astype(np.float32)
    up = orbit.R[:, 1].astype(np.float32)
    forward = orbit.R[:, 2].astype(np.float32)
    return right, up, forward


def axis_angle_to_rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues' rotation formula."""
    axis = axis / (np.linalg.norm(axis) + 1e-8)
    axis = axis.astype(np.float32)
    cos_angle = np.cos(angle)
    sin_angle = np.sin(angle)
    one_minus_cos = 1.0 - cos_angle
    x, y, z = axis[0], axis[1], axis[2]
    R = np.array(
        [
            [
                cos_angle + x * x * one_minus_cos,
                x * y * one_minus_cos - z * sin_angle,
                x * z * one_minus_cos + y * sin_angle,
            ],
            [
                y * x * one_minus_cos + z * sin_angle,
                cos_angle + y * y * one_minus_cos,
                y * z * one_minus_cos - x * sin_angle,
            ],
            [
                z * x * one_minus_cos - y * sin_angle,
                z * y * one_minus_cos + x * sin_angle,
                cos_angle + z * z * one_minus_cos,
            ],
        ],
        dtype=np.float32,
    )
    return R


def arcball_vector(x: float, y: float, width: int, height: int) -> np.ndarray:
    """Map screen coords to arcball unit sphere vector."""
    if width <= 0 or height <= 0:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)
    cx = float(width) * 0.5
    cy = float(height) * 0.5
    radius = 0.5 * float(min(width, height))
    if radius <= 1e-6:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)
    vx = (float(x) - cx) / radius
    vy = -(cy - float(y)) / radius
    r2 = vx * vx + vy * vy
    if r2 <= 1.0:
        vz = np.sqrt(max(1.0 - r2, 0.0))
        v = np.array([vx, vy, vz], dtype=np.float32)
    else:
        norm = np.sqrt(r2)
        v = np.array([vx / norm, vy / norm, 0.0], dtype=np.float32)
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return (v / n).astype(np.float32)


def apply_arcball_drag(
    orbit: OrbitState,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    width: int,
    height: int,
) -> None:
    """Apply arcball rotation from screen-space drag."""
    v0 = arcball_vector(x0, y0, width, height)
    v1 = arcball_vector(x1, y1, width, height)
    dot = float(np.clip(np.dot(v0, v1), -1.0, 1.0))
    axis = np.cross(v0, v1)
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-8:
        return
    axis = (axis / axis_norm).astype(np.float32)
    angle = -float(np.arctan2(axis_norm, dot))
    R_drag = axis_angle_to_rotation_matrix(axis, angle)
    orbit.R = (orbit.R @ R_drag).astype(np.float32)


def compute_camera_from_orbit(
    orbit: OrbitState,
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> mlx_splat.Camera:
    """Build mlx_splat.Camera from OrbitState."""
    right2, up2, forward = camera_basis_from_orbit(orbit)
    roll_bias = np.pi / 2.0
    cr0, sr0 = np.cos(roll_bias), np.sin(roll_bias)
    right_b = right2 * cr0 + up2 * sr0
    up_b = -right2 * sr0 + up2 * cr0
    cam_pos = orbit.target - forward * orbit.distance
    x_world = right_b / (np.linalg.norm(right_b) + 1e-8)
    y_world = up_b / (np.linalg.norm(up_b) + 1e-8)
    z_world = forward / (np.linalg.norm(forward) + 1e-8)
    R_c2w = np.stack([x_world, y_world, z_world], axis=1).astype(np.float32)
    t_c2w = cam_pos.astype(np.float32)
    return mlx_splat.Camera(
        width=width,
        height=height,
        fx=float(fx),
        fy=float(fy),
        cx=float(cx),
        cy=float(cy),
        R_c2w=mx.array(R_c2w),
        t_c2w=t_c2w,
    )


def pan_target(
    orbit: OrbitState,
    dx_pixels: float,
    dy_pixels: float,
    fx: float,
    fy: float,
) -> None:
    """Pan the target in camera space."""
    cam_right, cam_up, _ = camera_basis_from_orbit(orbit)
    scale_x = orbit.distance / max(fx, 1e-6)
    scale_y = orbit.distance / max(fy, 1e-6)
    orbit.target = orbit.target - cam_right * (dx_pixels * scale_x) - cam_up * (dy_pixels * scale_y)


def override_camera_intrinsics(
    orig_width: int,
    orig_height: int,
    orig_fx: float,
    orig_fy: float,
    new_width: int,
    new_height: int,
):
    """Scale intrinsics for different resolution (crop mode)."""
    scale_x = new_width / orig_width
    scale_y = new_height / orig_height
    uniform_scale = min(scale_x, scale_y)
    new_fx = orig_fx * uniform_scale
    new_fy = orig_fy * uniform_scale
    new_cx = new_width / 2.0
    new_cy = new_height / 2.0
    return new_fx, new_fy, new_cx, new_cy


def scale_camera_resolution(
    camera: mlx_splat.Camera,
    width: int | None = None,
    height: int | None = None,
) -> mlx_splat.Camera:
    """Scale camera resolution, adjusting intrinsics proportionally.

    Uses crop-mode scaling: applies uniform scale factor (min of x/y ratios)
    and recenters the principal point at the new image center.

    Args:
        camera: Original camera
        width: Target width (None = keep original)
        height: Target height (None = keep original)

    Returns:
        New Camera with scaled intrinsics and updated resolution.
    """
    new_width = width if width is not None else camera.width
    new_height = height if height is not None else camera.height
    new_fx, new_fy, new_cx, new_cy = override_camera_intrinsics(
        camera.width, camera.height, camera.fx, camera.fy, new_width, new_height,
    )
    return mlx_splat.Camera(
        width=new_width,
        height=new_height,
        fx=new_fx,
        fy=new_fy,
        cx=new_cx,
        cy=new_cy,
        R_c2w=camera.R_c2w,
        t_c2w=camera.t_c2w,
    )


def compute_point_cloud_centroid(positions):
    """Compute bounding box center and diagonal of point cloud.

    Args:
        positions: Nx3 array of point positions

    Returns:
        centroid: Center of bounding box as float32 array
        diagonal: Diagonal length of bounding box
    """
    positions_np = np.asarray(positions)
    min_bounds = positions_np.min(axis=0)
    max_bounds = positions_np.max(axis=0)
    centroid = (min_bounds + max_bounds) / 2.0
    bbox_size = max_bounds - min_bounds
    diagonal = float(np.linalg.norm(bbox_size))
    print("📊 Point cloud bounds:")
    print(f"   X: [{min_bounds[0]:.3f}, {max_bounds[0]:.3f}]")
    print(f"   Y: [{min_bounds[1]:.3f}, {max_bounds[1]:.3f}]")
    print(f"   Z: [{min_bounds[2]:.3f}, {max_bounds[2]:.3f}]")
    print(f"   Centroid: [{centroid[0]:.3f}, {centroid[1]:.3f}, {centroid[2]:.3f}]")
    print(f"   Diagonal: {diagonal:.3f}")
    return centroid.astype(np.float32), diagonal


def extract_yaw_pitch_roll_from_R(R: np.ndarray) -> tuple[float, float, float]:
    """Extract yaw, pitch, roll from rotation matrix.

    R columns are [right, up, forward] vectors.
    Returns angles in radians.
    """
    forward = R[:, 2]
    # Yaw: rotation around Y axis (from forward vector)
    yaw = float(np.arctan2(forward[0], forward[2]))
    # Pitch: rotation around X axis
    pitch = float(np.arcsin(np.clip(-forward[1], -1.0, 1.0)))
    # Roll: rotation around forward axis
    # Compute expected right/up without roll
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    right_no_roll = np.array([cy, 0.0, -sy], dtype=np.float32)
    up_no_roll = np.array([sy * sp, cp, cy * sp], dtype=np.float32)
    # Actual right vector
    right = R[:, 0]
    # Roll angle from dot products
    roll = float(np.arctan2(np.dot(right, up_no_roll), np.dot(right, right_no_roll)))
    return yaw, pitch, roll


def simple_zoom(orbit: OrbitState, factor: float):
    """Zoom by changing distance. factor > 1 = zoom out."""
    min_dist = 0.2
    new_distance = orbit.distance * factor
    if new_distance < min_dist * 2 and factor < 1:
        damping = (orbit.distance - min_dist) / (min_dist * 2 - min_dist + 0.01)
        damping = float(np.clip(damping, 0.1, 1.0))
        new_distance = orbit.distance * (1 - (1 - factor) * damping)
    orbit.distance = float(np.clip(new_distance, min_dist, 1e6))


def pan_lookat_point(
    orbit: OrbitState,
    dx_pixels: float,
    dy_pixels: float,
    sensitivity: float,
):
    """Pan camera and lookat point together."""
    right, up, _ = camera_basis_from_orbit(orbit)
    scale_base = orbit.distance * sensitivity * 0.001
    pan_vector = -right * (dx_pixels * scale_base) - up * (dy_pixels * scale_base)
    orbit.target += pan_vector
