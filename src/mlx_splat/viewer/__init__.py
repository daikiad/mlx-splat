"""3D Gaussian Splatting Viewer module.

Provides interactive visualization for 3DGS models using DearPyGui.
"""

from mlx_splat.viewer.app import DearPyGuiViewer, render_frame
from mlx_splat.viewer.camera import (
    OrbitState,
    apply_arcball_drag,
    axis_angle_to_rotation_matrix,
    camera_basis_from_orbit,
    compute_camera_from_orbit,
    compute_point_cloud_centroid,
    extract_yaw_pitch_roll_from_R,
    override_camera_intrinsics,
    pan_lookat_point,
    pan_target,
    rotation_yaw_pitch_roll,
    scale_camera_resolution,
    simple_zoom,
)

__all__ = [
    # App
    "DearPyGuiViewer",
    # Camera
    "OrbitState",
    "apply_arcball_drag",
    "axis_angle_to_rotation_matrix",
    "camera_basis_from_orbit",
    "compute_camera_from_orbit",
    "compute_point_cloud_centroid",
    "extract_yaw_pitch_roll_from_R",
    "override_camera_intrinsics",
    "pan_lookat_point",
    "pan_target",
    "render_frame",
    "rotation_yaw_pitch_roll",
    "scale_camera_resolution",
    "simple_zoom",
]
