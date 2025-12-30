"""MLX-optimized I/O utilities for loading Gaussian and camera data."""

import json

import mlx.core as mx
import numpy as np
import plyfile

from .core import Camera, GaussianSet


def load_ply(ply_path: str) -> GaussianSet:
    """Load PLY file as MLX Gaussian set.

    Minimizes NumPy usage by converting to MLX arrays immediately.
    """
    print(f"Loading MLX Gaussians from: {ply_path}")

    # Load PLY (minimal NumPy usage)
    plydata = plyfile.PlyData.read(ply_path)
    # Get structured ndarray directly to avoid extra copies
    vertices = np.asarray(plydata["vertex"].data)
    n_vertices = len(vertices)
    dtype_names = vertices.dtype.names
    n_properties = len(dtype_names) if dtype_names is not None else 0

    print(f"Loading {n_vertices} vertices with {n_properties} properties")

    # Position data (convert to MLX immediately)
    positions = mx.array(
        np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=1).astype(np.float32)
    )

    # Scale data (log-space scales)
    log_scales = mx.array(
        np.stack([vertices["scale_0"], vertices["scale_1"], vertices["scale_2"]], axis=1).astype(
            np.float32
        )
    )

    # Quaternions (normalized)
    quats_raw = np.stack(
        [vertices["rot_0"], vertices["rot_1"], vertices["rot_2"], vertices["rot_3"]],
        axis=1,
    ).astype(np.float32)

    # Quaternion normalization in MLX
    quats_mx = mx.array(quats_raw)
    quats_norm = mx.sqrt(mx.sum(quats_mx * quats_mx, axis=1, keepdims=True))
    quats = quats_mx / mx.maximum(quats_norm, 1e-8)

    # Opacity
    opacity = mx.array(vertices["opacity"].astype(np.float32))

    # Spherical Harmonics coefficients (load in correct order)
    # DC component
    dc_names = ["f_dc_0", "f_dc_1", "f_dc_2"]  # R, G, B

    # Rest components (sort by numeric index)
    dtype_names = vertices.dtype.names
    rest_names = [name for name in (dtype_names or []) if name.startswith("f_rest_")]
    rest_names.sort(key=lambda x: int(x.split("_")[2]))  # f_rest_0, f_rest_1, f_rest_2, ...

    sh_names = dc_names + rest_names

    if len(sh_names) >= 3:
        print(f"Found {len(sh_names)} SH coefficients")
        sh_data = np.stack([vertices[name] for name in sh_names], axis=1).astype(np.float32)

        # Convert SH coefficients to proper interleaved format (N, SH_coeffs) → (N, 3, SH_coeffs//3)
        n_coeffs = sh_data.shape[1]
        if n_coeffs % 3 == 0:
            sh_per_channel = n_coeffs // 3
            # Correct order: [R0, G0, B0, R1, G1, B1, ...] → reshape to (N, sh_per_channel, 3)
            # Then transpose to (N, 3, sh_per_channel) (fully vectorized / no loops)
            sh_data = sh_data.reshape(n_vertices, sh_per_channel, 3).transpose(0, 2, 1)
            print(f"Loaded SH coefficients shape: {sh_data.shape}")
        else:
            print("Warning: SH coefficients not divisible by 3, using zeros")
            sh_data = np.zeros((n_vertices, 3, 16), dtype=np.float32)

        sh = mx.array(sh_data)
    else:
        print("No SH coefficients found, using zeros")
        sh = mx.zeros((n_vertices, 3, 16))

    print(f"✅ Loaded {n_vertices:,} Gaussians (MLX)")

    return GaussianSet(
        positions=positions, log_scales=log_scales, quats=quats, opacity=opacity, sh=sh
    )


def load_cameras(cameras_path: str) -> list[Camera]:
    """Load camera data as MLX camera list."""
    print(f"Loading MLX cameras from: {cameras_path}")

    with open(cameras_path) as f:
        cameras_data = json.load(f)

    n_cameras = len(cameras_data)
    print(f"Loading {n_cameras} cameras from {cameras_path}")

    cameras = []
    for i, cam_data in enumerate(cameras_data):
        # Load via NumPy, convert to MLX immediately
        R_c2w_np = np.array(cam_data["rotation"]).reshape(3, 3).astype(np.float32)
        t_c2w_np = np.array(cam_data["position"]).astype(np.float32)

        # Intrinsic parameters (use image center if cx, cy not provided)
        width = int(cam_data["width"])
        height = int(cam_data["height"])
        fx = float(cam_data["fx"])
        fy = float(cam_data["fy"])
        cx = float(cam_data.get("cx", width / 2.0))
        cy = float(cam_data.get("cy", height / 2.0))

        camera = Camera(
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            R_c2w=mx.array(R_c2w_np),
            t_c2w=mx.array(t_c2w_np),
        )
        cameras.append(camera)

        if i == 0:
            print("  First camera:")
            print(f"    Image: {camera.width}x{camera.height}")
            print(
                f"    Intrinsics: fx={camera.fx:.1f}, fy={camera.fy:.1f}, cx={camera.cx:.1f}, cy={camera.cy:.1f}"
            )
            print(f"    Position: {np.array(camera.t_c2w)}")
            if "image" in cam_data:
                print(f"    Image: {cam_data['image']}")

    print(f"✅ Loaded {n_cameras} cameras (MLX)")
    return cameras
