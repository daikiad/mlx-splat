"""CLI entry point for mlx_splat-viewer."""

import argparse

import numpy as np

import mlx_splat
from mlx_splat.viewer import (
    DearPyGuiViewer,
    OrbitState,
    compute_point_cloud_centroid,
    rotation_yaw_pitch_roll,
)


def main():
    """Launch the 3DGS interactive viewer."""
    parser = argparse.ArgumentParser(description="mlx_splat 3DGS Viewer")
    parser.add_argument("--ply", type=str, required=True, help="Path to PLY file")
    parser.add_argument("--cameras", type=str, default=None, help="Path to cameras.json")
    parser.add_argument("--camera_id", type=int, default=0, help="Initial camera index")
    parser.add_argument("--width", type=int, default=960, help="Render width")
    parser.add_argument("--height", type=int, default=540, help="Render height")
    parser.add_argument(
        "--background", nargs=3, type=float, default=[0.0, 0.0, 0.0], help="Background RGB"
    )
    parser.add_argument("--algorithm", type=str, default="metal", help="Rasterization algorithm")
    parser.add_argument(
        "--tile_algorithm", type=str, default="global", help="Tile binning algorithm"
    )
    parser.add_argument("--tile_size", nargs=2, type=int, default=[16, 16], help="Tile size")
    parser.add_argument(
        "--max_gaussians_per_tile", type=int, default=3_000_000, help="Max Gaussians per tile"
    )
    parser.add_argument(
        "--sigma_cut", type=float, default=12.0, help="Sigma cutoff for Gaussian splats"
    )
    parser.add_argument("--eps", type=float, default=0.0, help="Epsilon for numerical stability")
    parser.add_argument("--orbit_sensitivity", type=float, default=0.003, help="Orbit sensitivity")
    parser.add_argument("--roll_sensitivity", type=float, default=0.015, help="Roll sensitivity")
    parser.add_argument("--pan_sensitivity", type=float, default=1.5, help="Pan sensitivity")
    parser.add_argument(
        "--wheel_sensitivity", type=float, default=0.08, help="Wheel zoom sensitivity"
    )
    parser.add_argument("--log_camera", action="store_true", help="Log camera info")
    parser.add_argument(
        "--output_path", type=str, default="viewer_output.png", help="Output PNG path"
    )
    parser.add_argument("--save_png", action="store_true", help="Save first frame as PNG")
    parser.add_argument(
        "--save_and_exit", action="store_true", help="Save PNG and exit immediately"
    )
    args = parser.parse_args()

    # Load gaussians
    print(f"Loading PLY: {args.ply}")
    gaussians = mlx_splat.load_ply(args.ply)

    # Compute point cloud centroid
    positions = np.array(gaussians.positions)
    point_cloud_centroid, _ = compute_point_cloud_centroid(positions)
    print(f"Point cloud centroid: {point_cloud_centroid}")

    # Load cameras if provided
    initial_cameras = None
    if args.cameras:
        print(f"Loading cameras: {args.cameras}")
        initial_cameras = mlx_splat.load_cameras(args.cameras)

    # Setup initial orbit state and camera parameters
    if initial_cameras and len(initial_cameras) > args.camera_id:
        cam0 = initial_cameras[args.camera_id]
        init_pos = np.array(cam0.t_c2w, dtype=np.float32)
        scene_distance = float(np.linalg.norm(init_pos - point_cloud_centroid))
        look_dir = point_cloud_centroid - init_pos
        look_dir = look_dir / (np.linalg.norm(look_dir) + 1e-8)
        initial_yaw = float(np.arctan2(look_dir[0], look_dir[2]))
        initial_pitch = float(np.arcsin(np.clip(-look_dir[1], -1.0, 1.0)))
        orbit = OrbitState(
            distance=scene_distance,
            target=point_cloud_centroid.copy(),
            R=rotation_yaw_pitch_roll(initial_yaw, initial_pitch, 0.0),
        )

        # Use camera intrinsics from cameras.json (unless overridden by CLI args)
        # Check if width/height were explicitly set (not default values)
        use_camera_resolution = (args.width == 960 and args.height == 540)
        if use_camera_resolution:
            width = cam0.width
            height = cam0.height
            fx0 = float(cam0.fx)
            fy0 = float(cam0.fy)
            cx0 = float(cam0.cx)
            cy0 = float(cam0.cy)
            print(f"Using camera resolution: {width}x{height} (fx={fx0:.1f}, fy={fy0:.1f})")
        else:
            width = args.width
            height = args.height
            # Scale intrinsics proportionally
            scale_x = width / cam0.width
            scale_y = height / cam0.height
            scale = min(scale_x, scale_y)
            fx0 = float(cam0.fx) * scale
            fy0 = float(cam0.fy) * scale
            cx0 = width / 2.0
            cy0 = height / 2.0
            print(f"Scaled camera to: {width}x{height} (fx={fx0:.1f}, fy={fy0:.1f})")
    else:
        orbit = OrbitState(
            distance=3.0,
            target=point_cloud_centroid.copy(),
            R=rotation_yaw_pitch_roll(0.0, 0.0, 0.0),
        )
        width = args.width
        height = args.height
        # Intrinsics from FOV
        fov_y = 60.0  # degrees
        fx0 = height / (2.0 * np.tan(np.radians(fov_y) / 2.0))
        fy0 = fx0
        cx0 = width / 2.0
        cy0 = height / 2.0

    # Launch viewer
    viewer = DearPyGuiViewer(
        gaussians=gaussians,
        orbit=orbit,
        display_width=width,
        display_height=height,
        w0=width,
        h0=height,
        fx0=fx0,
        fy0=fy0,
        cx0=cx0,
        cy0=cy0,
        args=args,
        initial_cameras=initial_cameras,
        point_cloud_centroid=point_cloud_centroid,
    )
    viewer.run()


if __name__ == "__main__":
    main()
