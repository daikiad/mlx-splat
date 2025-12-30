#!/usr/bin/env python3
"""Simple 3D Gaussian Splatting Renderer CLI."""

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

import mlx_splat


def create_synthetic_scene():
    """Create synthetic test scene."""
    n_gaussians = 100
    positions = np.random.randn(n_gaussians, 3) * 2.0
    positions[:, 2] += 5.0

    scales = np.random.uniform(0.1, 0.5, (n_gaussians, 3))
    quats = np.random.randn(n_gaussians, 4)
    quats = quats / np.linalg.norm(quats, axis=1, keepdims=True)

    colors = np.random.uniform(0.0, 1.0, (n_gaussians, 3))
    sh = np.zeros((n_gaussians, 3, 16))
    sh[:, :, 0] = colors

    opacity = np.random.uniform(-2.0, 2.0, (n_gaussians, 1))

    gaussians = mlx_splat.GaussianSet(
        positions=positions,
        log_scales=np.log(scales),
        quats=quats,
        opacity=opacity,
        sh=sh,
    )

    camera = mlx_splat.Camera(
        width=512,
        height=512,
        fx=512.0,
        fy=512.0,
        cx=256.0,
        cy=256.0,
        R_c2w=np.eye(3),
        t_c2w=np.zeros(3),
    )

    return gaussians, camera


def save_image(image, output_path):
    """Save image (accelerated with PIL)."""
    image_np = np.array(image) if hasattr(image, "shape") else image
    image_np = np.clip(image_np, 0.0, 1.0)
    img8 = (image_np * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(img8).save(output_path)


def _override_camera_resolution(
    camera: mlx_splat.Camera, width: int | None = None, height: int | None = None
):
    """
    Override camera resolution and scale intrinsic parameters appropriately.

    Correct behavior:
    - Narrower width → narrower view (crop effect)
    - Wider width → wider view (see more)
    """
    # Original resolution
    orig_width, orig_height = camera.width, camera.height

    # New resolution (use original if not specified)
    new_width = width if width is not None else orig_width
    new_height = height if height is not None else orig_height

    # Scale factors
    scale_x = new_width / orig_width
    scale_y = new_height / orig_height

    # Use smaller scale if aspect ratio changes (Crop method)
    # This prevents distortion and crops part of the image
    uniform_scale = min(scale_x, scale_y)

    # Adjust intrinsic parameters with uniform scale
    new_fx = camera.fx * uniform_scale
    new_fy = camera.fy * uniform_scale
    new_cx = new_width / 2.0  # Place principal point at center
    new_cy = new_height / 2.0

    # Create new camera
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ply", type=str)
    parser.add_argument("--cameras", type=str)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--camera_id", type=int)
    parser.add_argument("--width", type=int, help="Override camera width")
    parser.add_argument("--height", type=int, help="Override camera height")
    parser.add_argument("--background", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    parser.add_argument("--tile_size", type=int, nargs=2, default=[16, 16])
    parser.add_argument(
        "--algorithm",
        type=str,
        default="metal",
        choices=["naive", "batch", "metal"],
        help="Rasterization algorithm",
    )
    parser.add_argument("--tile_algorithm", type=str, default="global")
    parser.add_argument("--verbose", action="store_true")
    # Ultra / realtime tuning params
    parser.add_argument("--batch_size", type=int, default=64, help="ultra: tiles per batch")
    parser.add_argument(
        "--K", type=int, default=15000, help="ultra: max gaussians per tile (Top-K)"
    )
    parser.add_argument("--sigma_cut", type=float, default=12.0, help="ultra: sigma cutoff")
    parser.add_argument(
        "--max_tiles_per_batch", type=int, default=64, help="realtime: tiles per batch"
    )
    parser.add_argument(
        "--max_gaussians_per_tile",
        type=int,
        default=80096,
        help="realtime: max G per tile",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=0,
        help="early termination threshold (e.g., 0.003~0.005 for faster Metal)",
    )
    parser.add_argument(
        "--far_cutoff",
        type=float,
        default=None,
        help="Skip gaussians beyond this distance from camera (helps with black regions)",
    )

    args = parser.parse_args()

    # Load data
    t0 = time.perf_counter()
    if args.synthetic:
        gaussians, cameras = create_synthetic_scene()
        cameras = [cameras]
    else:
        gaussians = mlx_splat.load_ply(args.ply)
        cameras = mlx_splat.load_cameras(args.cameras)
    t_load = (time.perf_counter() - t0) * 1000.0

    # Rendering
    output_path = Path(args.output)
    is_single_file = output_path.suffix.lower() in [".png", ".jpg", ".jpeg"]

    if args.camera_id is not None or (is_single_file and len(cameras) == 1):
        # Single view
        camera = cameras[args.camera_id if args.camera_id is not None else 0]

        # Override width/height
        if args.width is not None or args.height is not None:
            camera = _override_camera_resolution(camera, args.width, args.height)
        t1 = time.perf_counter()
        # Prepare far_cutoff parameter
        render_kwargs = {
            "tile_size": tuple(args.tile_size),
            "raster_algorithm": args.algorithm,
            "tile_algorithm": args.tile_algorithm,
            "verbose": args.verbose,
            # ultra params
            "batch_size": args.batch_size,
            "K": args.K,
            "sigma_cut": args.sigma_cut,
            # realtime params
            "max_tiles_per_batch": args.max_tiles_per_batch,
            "max_gaussians_per_tile": args.max_gaussians_per_tile,
            # metal/others
            "eps": args.eps,
        }

        # Add far_cutoff only if specified
        if args.far_cutoff is not None:
            render_kwargs["far_cutoff"] = args.far_cutoff
        image = mlx_splat.render_gaussians(
            gaussians, camera, tuple(args.background), **render_kwargs
        )
        t_render = (time.perf_counter() - t1) * 1000.0
        t2 = time.perf_counter()
        save_image(image, output_path)
        t_save = (time.perf_counter() - t2) * 1000.0
        if args.verbose:
            print(f"Timing: load={t_load:.2f} ms, render={t_render:.2f} ms, save={t_save:.2f} ms")
    else:
        # Multiple views
        # Remove extension from directory name if extension is provided
        output_dir = output_path.parent / output_path.stem if is_single_file else output_path
        output_dir.mkdir(parents=True, exist_ok=True)

        for i, camera in enumerate(cameras):
            # Override width/height
            if args.width is not None or args.height is not None:
                camera = _override_camera_resolution(camera, args.width, args.height)
            t1 = time.perf_counter()
            # Prepare far_cutoff parameter
            render_kwargs = {
                "tile_size": tuple(args.tile_size),
                "raster_algorithm": args.algorithm,
                "tile_algorithm": args.tile_algorithm,
                "verbose": args.verbose,
                "batch_size": args.batch_size,
                "K": args.K,
                "sigma_cut": args.sigma_cut,
                "max_tiles_per_batch": args.max_tiles_per_batch,
                "max_gaussians_per_tile": args.max_gaussians_per_tile,
                "eps": args.eps,
            }

            # Add far_cutoff only if specified
            if args.far_cutoff is not None:
                render_kwargs["far_cutoff"] = args.far_cutoff

            image = mlx_splat.render_gaussians(
                gaussians, camera, tuple(args.background), **render_kwargs
            )
            t_render = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            save_image(image, output_dir / f"render_{i:04d}.png")
            t_save = (time.perf_counter() - t2) * 1000.0
            if args.verbose:
                print(
                    f"Timing: load={t_load:.2f} ms, render={t_render:.2f} ms, save={t_save:.2f} ms"
                )


if __name__ == "__main__":
    main()
