"""Unified rendering interface for 3D Gaussian Splatting.

Integrates frustum culling, projection, tile binning, and rasterization.
"""

import time

import mlx.core as mx
import numpy as np

from .core import Camera, GaussianSet
from .projection import project_gaussians
from .rasterization import rasterize_gaussians
from .tile_binning import build_tile_bins


def cull_gaussians_frustum(
    gaussians: GaussianSet,
    camera: Camera,
    margin: float = 1.5,
    near_clip: float = 0.01,
    far_cutoff: float = 300000.0,
) -> tuple[GaussianSet, mx.array]:
    """Frustum culling: pre-filter Gaussians outside camera view.

    Reduces the number of Gaussians to process significantly before projection.
    Can reduce from ~1.18M to 30-50K depending on scene.

    Args:
        gaussians: Input Gaussian set
        camera: Camera parameters
        margin: FOV margin multiplier (default 1.5x, slightly wider)
        near_clip: Near clipping distance

    Returns:
        culled_gaussians: Filtered Gaussian set
        keep_mask: Boolean mask corresponding to original indices (for debugging)
    """
    # Transform to camera coordinate system
    positions_cam = (camera.w2c_R @ gaussians.positions.T).T + camera.w2c_t  # (N, 3)

    # Depth check (must be in front of camera)
    z = positions_cam[:, 2]
    in_front = z > near_clip

    # FOV calculation (tangent of half-angle)
    tan_fovx = camera.width / (2.0 * camera.fx)
    tan_fovy = camera.height / (2.0 * camera.fy)

    # Margin expansion considering Gaussian scale
    # Large Gaussians may be visible even outside FOV
    scales = mx.exp(gaussians.log_scales)  # (N, 3)
    if int(scales.shape[0]) == 0:
        # Empty Gaussian set
        return gaussians, mx.array([], dtype=mx.bool_)
    max_scale = mx.max(scales, axis=1)  # (N,) max scale per Gaussian

    # Add scale-based margin (convert to apparent size in camera space)
    scale_margin = max_scale / (z + 1e-6)  # Equivalent to projected apparent size

    # FOV check (with margin)
    x_limit = tan_fovx * margin * z + scale_margin * camera.fx
    y_limit = tan_fovy * margin * z + scale_margin * camera.fy

    x = positions_cam[:, 0]
    y = positions_cam[:, 1]

    in_fov_x = mx.abs(x) < x_limit
    in_fov_y = mx.abs(y) < y_limit

    # Far-distance culling (filter extremely far objects)
    not_too_far = z < far_cutoff

    # Combined mask
    keep_mask = in_front & in_fov_x & in_fov_y & not_too_far
    mx.eval(keep_mask)  # Force evaluation

    # Filter with mask (MLX doesn't have argwhere, use numpy)
    keep_mask_np = np.array(keep_mask)
    keep_indices_np = np.where(keep_mask_np)[0]

    if len(keep_indices_np) == 0:
        # All filtered out - return empty Gaussian set
        empty = mx.zeros((0,), dtype=mx.float32)
        return GaussianSet(
            positions=mx.zeros((0, 3), dtype=gaussians.positions.dtype),
            log_scales=mx.zeros((0, 3), dtype=gaussians.log_scales.dtype),
            quats=mx.zeros((0, 4), dtype=gaussians.quats.dtype),
            opacity=empty,
            sh=mx.zeros(
                (0, int(gaussians.sh.shape[1]), int(gaussians.sh.shape[2])),
                dtype=gaussians.sh.dtype,
            ),
        ), keep_mask

    keep_indices = mx.array(keep_indices_np, dtype=mx.int32)

    # Filter each attribute
    culled_gaussians = GaussianSet(
        positions=mx.take(gaussians.positions, keep_indices, axis=0),
        log_scales=mx.take(gaussians.log_scales, keep_indices, axis=0),
        quats=mx.take(gaussians.quats, keep_indices, axis=0),
        opacity=mx.take(gaussians.opacity, keep_indices, axis=0),
        sh=mx.take(gaussians.sh, keep_indices, axis=0),
    )

    return culled_gaussians, keep_mask


def render_gaussians(
    gaussians: GaussianSet,
    camera: Camera,
    background: tuple[float, float, float] = (0.0, 0.0, 0.0),
    projection_algorithm: str = "fast",
    tile_algorithm: str = "global",
    raster_algorithm: str = "metal",
    tile_size: tuple[int, int] = (16, 16),
    verbose: bool = False,
    use_culling: bool = True,
    **kwargs,
) -> mx.array:
    """Unified 3D Gaussian Splatting rendering pipeline.

    Args:
        gaussians: 3D Gaussian set
        camera: Camera parameters
        background: Background color (R, G, B)
        projection_algorithm: Projection algorithm name
            - "fast": Fast component-wise calculation (default, recommended)
            - "standard": Matrix multiplication based implementation
        tile_algorithm: Tile binning algorithm ("global" only)
        raster_algorithm: Rasterization algorithm
            - "naive": Sequential per-tile processing (debug/validation)
            - "batch": vmap+einsum parallel processing (pure MLX fast version)
            - "metal": Metal kernel (production best, default)
        use_culling: Enable frustum culling (default True, significant speedup)
        verbose: Enable detailed timing output

    Returns:
        Rendered image (H, W, 3) with values in [0, 1]
    """
    n_total = len(gaussians)
    tx, ty = tile_size
    original_width, original_height = camera.width, camera.height

    # Pad image size to tile size multiples (avoid edge tile artifacts)
    padded_width = ((original_width + tx - 1) // tx) * tx
    padded_height = ((original_height + ty - 1) // ty) * ty
    needs_crop = (padded_width != original_width) or (padded_height != original_height)

    if needs_crop:
        # Create camera for padded size (adjust optical center)
        camera = Camera(
            width=padded_width,
            height=padded_height,
            fx=camera.fx,
            fy=camera.fy,
            cx=camera.cx + (padded_width - original_width) / 2,
            cy=camera.cy + (padded_height - original_height) / 2,
            R_c2w=camera.R_c2w,
            t_c2w=camera.t_c2w,
        )

    # Extract kwargs
    clip_thresh = kwargs.get("clip_thresh", 0.01)
    sh_degree = kwargs.get("sh_degree")
    far_cutoff = kwargs.get("far_cutoff", 300000.0)

    # 0. Frustum culling (optional)
    t_cull_start = time.perf_counter()
    if use_culling:
        gaussians, _keep_mask = cull_gaussians_frustum(gaussians, camera, far_cutoff=far_cutoff)
        n_culled = len(gaussians)
    else:
        n_culled = n_total
    t_cull_end = time.perf_counter()

    # 1. Projection
    t0 = time.perf_counter()
    projected = project_gaussians(
        gaussians,
        camera,
        clip_thresh=clip_thresh,
        algorithm=projection_algorithm,
        sh_degree=sh_degree,
        far_cutoff=far_cutoff,
    )
    # Evaluate projection results (for accurate timing)
    mx.eval(
        projected.xys,
        projected.depths,
        projected.aabb_extents,
        projected.valid_mask,
        projected.conic,
        projected.opacity,
        projected.color,
    )
    t1 = time.perf_counter()

    # 2. Tile binning
    tile_bins = build_tile_bins(
        projected,
        camera.width,
        camera.height,
        tile_size=tile_size,
        algorithm=tile_algorithm,
        verbose=verbose,
    )
    # Evaluate binning results
    mx.eval(tile_bins.gauss_ids_sorted, tile_bins.tile_ids_sorted, tile_bins.starts, tile_bins.ends)
    t2 = time.perf_counter()

    # 3. Rasterization
    image = rasterize_gaussians(
        projected,
        tile_bins,
        camera,
        background,
        tile_size=tile_size,
        algorithm=raster_algorithm,
        verbose=verbose,
        **kwargs,  # Pass additional parameters
    )
    t3 = time.perf_counter()

    # Crop to original size if padded
    if needs_crop:
        # Crop from center
        x_offset = (padded_width - original_width) // 2
        y_offset = (padded_height - original_height) // 2
        image = image[
            y_offset : y_offset + original_height, x_offset : x_offset + original_width, :
        ]

    if verbose:
        cull_ms = (t_cull_end - t_cull_start) * 1000.0
        project_ms = (t1 - t0) * 1000.0
        bin_ms = (t2 - t1) * 1000.0
        raster_ms = (t3 - t2) * 1000.0
        total_ms = (t3 - t_cull_start) * 1000.0
        cull_ratio = (1.0 - n_culled / n_total) * 100.0 if n_total > 0 else 0.0
        print(
            f"Timing (renderer): cull={cull_ms:.2f} ms ({n_total:,}→{n_culled:,}, -{cull_ratio:.1f}%), "
            f"project={project_ms:.2f} ms, bin={bin_ms:.2f} ms, raster={raster_ms:.2f} ms, total={total_ms:.2f} ms"
        )

    return mx.clip(image, 0.0, 1.0)
