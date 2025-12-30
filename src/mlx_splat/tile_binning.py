"""MLX-optimized tile binning for efficient rasterization."""

import time

import mlx.core as mx
import numpy as np

from .core import ProjectedGaussians, TileBins

# ----------------------------
#  Internal Utilities
# ----------------------------


def _assemble_bins(
    width: int,
    height: int,
    tx: int,
    ty: int,
    gauss_ids_mx: mx.array,
    tile_ids_mx: mx.array,
    depths_mx: mx.array,
) -> TileBins:
    """Build tile bins directly from MLX arrays.

    Optimizations:
    - No NumPy conversion needed (input already MLX arrays)
    - Uses GPU argsort with 32-bit composite keys
    - Only starts/ends computation uses NumPy (requires unique/index operations)
    """
    tile_width = (width + tx - 1) // tx
    tile_height = (height + ty - 1) // ty
    total_tiles = tile_width * tile_height

    num_pairs = int(gauss_ids_mx.shape[0])
    if num_pairs == 0:
        return TileBins(
            gauss_ids_sorted=mx.array([], dtype=mx.int32),
            tile_ids_sorted=mx.array([], dtype=mx.int32),
            starts=mx.full((total_tiles,), -1, dtype=mx.int32),
            ends=mx.full((total_tiles,), -1, dtype=mx.int32),
        )

    # Sort with 32-bit composite keys (fallback to 64-bit for many tiles)
    use_32bit_keys = total_tiles <= 65535

    if use_32bit_keys:
        # Quantize depth (computed in MLX)
        dmin = mx.min(depths_mx)
        dmax = mx.max(depths_mx)
        mx.eval(dmin, dmax)  # Evaluate to get values

        dmin_val = float(dmin.item())
        dmax_val = float(dmax.item())

        if dmax_val <= dmin_val + 1e-6:
            depth_q = mx.zeros(depths_mx.shape, dtype=mx.uint32)
        else:
            scale = 65535.0 / (dmax_val - dmin_val)
            depth_q = mx.clip(((depths_mx - dmin_val) * scale + 0.5).astype(mx.uint32), 0, 65535)

        # Composite key: (tile_id<<16) | depth_q
        combined_keys = (tile_ids_mx.astype(mx.uint32) << 16) | depth_q

        # GPU argsort
        order_mx = mx.argsort(combined_keys)
        gauss_ids_sorted_mx = mx.take(gauss_ids_mx, order_mx, axis=0)
        tile_ids_sorted_mx = mx.take(tile_ids_mx, order_mx, axis=0)
    else:
        # 64-bit key fallback to CPU (NumPy conversion needed)
        gauss_ids_np = np.array(gauss_ids_mx, dtype=np.int32)
        tile_ids_np = np.array(tile_ids_mx, dtype=np.int32)
        depths_np = np.array(depths_mx, dtype=np.float32)

        depth_bits = depths_np.view(np.uint32)
        combined_keys64 = (tile_ids_np.astype(np.uint64) << 32) | depth_bits.astype(np.uint64)

        order = np.argsort(combined_keys64, kind="stable")
        gauss_ids_sorted_mx = mx.array(gauss_ids_np[order], dtype=mx.int32)
        tile_ids_sorted_mx = mx.array(tile_ids_np[order], dtype=mx.int32)

    # Start/end per tile (uses NumPy for unique computation)
    mx.eval(tile_ids_sorted_mx)  # Evaluate before NumPy conversion
    tile_ids_sorted_np = np.array(tile_ids_sorted_mx)

    starts_np = np.full(total_tiles, -1, dtype=np.int32)
    ends_np = np.full(total_tiles, -1, dtype=np.int32)
    if len(tile_ids_sorted_np) > 0:
        uniq, first, cnts = np.unique(tile_ids_sorted_np, return_index=True, return_counts=True)
        starts_np[uniq] = first.astype(np.int32)
        ends_np[uniq] = (first + cnts).astype(np.int32)

    return TileBins(
        gauss_ids_sorted=gauss_ids_sorted_mx,
        tile_ids_sorted=tile_ids_sorted_mx,
        starts=mx.array(starts_np),
        ends=mx.array(ends_np),
    )


# ----------------------------
#  Metal: (gaussian, tile) pair generation kernel
# ----------------------------

_metal_gen_pairs_kernel = None


def _get_metal_gen_pairs_kernel():
    global _metal_gen_pairs_kernel
    if _metal_gen_pairs_kernel is not None:
        return _metal_gen_pairs_kernel

    GEN_PAIRS_SRC = r"""
    // 1 thread per gaussian; expands its tile-rectangle into pairs
    const uint gid = thread_position_in_grid.x;

    // Inputs are bound by name via MLX metal_kernel
    // tmin_x, tmax_x, tmin_y, tmax_y: int32 per-gaussian tile bounds
    // valid_idx: int32 mapping to original gaussian id
    // offsets: int32 start offset in the flat outputs for each gaussian
    // tile_width: uint32 number of tiles per row
    // depths_all: float32 depth per original gaussian id
    // Outputs: out_tile_ids (int32), out_gauss_ids (int32), out_depths (float32)

    int tx0 = tmin_x[gid];
    int tx1 = tmax_x[gid];
    int ty0 = tmin_y[gid];
    int ty1 = tmax_y[gid];
    int gindex = valid_idx[gid];
    int base = offsets[gid];
    float gdepth = depths_all[gindex];

    int w = 0;
    for (int ty = ty0; ty < ty1; ++ty) {
        int row = ty * int(tile_width);
        for (int tx = tx0; tx < tx1; ++tx) {
            int tile_id = row + tx;
            int pos = base + w;
            out_tile_ids[pos] = tile_id;
            out_gauss_ids[pos] = gindex;
            out_depths[pos] = gdepth;
            ++w;
        }
    }
    """

    _metal_gen_pairs_kernel = mx.fast.metal_kernel(
        name="gen_pairs",
        input_names=[
            "tmin_x",
            "tmax_x",
            "tmin_y",
            "tmax_y",
            "valid_idx",
            "offsets",
            "tile_width",
            "depths_all",
        ],
        output_names=["out_tile_ids", "out_gauss_ids", "out_depths"],
        source=GEN_PAIRS_SRC,
    )
    return _metal_gen_pairs_kernel


def _generate_pairs_gpu(
    tmin_x: mx.array,
    tmax_x: mx.array,
    tmin_y: mx.array,
    tmax_y: mx.array,
    valid_idx: mx.array,
    offsets: mx.array,
    counts: mx.array,
    tile_width: int,
    depths_all: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    """Generate (gaussian, tile) pairs in batch with Metal kernel."""
    n_valid = int(valid_idx.shape[0])
    if n_valid == 0:
        return (
            mx.array([], dtype=mx.int32),
            mx.array([], dtype=mx.int32),
            mx.array([], dtype=mx.float32),
        )

    # Validate/convert input dtypes if needed
    tmin_x = tmin_x.astype(mx.int32)
    tmax_x = tmax_x.astype(mx.int32)
    tmin_y = tmin_y.astype(mx.int32)
    tmax_y = tmax_y.astype(mx.int32)
    valid_idx = valid_idx.astype(mx.int32)
    offsets = offsets.astype(mx.int32)
    depths_all = depths_all.astype(mx.float32)
    tile_width_mx = mx.array(tile_width, dtype=mx.uint32)

    # Compute total number of pairs
    total_pairs = int(mx.sum(counts).item())
    if total_pairs == 0:
        return (
            mx.array([], dtype=mx.int32),
            mx.array([], dtype=mx.int32),
            mx.array([], dtype=mx.float32),
        )

    # Execute with specified output shapes
    kernel = _get_metal_gen_pairs_kernel()
    out_tile_ids, out_gauss_ids, out_depths = kernel(
        inputs=[
            tmin_x,
            tmax_x,
            tmin_y,
            tmax_y,
            valid_idx,
            offsets,
            tile_width_mx,
            depths_all,
        ],
        output_shapes=[(total_pairs,), (total_pairs,), (total_pairs,)],
        output_dtypes=[mx.int32, mx.int32, mx.float32],
        grid=(n_valid, 1, 1),
        threadgroup=(min(256, n_valid), 1, 1),
    )

    return out_tile_ids, out_gauss_ids, out_depths


# ----------------------------
#  Public API
# ----------------------------


def build_tile_bins(
    projected: ProjectedGaussians,
    width: int,
    height: int,
    tile_size: tuple[int, int] = (16, 16),
    algorithm: str = "global",
    verbose: bool = False,
) -> TileBins:
    """Unified tile binning interface.

    Args:
        projected: Projected Gaussians
        width: Image width
        height: Image height
        tile_size: Tile size (default 16x16)
        algorithm: Algorithm name ("global" only)
            - "global": GPU batch processing (default, recommended)
        verbose: Enable detailed output
    """
    if algorithm == "global":
        return _build_tile_bins_global(projected, width, height, tile_size, verbose)
    else:
        raise ValueError(f"Unknown tile binning algorithm: {algorithm}. Available: global")


# ----------------------------
#  Global Batch Sort (Recommended)
# ----------------------------


def _build_tile_bins_global(
    projected: ProjectedGaussians,
    width: int,
    height: int,
    tile_size: tuple[int, int] = (16, 16),
    verbose: bool = False,
) -> TileBins:
    """Fast version: generate all (gaussian, tile) pairs in batch, build bins with single sort.

    Maintains MLX arrays to minimize GPU-CPU sync.
    Uses AABB equivalent candidate generation (uses `aabb_extents` if available).
    Then sorts by (tile_id, depth) in batch and computes start/end per tile.
    """
    t_global_start = time.perf_counter()
    tx, ty = tile_size
    tile_width = (width + tx - 1) // tx
    tile_height = (height + ty - 1) // ty
    total_tiles = tile_width * tile_height

    # Get valid Gaussian indices (via numpy)
    t_valid_start = time.perf_counter()
    valid_mask_np = np.array(projected.valid_mask)
    valid_idx_np = np.where(valid_mask_np)[0].astype(np.int32)
    n_valid = len(valid_idx_np)
    valid_ms = (time.perf_counter() - t_valid_start) * 1000.0

    if n_valid == 0:
        return TileBins(
            gauss_ids_sorted=mx.array([], dtype=mx.int32),
            tile_ids_sorted=mx.array([], dtype=mx.int32),
            starts=mx.full((total_tiles,), -1, dtype=mx.int32),
            ends=mx.full((total_tiles,), -1, dtype=mx.int32),
        )

    # Get as MLX arrays (avoid GPU-CPU sync)
    t_gather_start = time.perf_counter()
    valid_idx_mx = mx.array(valid_idx_np, dtype=mx.int32)
    xys_mx = mx.take(projected.xys, valid_idx_mx, axis=0)
    depths_all_mx = projected.depths  # Keep all depths
    ext_mx = mx.take(projected.aabb_extents, valid_idx_mx, axis=0)
    gather_ms = (time.perf_counter() - t_gather_start) * 1000.0

    # Compute tile bounds (vectorized in MLX)
    t_bounds_start = time.perf_counter()
    x_mx = xys_mx[:, 0]
    y_mx = xys_mx[:, 1]
    rx_mx = ext_mx[:, 0]
    ry_mx = ext_mx[:, 1]

    margin = 3
    umin = (mx.floor(x_mx - rx_mx) - margin).astype(mx.int32)
    umax = (mx.ceil(x_mx + rx_mx) + margin).astype(mx.int32)
    vmin = (mx.floor(y_mx - ry_mx) - margin).astype(mx.int32)
    vmax = (mx.ceil(y_mx + ry_mx) + margin).astype(mx.int32)

    umin = mx.maximum(umin, 0)
    vmin = mx.maximum(vmin, 0)
    umax = mx.minimum(umax, width)
    vmax = mx.minimum(vmax, height)

    tmin_x = mx.maximum(umin // tx, 0).astype(mx.int32)
    tmax_x = mx.minimum((umax - 1) // tx + 1, tile_width).astype(mx.int32)
    tmin_y = mx.maximum(vmin // ty, 0).astype(mx.int32)
    tmax_y = mx.minimum((vmax - 1) // ty + 1, tile_height).astype(mx.int32)
    mx.eval(tmin_x, tmax_x, tmin_y, tmax_y)  # Evaluate bounds
    bounds_ms = (time.perf_counter() - t_bounds_start) * 1000.0

    # Count computation (complete in MLX, no NumPy conversion)
    t_count_start = time.perf_counter()
    cnt_x = mx.maximum(tmax_x - tmin_x, 0)
    cnt_y = mx.maximum(tmax_y - tmin_y, 0)
    counts_mx = (cnt_x * cnt_y).astype(mx.int32)

    # Offset computation also in MLX (cumsum) - compute total simultaneously
    total_pairs_mx = mx.sum(counts_mx)
    offsets_mx = mx.concatenate([mx.array([0], dtype=mx.int32), mx.cumsum(counts_mx[:-1])])
    mx.eval(total_pairs_mx, offsets_mx)  # Single eval for both
    total_pairs = int(total_pairs_mx.item())
    count_ms = (time.perf_counter() - t_count_start) * 1000.0

    if total_pairs == 0:
        return TileBins(
            gauss_ids_sorted=mx.array([], dtype=mx.int32),
            tile_ids_sorted=mx.array([], dtype=mx.int32),
            starts=mx.full((total_tiles,), -1, dtype=mx.int32),
            ends=mx.full((total_tiles,), -1, dtype=mx.int32),
        )

    # Batch pair generation on GPU (pass MLX arrays directly)
    t_pairs_start = time.perf_counter()
    tile_ids_mx, gauss_ids_mx, depths_mx = _generate_pairs_gpu(
        tmin_x,
        tmax_x,
        tmin_y,
        tmax_y,
        valid_idx_mx,
        offsets_mx,
        counts_mx,
        tile_width,
        depths_all_mx,
    )
    pairs_ms = (time.perf_counter() - t_pairs_start) * 1000.0

    # Assemble (includes depth sorting within tiles)
    t_asm_start = time.perf_counter()
    bins = _assemble_bins(width, height, tx, ty, gauss_ids_mx, tile_ids_mx, depths_mx)
    asm_ms = (time.perf_counter() - t_asm_start) * 1000.0

    if verbose:
        total_ms = (time.perf_counter() - t_global_start) * 1000.0
        print(
            f"  Binning(global): valid={valid_ms:.2f} ms, gather={gather_ms:.2f} ms, bounds={bounds_ms:.2f} ms, "
            f"count={count_ms:.2f} ms, pairs_gpu={pairs_ms:.2f} ms, assemble={asm_ms:.2f} ms, "
            f"total_pairs={total_pairs}, total={total_ms:.2f} ms"
        )

    return bins


# ----------------------------
#  Get Tile Contents
# ----------------------------


def get_tile_gaussians(
    tile_bins: TileBins, projected: ProjectedGaussians, tile_id: int
) -> dict[str, mx.array]:
    """Get Gaussian data for specified tile (MLX optimized)."""
    start_idx = int(tile_bins.starts[tile_id])
    end_idx = int(tile_bins.ends[tile_id])

    if start_idx == -1 or start_idx >= end_idx:
        return {
            "xys": mx.array([]).reshape(0, 2),
            "conic": mx.array([]).reshape(0, 3),
            "opacity": mx.array([]),
            "color": mx.array([]).reshape(0, 3),
            "depths": mx.array([]),
            "count": mx.array(0, dtype=mx.int32),
        }

    gauss_indices = mx.take(tile_bins.gauss_ids_sorted, mx.arange(start_idx, end_idx), axis=0)

    tile_xys = mx.take(projected.xys, gauss_indices, axis=0)
    tile_conic = mx.take(projected.conic, gauss_indices, axis=0)
    tile_opacity = mx.take(projected.opacity, gauss_indices, axis=0)
    tile_color = mx.take(projected.color, gauss_indices, axis=0)
    tile_depths = mx.take(projected.depths, gauss_indices, axis=0)

    count: int = len(gauss_indices)
    return {
        "xys": tile_xys,
        "conic": tile_conic,
        "opacity": tile_opacity,
        "color": tile_color,
        "depths": tile_depths,
        "count": mx.array(count, dtype=mx.int32),
    }
