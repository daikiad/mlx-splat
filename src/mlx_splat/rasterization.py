"""MLX rasterization implementation.

Algorithm switching via Protocol + Registry pattern:
- naive: Sequential per-tile processing (debug/validation)
- batch: vmap+einsum parallel processing (pure MLX fast version)
- metal: Metal kernel (production best)
"""

import time
from typing import Any, Protocol

import mlx.core as mx
import numpy as np
from tqdm import tqdm

from .core import Camera, ProjectedGaussians, TileBins
from .tile_binning import get_tile_gaussians

# =============================================================================
# Protocol: Rasterization Algorithm Interface Definition
# =============================================================================


class RasterizationAlgorithm(Protocol):
    """Protocol for rasterization algorithms.

    All rasterization implementations must follow this signature.
    """

    def __call__(
        self,
        projected: ProjectedGaussians,
        tile_bins: TileBins,
        camera: Camera,
        background: tuple[float, float, float],
        tile_size: tuple[int, int],
        verbose: bool,
        **kwargs: Any,
    ) -> mx.array: ...


# =============================================================================
# Metal Kernel Source Code
# =============================================================================

# Metal kernel (MLX wraps as kernel function automatically)
SPLAT_TILE_FWD_SRC = r"""
// Thread indices (use global id to derive tile and pixel ids)
const uint P = tx * ty;
const uint gtid = thread_position_in_grid.x;            // global thread id
const uint tile_id = gtid / P;                          // which tile
const uint pid     = gtid % P;                          // pixel within tile

// Safety (should not trigger if grid and threadgroup sizes are correct)
if (pid >= P) return;

// Aliases with explicit packing (avoid float3 alignment issues)
const device float2* xy_ptr = (const device float2*)gauss_xy;
const device float*  conic_ptr = (const device float*)gauss_conic;   // packed as [q11,q12,q22]
const device float*  opacity_ptr = (const device float*)gauss_opacity;
const device float*  color_ptr = (const device float*)gauss_color;   // packed as [r,g,b]

// Get tile origin (stored as flat array)
const uint x0 = tile_origin[tile_id * 2];
const uint y0 = tile_origin[tile_id * 2 + 1];
const uint px = pid % tx;
const uint py = pid / tx;

// Check image bounds first
const uint img_x = x0 + px;
const uint img_y = y0 + py;

// If out of bounds, write background and return early
if (img_x >= width || img_y >= height) {
    const uint out_idx = (tile_id * P + pid) * 3;
    out_rgb[out_idx + 0] = bg_color[0];
    out_rgb[out_idx + 1] = bg_color[1];
    out_rgb[out_idx + 2] = bg_color[2];
    return;
}

// Pixel center coordinates
const float x = float(img_x) + 0.5f;
const float y = float(img_y) + 0.5f;

// Get Gaussian range for this tile
const uint gstart = tile_gstart[tile_id];
const uint gcount = tile_gcount[tile_id];

float T = 1.0f;
float3 C = float3(0.0f);

// Front-to-back composition with early exit
for (uint k = 0; k < gcount; ++k) {
    const uint idx = gstart + k;
    const float2 mu = xy_ptr[idx];
    const float q11 = conic_ptr[idx * 3 + 0];
    const float q12 = conic_ptr[idx * 3 + 1];
    const float q22 = conic_ptr[idx * 3 + 2];
    const float op  = opacity_ptr[idx];
    const float r   = color_ptr[idx * 3 + 0];
    const float g   = color_ptr[idx * 3 + 1];
    const float b   = color_ptr[idx * 3 + 2];
    const float3 col = float3(r, g, b);

    // Robustness: skip non-finite inputs
    if (!isfinite(mu.x) || !isfinite(mu.y) || !isfinite(q11) || !isfinite(q12) || !isfinite(q22) || !isfinite(op)) {
        continue;
    }
    const float dx = x - mu.x;
    const float dy = y - mu.y;
    const float sigma = 0.5f * (q11*dx*dx + 2.0f*q12*dx*dy + q22*dy*dy);

    // Skip gaussians that are too far away (match standard implementation)
    if (sigma > sigma_cut) continue;

    float a = max(0.0f, op) * exp(-sigma);
    a = min(0.999f, a);

    C += T * a * col;
    T *= (1.0f - a);

    if (T < eps) break;  // Early termination
}

// Add background color
C.x += T * bg_color[0];
C.y += T * bg_color[1];
C.z += T * bg_color[2];

// Write to output (stored as separate RGB values)
const uint out_idx = (tile_id * P + pid) * 3;
out_rgb[out_idx + 0] = C.x;
out_rgb[out_idx + 1] = C.y;
out_rgb[out_idx + 2] = C.z;
"""


# Threadgroup memory optimized version
SPLAT_TILE_FWD_OPTIMIZED_SRC = r"""
// Constants defined outside
#define CHUNK_SIZE 128

// Thread indices (use global id)
const uint P = tx * ty;
const uint gtid = thread_position_in_grid.x;
const uint tile_id = gtid / P;
const uint pid     = gtid % P;
const uint tid_flat = thread_index_in_threadgroup;
const uint tg_size = tx * ty;  // Total threads in threadgroup

if (pid >= P) return;

// Direct access without address space casting
// Use the original buffer parameters directly to avoid address space issues

// Threadgroup shared memory (packed)
threadgroup float2 shared_xy[CHUNK_SIZE];
threadgroup float  shared_q11[CHUNK_SIZE];
threadgroup float  shared_q12[CHUNK_SIZE];
threadgroup float  shared_q22[CHUNK_SIZE];
threadgroup float  shared_opacity[CHUNK_SIZE];
threadgroup float  shared_col_r[CHUNK_SIZE];
threadgroup float  shared_col_g[CHUNK_SIZE];
threadgroup float  shared_col_b[CHUNK_SIZE];

// Get tile origin (stored as flat array)
const uint x0 = tile_origin[tile_id * 2];
const uint y0 = tile_origin[tile_id * 2 + 1];
const uint px = pid % tx;
const uint py = pid / tx;

// Check image bounds first
const uint img_x = x0 + px;
const uint img_y = y0 + py;

// If out of bounds, write background and return early
if (img_x >= width || img_y >= height) {
    const uint out_idx = (tile_id * P + pid) * 3;
    out_rgb[out_idx + 0] = bg_color[0];
    out_rgb[out_idx + 1] = bg_color[1];
    out_rgb[out_idx + 2] = bg_color[2];
    return;
}

const float x = float(img_x) + 0.5f;
const float y = float(img_y) + 0.5f;

const uint gstart = tile_gstart[tile_id];
const uint gcount = tile_gcount[tile_id];

float T = 1.0f;
float3 C = float3(0.0f);
bool early_exit = false;

// Process in chunks
// IMPORTANT: All threads must reach ALL barriers, so we cannot use early_exit
// in the outer loop condition. Instead, threads skip processing but still
// participate in barriers.
for (uint chunk_start = 0; chunk_start < gcount; chunk_start += CHUNK_SIZE) {
    const uint chunk_end = min(chunk_start + CHUNK_SIZE, gcount);
    const uint chunk_size = chunk_end - chunk_start;

    // Cooperative loading into shared memory (direct buffer access)
    // All threads participate in loading regardless of early_exit
    for (uint i = tid_flat; i < chunk_size; i += tg_size) {
        const uint idx = gstart + chunk_start + i;
        // Direct access to avoid address space casting issues
        shared_xy[i] = float2(gauss_xy[idx * 2], gauss_xy[idx * 2 + 1]);
        shared_q11[i] = gauss_conic[idx * 3 + 0];
        shared_q12[i] = gauss_conic[idx * 3 + 1];
        shared_q22[i] = gauss_conic[idx * 3 + 2];
        shared_opacity[i] = gauss_opacity[idx];
        shared_col_r[i] = gauss_color[idx * 3 + 0];
        shared_col_g[i] = gauss_color[idx * 3 + 1];
        shared_col_b[i] = gauss_color[idx * 3 + 2];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Process chunk - only if not early_exit
    if (!early_exit) {
        for (uint k = 0; k < chunk_size; ++k) {
            const float2 mu = shared_xy[k];
            const float q11 = shared_q11[k];
            const float q12 = shared_q12[k];
            const float q22 = shared_q22[k];
            const float op  = shared_opacity[k];
            const float3 col = float3(shared_col_r[k], shared_col_g[k], shared_col_b[k]);

            // Robustness: skip non-finite inputs
            if (!isfinite(mu.x) || !isfinite(mu.y) || !isfinite(q11) || !isfinite(q12) || !isfinite(q22) || !isfinite(op)) {
                continue;
            }
            const float dx = x - mu.x;
            const float dy = y - mu.y;
            const float sigma = 0.5f * (q11*dx*dx + 2.0f*q12*dx*dy + q22*dy*dy);

            // Skip gaussians that are too far away (match standard implementation)
            if (sigma > sigma_cut) continue;

            float a = max(0.0f, op) * exp(-sigma);
            a = min(0.999f, a);

            C += T * a * col;
            T *= (1.0f - a);

            if (T < eps || !isfinite(T) || !isfinite(C.x) || !isfinite(C.y) || !isfinite(C.z)) {
                early_exit = true;
                break;  // Break inner loop, but continue to barrier
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
}

C.x += T * bg_color[0];
C.y += T * bg_color[1];
C.z += T * bg_color[2];

const uint out_idx = (tile_id * P + pid) * 3;
out_rgb[out_idx + 0] = C.x;
out_rgb[out_idx + 1] = C.y;
out_rgb[out_idx + 2] = C.z;
"""


# =============================================================================
# Metal Implementation
# =============================================================================


def _build_selected_ids_fast(
    gauss_ids_sorted: np.ndarray,
    starts: np.ndarray,
    clamp_counts: np.ndarray,
    total: int,
) -> np.ndarray:
    """Vectorized selected_ids construction (fast path without Top-K).

    Copies Gaussian IDs from each tile to a concatenated buffer.
    Uses Python loop but NumPy slice-copy optimization applies.
    """
    selected_ids = np.empty(total, dtype=np.int32)
    num_tiles = len(starts)

    # Prefix sum of output positions (tile_gstarts)
    dst_starts = np.zeros(num_tiles, dtype=np.int64)
    if num_tiles > 0:
        dst_starts[1:] = np.cumsum(clamp_counts[:-1])

    # Copy data from each tile
    for t in range(num_tiles):
        c = int(clamp_counts[t])
        if c <= 0:
            continue
        s = int(starts[t])
        d = int(dst_starts[t])
        selected_ids[d : d + c] = gauss_ids_sorted[s : s + c]

    return selected_ids


class MetalRasterizer:
    """MLX Metal kernel rasterizer."""

    def __init__(self, optimized: bool = False):
        """Compile Metal kernel.

        Args:
            optimized: Use Threadgroup memory optimized version.
        """
        self.optimized = optimized

        if optimized:
            source = SPLAT_TILE_FWD_OPTIMIZED_SRC
            name = "splat_tile_fwd_optimized"
        else:
            source = SPLAT_TILE_FWD_SRC
            name = "splat_tile_fwd"

        # JIT compile Metal kernel
        self.kernel = mx.fast.metal_kernel(
            name=name,
            input_names=[
                "gauss_xy",
                "gauss_conic",
                "gauss_opacity",
                "gauss_color",
                "tile_origin",
                "tile_gstart",
                "tile_gcount",
                "tx",
                "ty",
                "width",
                "height",
                "sigma_cut",
                "eps",
                "bg_color",
            ],
            output_names=["out_rgb"],
            source=source,
        )

        print(f"✅ Metal kernel compiled: {name}")

    def prepare_tile_data(
        self,
        projected: ProjectedGaussians,
        tile_bins: TileBins,
        tile_width: int,
        tile_height: int,
        max_gaussians_per_tile: int = 4000,
        tx: int = 16,
        ty: int = 16,
    ) -> dict[str, mx.array]:
        """Prepare tile data in concatenated buffer format (batch optimized version).

        Returns:
            Concatenated Gaussian data and start/count for each tile
        """
        num_tiles = tile_width * tile_height

        # 1) Tile starts/ends/counts (lightweight processing with NumPy)
        starts = np.array(tile_bins.starts, dtype=np.int64)
        ends = np.array(tile_bins.ends, dtype=np.int64)
        valid = starts >= 0
        counts = np.where(valid, ends - starts, 0)
        clamp_counts = np.minimum(counts, max_gaussians_per_tile).astype(np.int64)

        # Check if Top-K selection is needed
        need_topk = counts > max_gaussians_per_tile
        num_need_topk = int(need_topk.sum())

        # 2) Fast path: Top-K selection not needed
        if num_need_topk == 0:
            # Calculate actual total count used
            total = int(clamp_counts.sum())

            if total > 0:
                # Start positions for each tile (in output buffer)
                tile_gstarts_np = np.zeros(num_tiles, dtype=np.int64)
                if num_tiles > 0:
                    tile_gstarts_np[1:] = np.cumsum(clamp_counts[:-1])

                # Fast selected_ids construction (NumPy loop is fastest)
                gauss_ids_sorted_np = np.array(tile_bins.gauss_ids_sorted, dtype=np.int32)
                selected_ids = _build_selected_ids_fast(
                    gauss_ids_sorted_np, starts, clamp_counts, total
                )

                # Batch retrieval with MLX
                sel_mx = mx.array(selected_ids, dtype=mx.int32)
                gauss_xy = mx.take(projected.xys, sel_mx, axis=0)
                gauss_conic = mx.take(projected.conic, sel_mx, axis=0)
                gauss_opacity = mx.take(projected.opacity, sel_mx, axis=0)
                if gauss_opacity.ndim > 1:
                    gauss_opacity = gauss_opacity.squeeze(-1)
                gauss_color = mx.take(projected.color, sel_mx, axis=0)
            else:
                tile_gstarts_np = np.zeros(num_tiles, dtype=np.int64)
                gauss_xy = mx.zeros((1, 2), dtype=mx.float32)
                gauss_conic = mx.zeros((1, 3), dtype=mx.float32)
                gauss_opacity = mx.zeros((1,), dtype=mx.float32)
                gauss_color = mx.zeros((1, 3), dtype=mx.float32)
        else:
            # Top-K selection needed for some tiles (traditional path)
            tile_gstarts_np = np.zeros(num_tiles, dtype=np.int64)
            if num_tiles > 0:
                tile_gstarts_np[1:] = np.cumsum(clamp_counts[:-1])
            total = int(clamp_counts.sum())

            if total > 0:
                gauss_ids_sorted = np.array(tile_bins.gauss_ids_sorted, dtype=np.int32)
                selected_ids = np.empty(total, dtype=np.int32)
                write_ptr = 0

                for t in range(num_tiles):
                    c = int(clamp_counts[t])
                    if c <= 0:
                        continue
                    s = int(starts[t])
                    count_full = int(counts[t])

                    if count_full <= max_gaussians_per_tile:
                        selected_ids[write_ptr : write_ptr + c] = gauss_ids_sorted[s : s + c]
                    else:
                        # Top-K by approximate contribution at tile center
                        tile_slice = gauss_ids_sorted[s : s + count_full]
                        tx_idx = t % tile_width
                        ty_idx = t // tile_width
                        center_x = float(tx_idx * tx + tx * 0.5)
                        center_y = float(ty_idx * ty + ty * 0.5)
                        tile_ids_mx = mx.array(tile_slice, dtype=mx.int32)
                        tile_xy_mx = mx.take(projected.xys, tile_ids_mx, axis=0)
                        tile_conic_mx = mx.take(projected.conic, tile_ids_mx, axis=0)
                        tile_opacity_mx = mx.take(projected.opacity, tile_ids_mx, axis=0)
                        tile_depths_mx = mx.take(projected.depths, tile_ids_mx, axis=0)
                        if tile_opacity_mx.ndim > 1:
                            tile_opacity_mx = tile_opacity_mx.squeeze(-1)
                        dx = mx.array(center_x, dtype=mx.float32) - tile_xy_mx[:, 0]
                        dy = mx.array(center_y, dtype=mx.float32) - tile_xy_mx[:, 1]
                        sigma = 0.5 * (
                            tile_conic_mx[:, 0] * dx * dx
                            + 2.0 * tile_conic_mx[:, 1] * dx * dy
                            + tile_conic_mx[:, 2] * dy * dy
                        )
                        sigma = mx.minimum(sigma, 12.0)
                        scores = mx.maximum(0.0, tile_opacity_mx) * mx.exp(-sigma)
                        order_desc = mx.argsort(-scores)
                        top_k_idx = order_desc[:c]

                        # After Top-K selection, resort in depth order (maintain front-to-back)
                        selected_depths = tile_depths_mx[top_k_idx]
                        depth_order = mx.argsort(selected_depths)
                        top_idx_sorted = top_k_idx[depth_order]

                        chosen_mx = mx.take(tile_ids_mx, top_idx_sorted, axis=0)
                        chosen = np.array(chosen_mx, dtype=np.int32)
                        selected_ids[write_ptr : write_ptr + c] = chosen

                    write_ptr += c

                sel_mx = mx.array(selected_ids, dtype=mx.int32)
                gauss_xy = mx.take(projected.xys, sel_mx, axis=0)
                gauss_conic = mx.take(projected.conic, sel_mx, axis=0)
                gauss_opacity = mx.take(projected.opacity, sel_mx, axis=0)
                if gauss_opacity.ndim > 1:
                    gauss_opacity = gauss_opacity.squeeze(-1)
                gauss_color = mx.take(projected.color, sel_mx, axis=0)
            else:
                gauss_xy = mx.zeros((1, 2), dtype=mx.float32)
                gauss_conic = mx.zeros((1, 3), dtype=mx.float32)
                gauss_opacity = mx.zeros((1,), dtype=mx.float32)
                gauss_color = mx.zeros((1, 3), dtype=mx.float32)

        # 4) Tile origins (vectorized)
        tile_indices = np.arange(num_tiles, dtype=np.int32)
        tile_x_idx: np.ndarray = (tile_indices % tile_width).astype(np.int32)
        tile_y_idx: np.ndarray = (tile_indices // tile_width).astype(np.int32)
        tile_origins: np.ndarray = np.empty(num_tiles * 2, dtype=np.uint32)
        tile_origins[0::2] = (tile_x_idx * tx).astype(np.uint32)
        tile_origins[1::2] = (tile_y_idx * ty).astype(np.uint32)

        return {
            "gauss_xy": gauss_xy.astype(mx.float32),
            "gauss_conic": gauss_conic.astype(mx.float32),
            "gauss_opacity": gauss_opacity.astype(mx.float32),
            "gauss_color": gauss_color.astype(mx.float32),
            "tile_origin": mx.array(tile_origins, dtype=mx.uint32),
            "tile_gstart": mx.array(tile_gstarts_np, dtype=mx.uint32),
            "tile_gcount": mx.array(clamp_counts, dtype=mx.uint32),
        }

    def rasterize(
        self,
        tile_data: dict[str, mx.array],
        width: int,
        height: int,
        tile_size: tuple[int, int] = (16, 16),
        background: tuple[float, float, float] = (0.0, 0.0, 0.0),
        sigma_cut: float = 12.0,
        eps: float = 1e-3,
    ) -> mx.array:
        """Execute rasterization with Metal kernel.

        Returns:
            Rendered image
        """
        tx, ty = tile_size
        tile_width = (width + tx - 1) // tx
        tile_height = (height + ty - 1) // ty
        num_tiles = tile_width * tile_height
        P = tx * ty

        bg_color = mx.array(background, dtype=mx.float32)

        # Execute Metal kernel (1 thread = 1 pixel)
        total_threads = num_tiles * P
        flat_output = self.kernel(
            inputs=[
                tile_data["gauss_xy"],
                tile_data["gauss_conic"],
                tile_data["gauss_opacity"],
                tile_data["gauss_color"],
                tile_data["tile_origin"],
                tile_data["tile_gstart"],
                tile_data["tile_gcount"],
                mx.array(tx, dtype=mx.uint32),
                mx.array(ty, dtype=mx.uint32),
                mx.array(width, dtype=mx.uint32),
                mx.array(height, dtype=mx.uint32),
                mx.array(sigma_cut, dtype=mx.float32),
                mx.array(eps, dtype=mx.float32),
                bg_color,
            ],
            output_shapes=[(num_tiles * P, 3)],
            output_dtypes=[mx.float32],
            grid=(int(total_threads), 1, 1),
            threadgroup=(min(P, 256), 1, 1),
        )[0]

        # Reconstruct tile outputs into image
        image = mx.full((height, width, 3), bg_color, dtype=mx.float32)

        for tile_id in range(num_tiles):
            ty_idx = tile_id // tile_width
            tx_idx = tile_id % tile_width
            y0 = ty_idx * ty
            x0 = tx_idx * tx
            y1 = min(y0 + ty, height)
            x1 = min(x0 + tx, width)

            tile_pixels = flat_output[tile_id * P : (tile_id + 1) * P]
            tile_image = tile_pixels.reshape(ty, tx, 3)

            # Write to image
            tile_h = y1 - y0
            tile_w = x1 - x0
            image[y0:y1, x0:x1] = tile_image[:tile_h, :tile_w]

        return image


# Singleton instance management
_metal_rasterizer = None
_metal_rasterizer_optimized = None


def get_metal_rasterizer(optimized: bool = False) -> MetalRasterizer:
    """Get Metal rasterizer singleton."""
    global _metal_rasterizer, _metal_rasterizer_optimized

    if optimized:
        if _metal_rasterizer_optimized is None:
            _metal_rasterizer_optimized = MetalRasterizer(optimized=True)
        return _metal_rasterizer_optimized
    else:
        if _metal_rasterizer is None:
            _metal_rasterizer = MetalRasterizer(optimized=False)
        return _metal_rasterizer


def rasterize_gaussians_metal(
    projected: ProjectedGaussians,
    tile_bins: TileBins,
    camera: Camera,
    background: tuple[float, float, float] = (0.0, 0.0, 0.0),
    tile_size: tuple[int, int] = (16, 16),
    optimized: bool = False,
    max_gaussians_per_tile: int = 4000,
    verbose: bool = False,
    **kwargs,
) -> mx.array:
    """Ultra-fast rasterization with Metal kernel.

    Args:
        projected: Projected Gaussians
        tile_bins: Tile binning results
        camera: Camera parameters
        background: Background color
        tile_size: Tile dimensions
        optimized: Use Threadgroup memory optimized version.
        max_gaussians_per_tile: Max Gaussians per tile
        verbose: Enable debug output

    Returns:
        Rendered image
    """
    width, height = camera.width, camera.height
    tx, ty = tile_size
    tile_width = (width + tx - 1) // tx
    tile_height = (height + ty - 1) // ty

    if verbose:
        num_tiles = tile_width * tile_height
        print("Metal rasterization:")
        print(f"  Image: {width}x{height}")
        print(f"  Tiles: {tile_width}x{tile_height} = {num_tiles}")
        print(f"  Tile size: {tx}x{ty}")
        print(f"  Optimized: {optimized}")

    # Early check for empty scene
    if int(projected.xys.shape[0]) == 0:
        if verbose:
            print("  Empty scene detected, returning background")
        bg_color = mx.array(background)
        return mx.full((height, width, 3), bg_color)

    # Get Metal rasterizer
    rasterizer = get_metal_rasterizer(optimized)

    # Prepare tile data
    t0 = time.perf_counter()
    tile_data = rasterizer.prepare_tile_data(
        projected,
        tile_bins,
        tile_width,
        tile_height,
        max_gaussians_per_tile,
        tx,
        ty,
    )
    t_prepare_ms = (time.perf_counter() - t0) * 1000.0

    if verbose:
        total_gaussians = int(tile_data["gauss_xy"].shape[0])
        print(f"  Total gaussians in tiles: {total_gaussians}")

    # Also early return if tile data is empty
    if int(tile_data["gauss_xy"].shape[0]) == 0:
        if verbose:
            print("  No gaussians in tiles, returning background")
        bg_color = mx.array(background)
        return mx.full((height, width, 3), bg_color)

    # Execute rasterization
    t1 = time.perf_counter()
    image = rasterizer.rasterize(
        tile_data,
        width,
        height,
        tile_size,
        background,
        sigma_cut=kwargs.get("sigma_cut", 12.0),
        eps=kwargs.get("eps", 1e-3),
    )
    t_kernel_ms = (time.perf_counter() - t1) * 1000.0
    if verbose:
        # Average/max G counts
        try:
            g_counts_np = np.array(tile_data["tile_gcount"])
            avg_g = float(g_counts_np.mean())
            max_g = int(g_counts_np.max())
        except Exception:
            avg_g = max_g = -1
        print(f"  Timing: prepare={t_prepare_ms:.2f} ms, kernel+compose={t_kernel_ms:.2f} ms")
        if avg_g >= 0:
            print(f"  G per tile: avg={avg_g:.1f}, max={max_g}")

    return mx.clip(image, 0.0, 1.0)


# =============================================================================
# Internal compiled functions
# =============================================================================


@mx.compile
def _render_tiles_fixed(
    # Fixed shape: B=batch, P=tx*ty, G=TopK
    pixels_b_p2: mx.array,  # (B, P, 2)
    xys_b_g2: mx.array,  # (B, G, 2)
    conic_b_g3: mx.array,  # (B, G, 3)  # [q11,q12,q22]
    opacity_b_g: mx.array,  # (B, G)
    color_b_g3: mx.array,  # (B, G, 3)
    pixel_mask_b_p: mx.array,  # (B, P) # Outside edge tile = 0
    gauss_mask_b_g: mx.array,  # (B, G) # Padding = 0
    bg_color: mx.array,  # (3,)
    sigma_cut: float = 12.0,
) -> mx.array:
    """Ultra-fast kernel: process variable-length data with fixed shapes.

    Important optimizations:
    - Compute directly with einsum without creating (G,P,3)
    - cumprod in forward order along G axis
    - All fixed shapes for JIT cache hits
    """

    def render_one(pixels_p2, xys_g2, conic_g3, opacity_g, color_g3, p_mask_p, g_mask_g):
        # --- Construct geometry (G, P) via broadcasting (loop-free) ---
        d = pixels_p2[None, :, :] - xys_g2[:, None, :]  # (G,P,2)
        dx, dy = d[..., 0], d[..., 1]  # (G,P)

        q11, q12, q22 = conic_g3[:, 0:1], conic_g3[:, 1:2], conic_g3[:, 2:3]  # (G,1)
        sigma = 0.5 * (q11 * dx * dx + 2.0 * q12 * dx * dy + q22 * dy * dy)  # (G,P)

        # Zero contribution outside ellipse (cheap branch: limit exp with min)
        alpha = opacity_g[:, None] * mx.exp(-mx.minimum(sigma, sigma_cut))  # (G,P)
        alpha = mx.minimum(alpha * g_mask_g[:, None], 0.999).astype(mx.float32)

        # --- Forward-to-back ordered compositing (implement with cumprod only) ---
        T_incl = mx.cumprod(1.0 - alpha, axis=0)  # (G,P)
        T_before = mx.concatenate([mx.ones_like(T_incl[0:1, :]), T_incl[:-1, :]], axis=0)
        w = T_before * alpha  # (G,P)
        T_final = T_incl[-1, :]  # (P,)

        # --- Color composition (avoid creating (P, G, 3): use einsum) ---
        # C[p,3] = sum_g w[g,p] * color[g,3]
        C = mx.einsum("gp,gc->pc", w, color_g3)  # (P,3)
        C = C + T_final[:, None] * bg_color[None, :]

        # Invalidate padding pixels in edge tiles
        return mx.where(p_mask_p[:, None] > 0.5, C, 0.0)  # (P,3)

    # vmap over B. B/P/G all fixed per batch!
    f = mx.vmap(render_one, in_axes=(0, 0, 0, 0, 0, 0, 0))
    return f(
        pixels_b_p2,
        xys_b_g2,
        conic_b_g3,
        opacity_b_g,
        color_b_g3,
        pixel_mask_b_p,
        gauss_mask_b_g,
    )


def rasterize_tile_mlx_compiled(
    pixels: mx.array,
    gauss_xy: mx.array,
    gauss_conic: mx.array,
    gauss_opacity: mx.array,
    gauss_color: mx.array,
    bg_color: mx.array,
) -> mx.array:
    """Single tile rasterization (fast vectorized version)."""
    n_pixels: int = int(pixels.shape[0])
    n_gaussians: int = int(gauss_xy.shape[0])

    if n_gaussians == 0:
        return mx.broadcast_to(bg_color, (n_pixels, 3))

    # Distance computation
    dx = pixels[:, None, 0] - gauss_xy[None, :, 0]
    dy = pixels[:, None, 1] - gauss_xy[None, :, 1]

    # Gaussian weights
    sigma = 0.5 * (
        gauss_conic[:, 0] * dx * dx
        + 2.0 * gauss_conic[:, 1] * dx * dy
        + gauss_conic[:, 2] * dy * dy
    )

    # Skip gaussians that are too far away (sigma > 12.0)
    valid_mask = sigma <= 12.0
    sigma_clipped = mx.where(valid_mask, sigma, 0.0)  # Set invalid to 0 for exp calculation
    gauss_weights = mx.where(valid_mask, mx.exp(-sigma_clipped), 0.0)

    # Alpha blending
    # Fix gauss_opacity shape: (n_gaussians, 1) -> (n_gaussians,)
    gauss_opacity_flat = gauss_opacity.squeeze(-1) if gauss_opacity.ndim > 1 else gauss_opacity
    alphas = gauss_opacity_flat[None, :] * gauss_weights
    alphas = mx.clip(alphas, 0.0, 0.999)

    transmittance = mx.cumprod(1.0 - alphas, axis=1)

    ones = mx.ones((n_pixels, 1))
    if n_gaussians > 1:
        transmittance_shifted = mx.concatenate([ones, transmittance[:, :-1]], axis=1)
    else:
        transmittance_shifted = ones

    contributions = alphas * transmittance_shifted

    pixel_colors = mx.sum(contributions[:, :, None] * gauss_color[None, :, :], axis=1)

    final_transmittance = transmittance[:, -1] if n_gaussians > 0 else mx.ones(n_pixels)

    pixel_colors = pixel_colors + final_transmittance[:, None] * bg_color[None, :]

    return pixel_colors


# =============================================================================
# Public API
# =============================================================================


def rasterize_gaussians(
    projected: ProjectedGaussians,
    tile_bins: TileBins,
    camera: Camera,
    background: tuple[float, float, float] = (0.0, 0.0, 0.0),
    tile_size: tuple[int, int] = (16, 16),
    verbose: bool = False,
    algorithm: str = "metal",
    **kwargs,
) -> mx.array:
    """Unified rasterization interface for 3D Gaussian Splatting.

    Args:
        projected: Projected Gaussians
        tile_bins: Tile binning results
        camera: Camera parameters
        background: Background color
        tile_size: Tile dimensions
        verbose: Enable verbose output
        algorithm: Algorithm name (see RASTERIZATION_ALGORITHMS.keys())
        **kwargs: Algorithm-specific parameters

    Available algorithms:
        - "naive": Sequential per-tile processing (debug/validation)
        - "batch": vmap+einsum parallel processing (pure MLX fast version)
        - "metal": Metal kernel (production best, default)
    """
    if algorithm not in RASTERIZATION_ALGORITHMS:
        available = list(RASTERIZATION_ALGORITHMS.keys())
        raise ValueError(f"Unknown rasterization algorithm: {algorithm}. Available: {available}")
    return RASTERIZATION_ALGORITHMS[algorithm](
        projected, tile_bins, camera, background, tile_size, verbose, **kwargs
    )


# =============================================================================
# Algorithm Implementations
# =============================================================================


def _rasterize_naive(
    projected: ProjectedGaussians,
    tile_bins: TileBins,
    camera: Camera,
    background: tuple[float, float, float] = (0.0, 0.0, 0.0),
    tile_size: tuple[int, int] = (16, 16),
    verbose: bool = False,
    **kwargs,
) -> mx.array:
    """Naive rasterization: sequential per-tile processing.

    Simplest implementation. Use as reference for debug/validation.
    """
    width, height = camera.width, camera.height
    tx, ty = tile_size
    tile_width = (width + tx - 1) // tx
    tile_height = (height + ty - 1) // ty

    bg_color = mx.array(background)

    image = mx.zeros((height, width, 3))

    total_tiles = tile_width * tile_height
    processed_tiles = 0
    max_gaussians_per_tile = 0  # For statistics (initialize regardless of verbose)

    if verbose:
        pbar = tqdm(total=total_tiles, desc="Rasterizing (naive)")

    # Process each tile
    for tile_y in range(tile_height):
        for tile_x in range(tile_width):
            tile_id = tile_y * tile_width + tile_x

            y_start = tile_y * ty
            y_end = min(y_start + ty, height)
            x_start = tile_x * tx
            x_end = min(x_start + tx, width)

            if y_start >= y_end or x_start >= x_end:
                continue

            tile_data = get_tile_gaussians(tile_bins, projected, tile_id)
            n_gaussians: int = int(tile_data["count"])
            max_gaussians_per_tile = max(max_gaussians_per_tile, n_gaussians)

            if n_gaussians == 0:
                # Fill empty tiles with background color
                tile_h = y_end - y_start
                tile_w = x_end - x_start
                if isinstance(background, list | tuple):
                    background_array = mx.array(background)
                else:
                    background_array = background
                image[y_start:y_end, x_start:x_end, :] = background_array
                processed_tiles += 1
                if verbose:
                    pbar.update(1)
                continue

            y_coords = mx.arange(y_start, y_end, dtype=mx.float32) + 0.5
            x_coords = mx.arange(x_start, x_end, dtype=mx.float32) + 0.5

            yy, xx = mx.meshgrid(y_coords, x_coords, indexing="ij")
            pixels = mx.stack([xx.flatten(), yy.flatten()], axis=1)

            pixel_colors = rasterize_tile_mlx_compiled(
                pixels,
                tile_data["xys"],
                tile_data["conic"],
                tile_data["opacity"],
                tile_data["color"],
                bg_color,
            )

            tile_h = y_end - y_start
            tile_w = x_end - x_start
            pixel_colors_reshaped = pixel_colors.reshape(tile_h, tile_w, 3)

            image[y_start:y_end, x_start:x_end, :] = pixel_colors_reshaped

            processed_tiles += 1

            if verbose:
                pbar.update(1)

    if verbose:
        print(f"Max gaussians per tile: {max_gaussians_per_tile}")
        pbar.close()

    return image


def _rasterize_batch(
    projected: ProjectedGaussians,
    tile_bins: TileBins,
    camera: Camera,
    background: tuple[float, float, float] = (0.0, 0.0, 0.0),
    tile_size: tuple[int, int] = (16, 16),
    verbose: bool = False,
    **kwargs,
) -> mx.array:
    """Batch rasterization: vmap+einsum parallel processing.

    Fast pure MLX version. Works in Metal-unsupported environments.

    Args:
        K: Max Gaussians per tile. For large scenes, increase this value
           (e.g., 8000). Default is 4000.
    """
    batch_size = kwargs.get("batch_size", 64)
    K = kwargs.get("K", 4000)  # Top-K Gaussian count (increase for large scenes)
    sigma_cut = kwargs.get("sigma_cut", 12.0)

    width, height = camera.width, camera.height
    tx, ty = tile_size
    T_w = (width + tx - 1) // tx
    T_h = (height + ty - 1) // ty
    T = T_w * T_h

    P = tx * ty  # Fixed pixel count
    G = K  # Fixed Gaussian count

    bg_color = mx.array(background, dtype=mx.float32)
    image = mx.zeros((height, width, 3), dtype=mx.float32)

    # Local tile coordinates (fixed P, created once)
    yy, xx = mx.meshgrid(
        mx.arange(ty, dtype=mx.float32) + 0.5,
        mx.arange(tx, dtype=mx.float32) + 0.5,
        indexing="ij",
    )
    tile_local = mx.stack([xx.flatten(), yy.flatten()], axis=1)  # (P,2)

    if verbose:
        pbar = tqdm(total=T, desc=f"Rasterizing (batch, B={batch_size}, K={K})")

    # Batch processing (fixed B. Pad end with dummy tiles)
    tile_id = 0
    while tile_id < T:
        # Build batch data in lists
        pixels_list = []
        xys_list = []
        conic_list = []
        opacity_list = []
        color_list = []
        pixel_mask_list = []
        gauss_mask_list = []
        coords = []  # For writing back to image

        for _i in range(batch_size):
            if tile_id >= T:
                # Dummy tile
                pixels_list.append(mx.zeros((P, 2), dtype=mx.float32))
                xys_list.append(mx.zeros((G, 2), dtype=mx.float32))
                conic_list.append(mx.zeros((G, 3), dtype=mx.float32))
                opacity_list.append(mx.zeros(G, dtype=mx.float32))
                color_list.append(mx.zeros((G, 3), dtype=mx.float32))
                pixel_mask_list.append(mx.zeros(P, dtype=mx.float32))
                gauss_mask_list.append(mx.zeros(G, dtype=mx.float32))
                coords.append((0, 0, 0, 0))
                continue

            ty_idx, tx_idx = divmod(tile_id, T_w)
            y0, x0 = ty_idx * ty, tx_idx * tx
            y1, x1 = min(y0 + ty, height), min(x0 + tx, width)

            # Fixed P pixel coordinates and mask
            pixels = tile_local + mx.array([x0, y0], dtype=mx.float32)  # (P,2)
            p_mask = ((pixels[:, 0] < x1) & (pixels[:, 1] < y1)).astype(mx.float32)

            # Get Gaussians within tile
            td = get_tile_gaussians(tile_bins, projected, tile_id)
            cnt = int(td["count"])

            # Initialize fixed-size arrays for G
            xys_g = mx.zeros((G, 2), dtype=mx.float32)
            conic_g = mx.zeros((G, 3), dtype=mx.float32)
            opacity_g = mx.zeros(G, dtype=mx.float32)
            color_g = mx.zeros((G, 3), dtype=mx.float32)
            gauss_mask_g = mx.zeros(G, dtype=mx.float32)

            if cnt > 0:
                # td["depths"] is already sorted in depth order
                # If Top-K selection needed, select by score then resort in depth order
                op = td["opacity"].squeeze(-1) if td["opacity"].ndim == 2 else td["opacity"]

                if cnt > G:
                    # Top-K selection: use approximate alpha at tile center as score
                    center = mx.array([x0 + 0.5 * tx, y0 + 0.5 * ty], dtype=mx.float32)
                    dx_center = center[0] - td["xys"][:, 0]
                    dy_center = center[1] - td["xys"][:, 1]
                    s = 0.5 * (
                        td["conic"][:, 0] * dx_center * dx_center
                        + 2.0 * td["conic"][:, 1] * dx_center * dy_center
                        + td["conic"][:, 2] * dy_center * dy_center
                    )
                    score = op * mx.exp(-mx.minimum(s, 12.0))
                    top_k_idx = mx.argsort(-score)[:G]  # Top-K selection in descending score order

                    # After Top-K selection, resort in depth order (maintain front-to-back order)
                    selected_depths = td["depths"][top_k_idx]
                    depth_order = mx.argsort(selected_depths)
                    idx = top_k_idx[depth_order]
                else:
                    # cnt <= G: Use all Gaussians (already sorted in depth order)
                    idx = mx.arange(cnt)

                g = int(idx.shape[0])
                # Pad and store with fixed size G
                xys_g = (
                    mx.concatenate([td["xys"][idx], mx.zeros((G - g, 2), dtype=mx.float32)], axis=0)
                    if g < G
                    else td["xys"][idx][:G]
                )
                conic_g = (
                    mx.concatenate(
                        [td["conic"][idx], mx.zeros((G - g, 3), dtype=mx.float32)],
                        axis=0,
                    )
                    if g < G
                    else td["conic"][idx][:G]
                )
                opacity_g = (
                    mx.concatenate([op[idx], mx.zeros(G - g, dtype=mx.float32)], axis=0)
                    if g < G
                    else op[idx][:G]
                )
                color_g = (
                    mx.concatenate(
                        [td["color"][idx], mx.zeros((G - g, 3), dtype=mx.float32)],
                        axis=0,
                    )
                    if g < G
                    else td["color"][idx][:G]
                )
                gauss_mask_g = (
                    mx.concatenate(
                        [
                            mx.ones(g, dtype=mx.float32),
                            mx.zeros(G - g, dtype=mx.float32),
                        ],
                        axis=0,
                    )
                    if g < G
                    else mx.ones(G, dtype=mx.float32)
                )

            pixels_list.append(pixels)
            xys_list.append(xys_g)
            conic_list.append(conic_g)
            opacity_list.append(opacity_g)
            color_list.append(color_g)
            pixel_mask_list.append(p_mask)
            gauss_mask_list.append(gauss_mask_g)
            coords.append((y0, y1, x0, x1))
            tile_id += 1

        # Build batch arrays
        pixels_b_p2 = mx.stack(pixels_list, axis=0)
        xys_b_g2 = mx.stack(xys_list, axis=0)
        conic_b_g3 = mx.stack(conic_list, axis=0)
        opacity_b_g = mx.stack(opacity_list, axis=0)
        color_b_g3 = mx.stack(color_list, axis=0)
        pixel_mask_b_p = mx.stack(pixel_mask_list, axis=0)
        gauss_mask_b_g = mx.stack(gauss_mask_list, axis=0)

        # Render batch at once (all B, P, G fixed)
        batch_out = _render_tiles_fixed(
            pixels_b_p2,
            xys_b_g2,
            conic_b_g3,
            opacity_b_g,
            color_b_g3,
            pixel_mask_b_p,
            gauss_mask_b_g,
            bg_color,
            sigma_cut,
        )  # (B,P,3)

        # Write back to image
        for i, (y0, y1, x0, x1) in enumerate(coords):
            if y0 == y1 or x0 == x1:
                continue
            tile_h, tile_w = y1 - y0, x1 - x0
            tile_rgb = batch_out[i].reshape(ty, tx, 3)[:tile_h, :tile_w, :]
            image[y0:y1, x0:x1, :] = tile_rgb

        if verbose:
            pbar.update(min(batch_size, T - (tile_id - batch_size)))

    if verbose:
        pbar.close()

    return image


def _rasterize_metal(
    projected: ProjectedGaussians,
    tile_bins: TileBins,
    camera: Camera,
    background: tuple[float, float, float] = (0.0, 0.0, 0.0),
    tile_size: tuple[int, int] = (16, 16),
    verbose: bool = False,
    **kwargs,
) -> mx.array:
    """Metal rasterization: GPU kernel implementation.

    Production best implementation. Apple Silicon only.
    """
    return rasterize_gaussians_metal(
        projected,
        tile_bins,
        camera,
        background,
        tile_size,
        max_gaussians_per_tile=kwargs.get("max_gaussians_per_tile", 4000),
        sigma_cut=kwargs.get("sigma_cut", 12.0),
        eps=kwargs.get("eps", 1e-3),
        optimized=True,
        verbose=verbose,
    )


# =============================================================================
# Algorithm Registry
# =============================================================================

RASTERIZATION_ALGORITHMS: dict[str, RasterizationAlgorithm] = {
    "naive": _rasterize_naive,
    "batch": _rasterize_batch,
    "metal": _rasterize_metal,
}
