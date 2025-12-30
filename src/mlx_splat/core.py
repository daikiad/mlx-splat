"""Core data structures for MLX-native 3D Gaussian Splatting rendering."""

from dataclasses import dataclass

import mlx.core as mx


@dataclass
class Camera:
    """Camera parameters with MLX array support."""

    # Image resolution
    width: int
    height: int

    # Intrinsic parameters (MLX arrays)
    fx: float
    fy: float
    cx: float
    cy: float

    # Extrinsic parameters (MLX arrays)
    R_c2w: mx.array  # (3, 3) Camera-to-world rotation matrix
    t_c2w: mx.array  # (3,) Camera-to-world translation vector

    def __post_init__(self):
        """Validate and convert to MLX arrays after initialization."""
        # Validate input parameters
        if self.width <= 0 or self.height <= 0:
            raise ValueError(
                f"Width and height must be positive: width={self.width}, height={self.height}"
            )

        if abs(self.fx) < 1e-6 or abs(self.fy) < 1e-6:
            raise ValueError(f"Focal lengths must be non-zero: fx={self.fx}, fy={self.fy}")

        if not isinstance(self.R_c2w, mx.array):
            self.R_c2w = mx.array(self.R_c2w)
        if not isinstance(self.t_c2w, mx.array):
            self.t_c2w = mx.array(self.t_c2w)

        # Validate rotation matrix shape
        if self.R_c2w.shape != (3, 3):
            raise ValueError(f"Rotation matrix must be 3x3: got shape {self.R_c2w.shape}")

        # Validate translation vector shape
        if self.t_c2w.shape != (3,):
            raise ValueError(f"Translation vector must be shape (3,): got shape {self.t_c2w.shape}")

    @property
    def w2c_R(self) -> mx.array:
        """World-to-camera rotation matrix."""
        return mx.transpose(self.R_c2w)

    @property
    def w2c_t(self) -> mx.array:
        """World-to-camera translation vector."""
        return -mx.transpose(self.R_c2w) @ self.t_c2w

    @property
    def intrinsics(self) -> mx.array:
        """Get intrinsic parameters as MLX array."""
        return mx.array([self.fx, self.fy, self.cx, self.cy])


@dataclass
class GaussianSet:
    """MLX-native 3D Gaussian data with gradient computation support."""

    positions: mx.array  # (N, 3) 3D positions
    log_scales: mx.array  # (N, 3) Log-space scales
    quats: mx.array  # (N, 4) Quaternions (wxyz)
    opacity: mx.array  # (N,) Opacity logits
    sh: mx.array  # (N, 3, K) Spherical Harmonics coefficients

    def __post_init__(self):
        """Convert to MLX arrays after initialization."""
        if not isinstance(self.positions, mx.array):
            self.positions = mx.array(self.positions)
        if not isinstance(self.log_scales, mx.array):
            self.log_scales = mx.array(self.log_scales)
        if not isinstance(self.quats, mx.array):
            self.quats = mx.array(self.quats)
        if not isinstance(self.opacity, mx.array):
            self.opacity = mx.array(self.opacity)
        if not isinstance(self.sh, mx.array):
            self.sh = mx.array(self.sh)

    def __len__(self) -> int:
        return int(self.positions.shape[0])

    @property
    def scales(self) -> mx.array:
        """Compute actual scales from log-space scales."""
        return mx.exp(self.log_scales)

    @property
    def opacity_sigmoid(self) -> mx.array:
        """Compute opacity from logits using sigmoid."""
        return mx.sigmoid(self.opacity)


@dataclass
class ProjectedGaussians:
    """MLX-native 2D projected Gaussian data."""

    xys: mx.array  # (N, 2) 2D screen positions
    depths: mx.array  # (N,) Depth values
    conic: mx.array  # (N, 3) Ellipse parameters [A, B, C]
    opacity: mx.array  # (N,) Opacity values
    color: mx.array  # (N, 3) RGB colors
    valid_mask: mx.array  # (N,) Validity mask
    aabb_extents: mx.array  # (N, 2) Axis-aligned bounding box extents [x_extent, y_extent]


@dataclass
class TileBins:
    """MLX-native tile binning data for efficient rasterization."""

    gauss_ids_sorted: mx.array  # Sorted Gaussian IDs
    tile_ids_sorted: mx.array  # Sorted Tile IDs
    starts: mx.array  # (num_tiles,) Start indices
    ends: mx.array  # (num_tiles,) End indices


def numpy_to_camera(camera_np) -> Camera:
    """Convert NumPy-based camera to MLX camera."""
    return Camera(
        width=camera_np.width,
        height=camera_np.height,
        fx=camera_np.fx,
        fy=camera_np.fy,
        cx=camera_np.cx,
        cy=camera_np.cy,
        R_c2w=mx.array(camera_np.R_c2w),
        t_c2w=mx.array(camera_np.t_c2w),
    )


def numpy_to_gaussians(gaussians_np) -> GaussianSet:
    """Convert NumPy-based Gaussians to MLX Gaussians."""
    return GaussianSet(
        positions=mx.array(gaussians_np.positions),
        log_scales=mx.array(gaussians_np.log_scales),
        quats=mx.array(gaussians_np.quats),
        opacity=mx.array(gaussians_np.opacity),
        sh=mx.array(gaussians_np.sh),
    )
