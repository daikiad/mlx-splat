"""Public rendering API for mlx_splat.

Exports the essential functions and classes for 3D Gaussian Splatting rendering.
"""

from .core import Camera, GaussianSet, ProjectedGaussians, TileBins
from .io_utils import load_cameras, load_ply
from .projection import project_gaussians, quaternion_to_rotation_matrix
from .renderer import render_gaussians
from .tile_binning import build_tile_bins

__version__ = "2.0.0"

__all__ = [
    "Camera",
    "GaussianSet",
    "ProjectedGaussians",
    "TileBins",
    "build_tile_bins",
    "load_cameras",
    "load_ply",
    "project_gaussians",
    "quaternion_to_rotation_matrix",
    "render_gaussians",
]
