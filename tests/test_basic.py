"""
Basic operation test (MLX-based)
"""
import numpy as np
import mlx.core as mx

from mlx_splat.core import Camera, GaussianSet
from mlx_splat.projection import project_gaussians


def test_mlx_basic():
    """MLX basic operation test"""
    a = mx.array([1.0, 2.0, 3.0])
    b = mx.array([4.0, 5.0, 6.0])
    c = a + b
    assert c.shape == (3,)


def test_simple_gaussian_creation():
    positions = mx.array([[0.0, 0.0, 1.0]])
    log_scales = mx.array([[0.0, 0.0, 0.0]])
    quats = mx.array([[1.0, 0.0, 0.0, 0.0]])
    opacity = mx.array([0.8])
    sh_np = np.zeros((1, 3, 16))
    sh_np[0, :, 0] = 0.5
    sh = mx.array(sh_np)
    gaussians = GaussianSet(positions, log_scales, quats, opacity, sh)
    assert gaussians.positions.shape == (1, 3)
    assert gaussians.log_scales.shape == (1, 3)
    assert gaussians.quats.shape == (1, 4)
    assert gaussians.opacity.shape == (1,)
    assert gaussians.sh.shape == (1, 3, 16)


def test_simple_camera_creation():
    camera = Camera(
        width=100, height=100,
        fx=50.0, fy=50.0,
        cx=50.0, cy=50.0,
        R_c2w=mx.eye(3),
        t_c2w=mx.array([0.0, 0.0, 3.0]),
    )
    assert camera.width == 100
    assert camera.height == 100
    assert camera.fx == 50.0


def test_basic_projection():
    positions = mx.array([[0.0, 0.0, 1.0]])
    log_scales = mx.array([[0.0, 0.0, 0.0]])
    quats = mx.array([[1.0, 0.0, 0.0, 0.0]])
    opacity = mx.array([0.8])
    sh_np = np.zeros((1, 3, 16))
    sh_np[0, :, 0] = 0.5
    sh = mx.array(sh_np)
    gaussians = GaussianSet(positions, log_scales, quats, opacity, sh)
    camera = Camera(
        width=100, height=100,
        fx=50.0, fy=50.0,
        cx=50.0, cy=50.0,
        R_c2w=mx.eye(3),
        t_c2w=mx.array([0.0, 0.0, 2.0]),
    )
    projected = project_gaussians(gaussians, camera)
    assert projected.xys.shape == (1, 2)
    assert projected.depths.shape == (1,)
    assert projected.valid_mask.shape == (1,)


if __name__ == "__main__":
    # Run test when executed directly
    test_mlx_basic()
    test_simple_gaussian_creation()
    test_simple_camera_creation()
    test_basic_projection()
    print("All basic tests passed!")
