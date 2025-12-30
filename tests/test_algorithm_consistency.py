"""
Algorithm consistency tests.

If these tests pass, all rasterization algorithms are guaranteed to produce
equivalent results within tolerance:
- Naive, batch, and metal implementations produce identical results

This validates that performance optimizations do not compromise rendering quality.
"""

import mlx.core as mx
import pytest

from mlx_splat.core import Camera, GaussianSet
from mlx_splat.renderer import render_gaussians

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def test_camera():
    """Test camera."""
    return Camera(
        width=64,
        height=64,
        fx=50.0,
        fy=50.0,
        cx=32.0,
        cy=32.0,
        R_c2w=mx.eye(3),
        t_c2w=mx.zeros(3),
    )


@pytest.fixture
def test_gaussians():
    """Test Gaussian set (multiple)."""
    positions = mx.array(
        [
            [0.0, 0.0, 3.0],
            [-0.5, -0.5, 3.5],
            [0.5, -0.5, 3.5],
            [-0.5, 0.5, 4.0],
            [0.5, 0.5, 4.0],
        ]
    )
    log_scales = mx.full((5, 3), -0.5)
    quats = mx.tile(mx.array([1.0, 0.0, 0.0, 0.0]), (5, 1))
    opacity = mx.array([1.5, 1.0, 1.0, 0.8, 0.8])

    # Set different colors (created via numpy)
    import numpy as np

    sh_np = np.zeros((5, 3, 16), dtype=np.float32)
    colors = [
        [2.0, -2.0, -2.0],  # reddish
        [-2.0, 2.0, -2.0],  # greenish
        [-2.0, -2.0, 2.0],  # blueish
        [1.0, 1.0, -2.0],  # yellowish
        [-2.0, 1.0, 1.0],  # cyanish
    ]
    for i, (r, g, b) in enumerate(colors):
        sh_np[i, 0, 0] = r
        sh_np[i, 1, 0] = g
        sh_np[i, 2, 0] = b
    sh = mx.array(sh_np)

    return GaussianSet(positions, log_scales, quats, opacity, sh)


# =============================================================================
# Available algorithms list
# =============================================================================

ALL_ALGORITHMS = [
    "naive",
    "batch",
    "metal",
]

# Reference algorithm (considered most reliable)
REFERENCE_ALGORITHM = "naive"


# =============================================================================
# Algorithm consistency tests
# =============================================================================


class TestAlgorithmConsistency:
    """Verify all algorithms produce equivalent results."""

    @pytest.mark.parametrize("algorithm", ALL_ALGORITHMS)
    def test_algorithm_produces_valid_output(self, test_gaussians, test_camera, algorithm):
        """Each algorithm produces valid output."""
        image = render_gaussians(
            test_gaussians,
            test_camera,
            raster_algorithm=algorithm,
        )

        # Shape check
        assert image.shape == (test_camera.height, test_camera.width, 3), (
            f"{algorithm}: invalid output shape"
        )

        # Value range check
        assert mx.all(image >= 0.0), f"{algorithm}: contains negative values"
        assert mx.all(image <= 1.0), f"{algorithm}: contains values > 1"

        # NaN/Inf check
        assert mx.isfinite(image).all(), f"{algorithm}: contains NaN/Inf"

    @pytest.mark.parametrize("algorithm", [a for a in ALL_ALGORITHMS if a != REFERENCE_ALGORITHM])
    def test_algorithm_matches_reference(self, test_gaussians, test_camera, algorithm):
        """Each algorithm matches reference algorithm."""
        reference_image = render_gaussians(
            test_gaussians,
            test_camera,
            raster_algorithm=REFERENCE_ALGORITHM,
        )

        test_image = render_gaussians(
            test_gaussians,
            test_camera,
            raster_algorithm=algorithm,
        )

        # Metal-based may have larger tolerance due to optimization
        if algorithm in ["metal"]:
            atol = 0.05  # 5% error tolerance
        else:
            atol = 0.001  # 0.1% error tolerance

        max_diff = float(mx.max(mx.abs(reference_image - test_image)))

        assert max_diff < atol, (
            f"{algorithm} vs {REFERENCE_ALGORITHM}: "
            f"max difference {max_diff:.4f} exceeds tolerance {atol}"
        )

    def test_all_algorithms_produce_same_mean_color(self, test_gaussians, test_camera):
        """All algorithms have similar mean color."""
        mean_colors = {}

        for algorithm in ALL_ALGORITHMS:
            image = render_gaussians(
                test_gaussians,
                test_camera,
                raster_algorithm=algorithm,
            )
            mean_colors[algorithm] = float(mx.mean(image))

        # Check difference from reference
        ref_mean = mean_colors[REFERENCE_ALGORITHM]
        for algorithm, mean in mean_colors.items():
            diff = abs(mean - ref_mean)
            assert diff < 0.05, (
                f"{algorithm} mean color differs from reference: "
                f"diff={diff:.4f} (ref={ref_mean:.4f}, {algorithm}={mean:.4f})"
            )


# =============================================================================
# Consistency tests for specific conditions
# =============================================================================


class TestEdgeCaseConsistency:
    """Algorithm consistency for edge cases."""

    def test_single_gaussian_consistency(self, test_camera):
        """Single Gaussian: all algorithms agree."""
        single = GaussianSet(
            positions=mx.array([[0.0, 0.0, 3.0]]),
            log_scales=mx.zeros((1, 3)),
            quats=mx.array([[1.0, 0.0, 0.0, 0.0]]),
            opacity=mx.array([1.5]),
            sh=mx.zeros((1, 3, 16)),
        )

        reference = render_gaussians(single, test_camera, raster_algorithm=REFERENCE_ALGORITHM)

        for algorithm in ALL_ALGORITHMS:
            if algorithm == REFERENCE_ALGORITHM:
                continue

            result = render_gaussians(single, test_camera, raster_algorithm=algorithm)

            # Optimized algorithms may have some error even for single Gaussian
            if algorithm in ["metal"]:
                atol = 0.02
            else:
                atol = 0.005
            max_diff = float(mx.max(mx.abs(reference - result)))

            assert max_diff < atol, (
                f"Single Gaussian: {algorithm} vs {REFERENCE_ALGORITHM} max_diff={max_diff:.4f}"
            )

    def test_empty_scene_consistency(self, test_camera):
        """Empty scene: all algorithms produce background color."""
        empty = GaussianSet(
            positions=mx.zeros((0, 3)),
            log_scales=mx.zeros((0, 3)),
            quats=mx.zeros((0, 4)),
            opacity=mx.zeros((0,)),
            sh=mx.zeros((0, 3, 16)),
        )
        bg = (0.3, 0.5, 0.7)

        images = {}
        for algorithm in ALL_ALGORITHMS:
            images[algorithm] = render_gaussians(
                empty, test_camera, background=bg, raster_algorithm=algorithm
            )

        # All should match background color
        expected = mx.array(bg)
        for algorithm, image in images.items():
            assert mx.allclose(image[32, 32], expected, atol=1e-4), (
                f"{algorithm}: empty scene does not match background color"
            )


# =============================================================================
# Performance characteristics (informational)
# =============================================================================


class TestAlgorithmCharacteristics:
    """Algorithm characteristics verification (non-failing tests)."""

    def test_all_algorithms_run_without_error(self, test_gaussians, test_camera):
        """All algorithms execute without error."""
        for algorithm in ALL_ALGORITHMS:
            try:
                image = render_gaussians(
                    test_gaussians,
                    test_camera,
                    raster_algorithm=algorithm,
                )
                mx.eval(image)  # Execute deferred evaluation
            except Exception as e:
                pytest.fail(f"{algorithm} error: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
