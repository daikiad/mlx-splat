"""
Golden tests (regression tests).

Verify expected outputs for fixed inputs, ensuring implementation changes
do not produce unintended results.

Golden value derivation:
1. Simple cases verifiable by hand calculation
2. Current implementation fixed as "correct" snapshot

Note: Golden values assume correct implementation.
      Mathematical verification is in test_projection_math.py.
"""

import mlx.core as mx
import pytest

from mlx_splat.core import Camera, GaussianSet
from mlx_splat.projection import project_gaussians
from mlx_splat.renderer import render_gaussians

# =============================================================================
# Golden value definitions
# =============================================================================


# Test case 1: Single Gaussian, unit camera
GOLDEN_CASE_1 = {
    "description": "Single Gaussian at (0,0,3), unit camera",
    "camera": {
        "width": 32,
        "height": 32,
        "fx": 25.0,
        "fy": 25.0,
        "cx": 16.0,
        "cy": 16.0,
    },
    "gaussian": {
        "position": [0.0, 0.0, 3.0],
        "log_scales": [0.0, 0.0, 0.0],
        "quaternion": [1.0, 0.0, 0.0, 0.0],
        "opacity": 1.0,
    },
    "expected": {
        # Projected coordinates: (cx, cy) = (16, 16)
        "projected_xy": [16.0, 16.0],
        # Depth: z = 3.0
        "depth": 3.0,
        # Center pixel: at Gaussian center so weight≈1, opacity=sigmoid(1)≈0.731
        # color = sigmoid(0) = 0.5, final ≈ 0.731 * 0.5 = 0.366
        "center_pixel_range": [0.3, 0.45],  # tolerance range
    },
}

# Test case 2: Gaussian at offset position
GOLDEN_CASE_2 = {
    "description": "Gaussian at (0.5, 0.25, 2)",
    "camera": {
        "width": 32,
        "height": 32,
        "fx": 20.0,
        "fy": 20.0,
        "cx": 16.0,
        "cy": 16.0,
    },
    "gaussian": {
        "position": [0.5, 0.25, 2.0],
        "log_scales": [0.0, 0.0, 0.0],
        "quaternion": [1.0, 0.0, 0.0, 0.0],
        "opacity": 0.0,
    },
    "expected": {
        # x_img = 20 * 0.5/2 + 16 = 21
        # y_img = 20 * 0.25/2 + 16 = 18.5
        "projected_xy": [21.0, 18.5],
        "depth": 2.0,
    },
}


# =============================================================================
# Helper Functions
# =============================================================================


def create_camera_from_dict(d: dict) -> Camera:
    """Create camera from dict"""
    return Camera(
        width=d["width"],
        height=d["height"],
        fx=d["fx"],
        fy=d["fy"],
        cx=d["cx"],
        cy=d["cy"],
        R_c2w=mx.eye(3),
        t_c2w=mx.zeros(3),
    )


def create_gaussian_from_dict(d: dict) -> GaussianSet:
    """Create Gaussian from dict"""
    return GaussianSet(
        positions=mx.array([d["position"]]),
        log_scales=mx.array([d["log_scales"]]),
        quats=mx.array([d["quaternion"]]),
        opacity=mx.array([d["opacity"]]),
        sh=mx.zeros((1, 3, 16)),
    )


# =============================================================================
# Golden Tests: Projection coordinates
# =============================================================================


class TestProjectionGolden:
    """Golden tests for projection coordinates"""

    def test_case_1_projection_xy(self):
        """Case 1: Center Gaussian projection coordinates"""
        camera = create_camera_from_dict(GOLDEN_CASE_1["camera"])
        gaussian = create_gaussian_from_dict(GOLDEN_CASE_1["gaussian"])

        projected = project_gaussians(gaussian, camera)

        expected = GOLDEN_CASE_1["expected"]["projected_xy"]
        actual_x = float(projected.xys[0, 0])
        actual_y = float(projected.xys[0, 1])

        assert abs(actual_x - expected[0]) < 0.1, f"X: expected {expected[0]}, got {actual_x}"
        assert abs(actual_y - expected[1]) < 0.1, f"Y: expected {expected[1]}, got {actual_y}"

    def test_case_1_depth(self):
        """Case 1: Depth"""
        camera = create_camera_from_dict(GOLDEN_CASE_1["camera"])
        gaussian = create_gaussian_from_dict(GOLDEN_CASE_1["gaussian"])

        projected = project_gaussians(gaussian, camera)

        expected = GOLDEN_CASE_1["expected"]["depth"]
        actual = float(projected.depths[0])

        assert abs(actual - expected) < 0.01, f"depth: expected {expected}, got {actual}"

    def test_case_2_projection_xy(self):
        """Case 2: Offset Gaussian projection coordinates"""
        camera = create_camera_from_dict(GOLDEN_CASE_2["camera"])
        gaussian = create_gaussian_from_dict(GOLDEN_CASE_2["gaussian"])

        projected = project_gaussians(gaussian, camera)

        expected = GOLDEN_CASE_2["expected"]["projected_xy"]
        actual_x = float(projected.xys[0, 0])
        actual_y = float(projected.xys[0, 1])

        assert abs(actual_x - expected[0]) < 0.1, f"X: expected {expected[0]}, got {actual_x}"
        assert abs(actual_y - expected[1]) < 0.1, f"Y: expected {expected[1]}, got {actual_y}"


# =============================================================================
# Golden Tests: Rendering output
# =============================================================================


class TestRenderingGolden:
    """Golden tests for rendering output"""

    def test_case_1_center_pixel_in_range(self):
        """Case 1: Center pixel value in expected range"""
        camera = create_camera_from_dict(GOLDEN_CASE_1["camera"])
        gaussian = create_gaussian_from_dict(GOLDEN_CASE_1["gaussian"])

        image = render_gaussians(gaussian, camera, background=(0, 0, 0))

        expected_range = GOLDEN_CASE_1["expected"]["center_pixel_range"]
        center_value = float(image[16, 16, 0])  # R channel

        assert expected_range[0] <= center_value <= expected_range[1], (
            f"Center pixel value {center_value:.4f} is outside expected range {expected_range}"
        )

    def test_gaussian_creates_bright_spot(self):
        """Bright spot appears at Gaussian position"""
        camera = create_camera_from_dict(GOLDEN_CASE_1["camera"])
        gaussian = create_gaussian_from_dict(GOLDEN_CASE_1["gaussian"])

        image = render_gaussians(gaussian, camera, background=(0, 0, 0))

        # Center is brightest
        center_brightness = float(mx.sum(image[16, 16]))
        corner_brightness = float(mx.sum(image[0, 0]))

        assert center_brightness > corner_brightness, "Center is darker than corner"

    def test_background_visible_at_corners(self):
        """Background color visible at corners"""
        camera = create_camera_from_dict(GOLDEN_CASE_1["camera"])
        gaussian = create_gaussian_from_dict(GOLDEN_CASE_1["gaussian"])

        bg = (0.1, 0.2, 0.3)
        image = render_gaussians(gaussian, camera, background=bg)

        # Corners are far from Gaussian so should be close to background
        corner = image[0, 0]
        expected = mx.array(bg)

        # Not exact match but should be close to background
        diff = float(mx.max(mx.abs(corner - expected)))
        assert diff < 0.3, f"Corner too far from background: diff={diff}"


# =============================================================================
# Snapshot Tests: Complex scene regression
# =============================================================================


class TestSnapshotRegression:
    """
    Save current implementation output as snapshot,
    verify results don't change in future modifications.

    Note: This test verifies 'consistency' not 'correctness' of implementation.
    """

    def test_five_gaussian_scene_statistics(self):
        """5-Gaussian scene statistics"""
        camera = Camera(
            width=64,
            height=64,
            fx=50.0,
            fy=50.0,
            cx=32.0,
            cy=32.0,
            R_c2w=mx.eye(3),
            t_c2w=mx.zeros(3),
        )

        positions = mx.array(
            [
                [0.0, 0.0, 3.0],
                [-0.3, -0.3, 3.2],
                [0.3, -0.3, 3.2],
                [-0.3, 0.3, 3.4],
                [0.3, 0.3, 3.4],
            ]
        )

        gaussians = GaussianSet(
            positions=positions,
            log_scales=mx.full((5, 3), -0.5),
            quats=mx.tile(mx.array([1.0, 0.0, 0.0, 0.0]), (5, 1)),
            opacity=mx.ones(5),
            sh=mx.zeros((5, 3, 16)),
        )

        image = render_gaussians(gaussians, camera, background=(0, 0, 0))

        # Verify statistics (by range, not absolute values)
        mean_value = float(mx.mean(image))
        max_value = float(mx.max(image))
        nonzero_ratio = float(mx.mean(image > 0.01))

        # These values are implementation-dependent but catch large changes
        assert 0.05 < mean_value < 0.5, f"mean={mean_value}"
        assert 0.3 < max_value < 0.9, f"max={max_value}"
        assert 0.2 < nonzero_ratio < 0.95, f"nonzero_ratio={nonzero_ratio}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
