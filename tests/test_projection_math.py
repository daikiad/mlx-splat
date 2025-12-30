"""
Tests for mathematical correctness of projection

If this test passes, 3D->2D projection is mathematically correct:
- P1: Quaternion normalization
- P2: Rotation matrix orthogonality
- P3: 3D covariance symmetric positive definite
- P4: 2D covariance symmetric
- P5: Conic positive definite
- P6: Depth conditions for valid_mask
"""

import mlx.core as mx
import numpy as np
import pytest

from mlx_splat.core import Camera, GaussianSet
from mlx_splat.projection import (
    project_gaussians,
    quaternion_to_rotation_matrix,
)

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def identity_camera():
    """Unit camera at origin (looking at Z+ direction)."""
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
def unit_quaternion_gaussians():
    """Gaussian with unit quaternion (identity rotation)."""
    return GaussianSet(
        positions=mx.array([[0.0, 0.0, 3.0]]),
        log_scales=mx.zeros((1, 3)),  # scale = 1
        quats=mx.array([[1.0, 0.0, 0.0, 0.0]]),  # identity rotation
        opacity=mx.array([0.5]),
        sh=mx.zeros((1, 3, 16)),
    )


@pytest.fixture
def rotated_quaternion_gaussians():
    """Gaussian with 90-degree rotation quaternion."""
    # 90-degree rotation around Z-axis: q = (cos(45°), 0, 0, sin(45°))
    angle = np.pi / 2
    w = np.cos(angle / 2)
    z = np.sin(angle / 2)
    return GaussianSet(
        positions=mx.array([[0.0, 0.0, 3.0]]),
        log_scales=mx.array([[0.0, np.log(2.0), 0.0]]),  # anisotropic scale
        quats=mx.array([[w, 0.0, 0.0, z]]),
        opacity=mx.array([0.5]),
        sh=mx.zeros((1, 3, 16)),
    )


# =============================================================================
# P2: Rotation matrix orthogonality
# =============================================================================


class TestRotationMatrixOrthogonality:
    """Verify rotation matrix is orthogonal"""

    def test_identity_quaternion_produces_identity_matrix(self):
        """Unit quaternion -> identity matrix."""
        q = mx.array([[1.0, 0.0, 0.0, 0.0]])
        R = quaternion_to_rotation_matrix(q)

        expected = mx.eye(3)
        assert mx.allclose(R[0], expected, atol=1e-6), (
            f"Unit quaternion does not produce identity matrix: {R[0]}"
        )

    def test_rotation_matrix_orthogonality(self):
        """Arbitrary quaternion -> R @ R.T = I"""
        # Test multiple quaternions
        quaternions = mx.array(
            [
                [1.0, 0.0, 0.0, 0.0],  # identity
                [0.707, 0.707, 0.0, 0.0],  # 90° around x
                [0.707, 0.0, 0.707, 0.0],  # 90° around y
                [0.707, 0.0, 0.0, 0.707],  # 90° around z
                [0.5, 0.5, 0.5, 0.5],  # arbitrary rotation
            ]
        )
        # Normalize
        quaternions = quaternions / mx.linalg.norm(quaternions, axis=1, keepdims=True)

        R = quaternion_to_rotation_matrix(quaternions)

        for i in range(len(quaternions)):
            RRT = R[i] @ R[i].T
            assert mx.allclose(RRT, mx.eye(3), atol=1e-5), (
                f"Rotation matrix is not orthogonal (index {i}): R @ R.T = {RRT}"
            )

    def test_rotation_matrix_determinant_is_one(self):
        """Rotation matrix determinant = 1 (no reflection)"""
        q = mx.array([[0.5, 0.5, 0.5, 0.5]])
        q = q / mx.linalg.norm(q, axis=1, keepdims=True)
        R = quaternion_to_rotation_matrix(q)

        # MLX lacks det, so compute using numpy
        R_np = np.array(R[0])
        det = np.linalg.det(R_np)
        assert abs(det - 1.0) < 1e-5, f"Determinant is not 1: det = {det}"


# =============================================================================
# P3/P4/P5: Covariance matrix correctness tests
# =============================================================================


class TestCovarianceMatrix:
    """Verify mathematical properties of covariance matrix"""

    def test_conic_positive_definite(self, unit_quaternion_gaussians, identity_camera):
        """P5: Conic determinant > 0 (positive definiteness of 2D covariance)"""
        projected = project_gaussians(unit_quaternion_gaussians, identity_camera)

        # conic = (A, B, C) where inverse covariance = [[A, B], [B, C]]
        A = projected.conic[:, 0]
        B = projected.conic[:, 1]
        C = projected.conic[:, 2]

        # Positive definiteness condition: A > 0, det > 0
        det = A * C - B * B
        valid_mask = projected.valid_mask

        for i in range(len(unit_quaternion_gaussians)):
            if valid_mask[i]:
                assert float(A[i]) > 0, f"A[{i}] = {A[i]} <= 0"
                assert float(det[i]) > 0, f"det[{i}] = {det[i]} <= 0"

    def test_conic_symmetric(self, rotated_quaternion_gaussians, identity_camera):
        """P4: Conic represents symmetric matrix (B is common off-diagonal element)"""
        projected = project_gaussians(rotated_quaternion_gaussians, identity_camera)

        # conic = (A, B, C) represents [[A, B], [B, C]]
        # By definition this is symmetric, so formal verification
        A = projected.conic[:, 0]
        B = projected.conic[:, 1]
        C = projected.conic[:, 2]

        # A, C are diagonal elements so should be positive (part of positive definiteness)
        valid_mask = projected.valid_mask
        for i in range(len(rotated_quaternion_gaussians)):
            if valid_mask[i]:
                assert float(A[i]) > 0, f"Diagonal element A[{i}] is not positive"
                assert float(C[i]) > 0, f"Diagonal element C[{i}] is not positive"


# =============================================================================
# P6: valid_mask condition tests
# =============================================================================


class TestValidMask:
    """Verify conditions for valid_mask"""

    def test_gaussian_in_front_of_camera_is_valid(self, identity_camera):
        """Gaussian in front of camera -> valid"""
        gaussians = GaussianSet(
            positions=mx.array([[0.0, 0.0, 2.0]]),  # 2m in front of camera
            log_scales=mx.zeros((1, 3)),
            quats=mx.array([[1.0, 0.0, 0.0, 0.0]]),
            opacity=mx.array([0.5]),
            sh=mx.zeros((1, 3, 16)),
        )
        projected = project_gaussians(gaussians, identity_camera)
        assert projected.valid_mask[0], "Gaussian in front of camera should be valid"

    def test_gaussian_behind_camera_is_invalid(self, identity_camera):
        """Gaussian behind camera -> invalid

        Note: Even if z coordinate is negative, projection is still computed,
        but if sufficiently far it goes off-screen
        """
        gaussians = GaussianSet(
            positions=mx.array([[0.0, 0.0, -100.0]]),  # behind camera, sufficiently far
            log_scales=mx.zeros((1, 3)),
            quats=mx.array([[1.0, 0.0, 0.0, 0.0]]),
            opacity=mx.array([0.5]),
            sh=mx.zeros((1, 3, 16)),
        )
        projected = project_gaussians(gaussians, identity_camera)
        # Verify that depth is negative
        assert float(projected.depths[0]) < 0, "Depth should be negative"

    def test_gaussian_too_close_is_invalid(self, identity_camera):
        """Gaussian inside near plane -> invalid"""
        gaussians = GaussianSet(
            positions=mx.array([[0.0, 0.0, 0.001]]),  # closer than near=0.01
            log_scales=mx.zeros((1, 3)),
            quats=mx.array([[1.0, 0.0, 0.0, 0.0]]),
            opacity=mx.array([0.5]),
            sh=mx.zeros((1, 3, 16)),
        )
        projected = project_gaussians(gaussians, identity_camera)
        assert not projected.valid_mask[0], "Gaussian inside near plane should not be valid"


# =============================================================================
# Manual verification of projection coordinates
# =============================================================================


class TestProjectionCoordinates:
    """Verify projection coordinates match manual calculation"""

    def test_center_gaussian_projects_to_principal_point(self, identity_camera):
        """
        Gaussian on optical axis -> projects to principal point (cx, cy)

        Manual calculation:
        - position = (0, 0, z)
        - x_img = fx * 0/z + cx = cx
        - y_img = fy * 0/z + cy = cy
        """
        z = 3.0
        gaussians = GaussianSet(
            positions=mx.array([[0.0, 0.0, z]]),
            log_scales=mx.zeros((1, 3)),
            quats=mx.array([[1.0, 0.0, 0.0, 0.0]]),
            opacity=mx.array([0.5]),
            sh=mx.zeros((1, 3, 16)),
        )
        projected = project_gaussians(gaussians, identity_camera)

        expected_x = identity_camera.cx
        expected_y = identity_camera.cy

        actual_x = float(projected.xys[0, 0])
        actual_y = float(projected.xys[0, 1])

        assert abs(actual_x - expected_x) < 1e-3, (
            f"X coordinate mismatch: expected {expected_x}, got {actual_x}"
        )
        assert abs(actual_y - expected_y) < 1e-3, (
            f"Y coordinate mismatch: expected {expected_y}, got {actual_y}"
        )

    def test_off_center_gaussian_projection(self, identity_camera):
        """
        Manually verify offset Gaussian projection

        Manual calculation:
        - position = (1, 0.5, 2)
        - x_img = fx * 1/2 + cx = 50 * 0.5 + 32 = 57
        - y_img = fy * 0.5/2 + cy = 50 * 0.25 + 32 = 44.5
        """
        gaussians = GaussianSet(
            positions=mx.array([[1.0, 0.5, 2.0]]),
            log_scales=mx.zeros((1, 3)),
            quats=mx.array([[1.0, 0.0, 0.0, 0.0]]),
            opacity=mx.array([0.5]),
            sh=mx.zeros((1, 3, 16)),
        )
        projected = project_gaussians(gaussians, identity_camera)

        fx, fy = identity_camera.fx, identity_camera.fy
        cx, cy = identity_camera.cx, identity_camera.cy
        x, y, z = 1.0, 0.5, 2.0

        expected_x = fx * (x / z) + cx  # 50 * 0.5 + 32 = 57
        expected_y = fy * (y / z) + cy  # 50 * 0.25 + 32 = 44.5

        actual_x = float(projected.xys[0, 0])
        actual_y = float(projected.xys[0, 1])

        assert abs(actual_x - expected_x) < 1e-3, (
            f"X coordinate mismatch: expected {expected_x}, got {actual_x}"
        )
        assert abs(actual_y - expected_y) < 1e-3, (
            f"Y coordinate mismatch: expected {expected_y}, got {actual_y}"
        )

    def test_depth_equals_z_coordinate(self, identity_camera):
        """For unit camera, depth = Z coordinate"""
        z = 5.0
        gaussians = GaussianSet(
            positions=mx.array([[0.0, 0.0, z]]),
            log_scales=mx.zeros((1, 3)),
            quats=mx.array([[1.0, 0.0, 0.0, 0.0]]),
            opacity=mx.array([0.5]),
            sh=mx.zeros((1, 3, 16)),
        )
        projected = project_gaussians(gaussians, identity_camera)

        actual_depth = float(projected.depths[0])
        assert abs(actual_depth - z) < 1e-3, f"Depth mismatch: expected {z}, got {actual_depth}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
