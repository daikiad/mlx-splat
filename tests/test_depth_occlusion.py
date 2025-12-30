"""
Test to verify depth order and occlusion correctness

If this test passes, 3DGS depth processing is correct:
- E2: Front Gaussians occlude back Gaussians
- T1: Gaussians within tile are sorted in depth ascending order

3DGS alpha blending requires front-to-back ordering.
Incorrect depth sort results in distant objects rendered in front.
"""

import mlx.core as mx
import pytest

from mlx_splat.core import Camera, GaussianSet
from mlx_splat.projection import project_gaussians
from mlx_splat.renderer import render_gaussians
from mlx_splat.tile_binning import build_tile_bins

# =============================================================================

# Fixtures

# =============================================================================


@pytest.fixture
def front_camera():
    """Forward-facing camera."""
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


def make_colored_gaussian(position, color_sh, opacity=2.0):
    """Create Gaussian with specified color.

    Args:
        position: (x, y, z) position
        color_sh: (r, g, b) SH DC term (pre-sigmoid)
        opacity: logit of opacity
    """
    import numpy as np

    sh_np = np.zeros((1, 3, 16), dtype=np.float32)
    # Set DC term

    sh_np[0, 0, 0] = color_sh[0]
    sh_np[0, 1, 0] = color_sh[1]
    sh_np[0, 2, 0] = color_sh[2]
    sh = mx.array(sh_np)

    return GaussianSet(
        positions=mx.array([position]),
        log_scales=mx.full((1, 3), -0.5),  # Moderate size
        quats=mx.array([[1.0, 0.0, 0.0, 0.0]]),
        opacity=mx.array([opacity]),
        sh=sh,
    )


# =============================================================================

# E2: Occlusion test

# =============================================================================


class TestOcclusion:
    """Verify front Gaussian occludes back."""

    def test_front_gaussian_occludes_back(self, front_camera):
        """
        Red Gaussian at front occludes blue Gaussian at back

        Layout:
        - Red Gaussian: z=2 (front)
        - Blue Gaussian: z=4 (back)
        Both project to screen center

        Expected: Center pixel is reddish
        """
        # Red Gaussian: sigmoid(3) ≈ 0.95

        red_gaussian = make_colored_gaussian(
            position=[0.0, 0.0, 2.0],
            color_sh=[3.0, -3.0, -3.0],  # R, G, B
            opacity=3.0,
        )
        # Red Gaussian: sigmoid(3) ≈ 0.95

        blue_gaussian = make_colored_gaussian(
            position=[0.0, 0.0, 4.0],
            color_sh=[-3.0, -3.0, 3.0],  # R, G, B
            opacity=3.0,
        )

        combined = GaussianSet(
            positions=mx.concatenate([red_gaussian.positions, blue_gaussian.positions]),
            log_scales=mx.concatenate([red_gaussian.log_scales, blue_gaussian.log_scales]),
            quats=mx.concatenate([red_gaussian.quats, blue_gaussian.quats]),
            opacity=mx.concatenate([red_gaussian.opacity, blue_gaussian.opacity]),
            sh=mx.concatenate([red_gaussian.sh, blue_gaussian.sh]),
        )

        bg = (0.0, 0.0, 0.0)
        image = render_gaussians(combined, front_camera, background=bg)

        # Center pixel color

        center_r = float(image[32, 32, 0])
        center_b = float(image[32, 32, 2])

        assert center_r > center_b, (
            f"Occlusion incorrect: Red={center_r:.3f} should be > Blue={center_b:.3f}"
        )

    def test_back_gaussian_shows_when_front_transparent(self, front_camera):
        """
        Back Gaussian visible when front is transparent

        Layout:
        - Front: low opacity green
        - Back: high opacity red

        Expected: Red component visible
        """
        # Front Green: low opacity

        front_gaussian = make_colored_gaussian(
            position=[0.0, 0.0, 2.0],
            color_sh=[-3.0, 3.0, -3.0],
            opacity=-2.0,  # sigmoid(-2) ≈ 0.12 ()
        )
        # :

        back_gaussian = make_colored_gaussian(
            position=[0.0, 0.0, 4.0],
            color_sh=[3.0, -3.0, -3.0],
            opacity=3.0,
        )

        combined = GaussianSet(
            positions=mx.concatenate([front_gaussian.positions, back_gaussian.positions]),
            log_scales=mx.concatenate([front_gaussian.log_scales, back_gaussian.log_scales]),
            quats=mx.concatenate([front_gaussian.quats, back_gaussian.quats]),
            opacity=mx.concatenate([front_gaussian.opacity, back_gaussian.opacity]),
            sh=mx.concatenate([front_gaussian.sh, back_gaussian.sh]),
        )

        bg = (0.0, 0.0, 0.0)
        image = render_gaussians(combined, front_camera, background=bg)

        center_r = float(image[32, 32, 0])
        center_g = float(image[32, 32, 1])

        # 、

        assert center_r > 0.3, f"Back red not visible through: R={center_r:.3f}"

    def test_depth_order_invariant_to_input_order(self, front_camera):
        """
        Renders correctly in depth order regardless of input order

        Result should be same even if input order is reversed
        """
        red = make_colored_gaussian([0.0, 0.0, 2.0], [3.0, -3.0, -3.0], 3.0)
        blue = make_colored_gaussian([0.0, 0.0, 4.0], [-3.0, -3.0, 3.0], 3.0)

        # Order 1: Red, Blue

        combined1 = GaussianSet(
            positions=mx.concatenate([red.positions, blue.positions]),
            log_scales=mx.concatenate([red.log_scales, blue.log_scales]),
            quats=mx.concatenate([red.quats, blue.quats]),
            opacity=mx.concatenate([red.opacity, blue.opacity]),
            sh=mx.concatenate([red.sh, blue.sh]),
        )

        # Order 2: Blue, Red (reversed)

        combined2 = GaussianSet(
            positions=mx.concatenate([blue.positions, red.positions]),
            log_scales=mx.concatenate([blue.log_scales, red.log_scales]),
            quats=mx.concatenate([blue.quats, red.quats]),
            opacity=mx.concatenate([blue.opacity, red.opacity]),
            sh=mx.concatenate([blue.sh, red.sh]),
        )

        image1 = render_gaussians(combined1, front_camera)
        image2 = render_gaussians(combined2, front_camera)

        assert mx.allclose(image1[32, 32], image2[32, 32], atol=1e-3), (
            "Result changes based on input order"
        )


# =============================================================================

# T1: depthtest

# =============================================================================


class TestTileDepthSort:
    """Verify Gaussians in tile are sorted by depth (ascending)"""

    def test_tile_gaussians_sorted_by_depth(self, front_camera):
        """Gaussians in tile should be sorted by depth"""
        # Create Gaussians with various depths

        depths = [5.0, 2.0, 8.0, 3.0, 6.0]
        positions = mx.array([[0.0, 0.0, d] for d in depths])

        gaussians = GaussianSet(
            positions=positions,
            log_scales=mx.zeros((5, 3)),
            quats=mx.tile(mx.array([1.0, 0.0, 0.0, 0.0]), (5, 1)),
            opacity=mx.ones(5),
            sh=mx.zeros((5, 3, 16)),
        )

        projected = project_gaussians(gaussians, front_camera)
        tile_bins = build_tile_bins(
            projected,
            front_camera.width,
            front_camera.height,
            tile_size=(16, 16),
        )

        # Retrieve the Gaussian IDs in the tile

        tile_x = front_camera.width // 2 // 16
        tile_y = front_camera.height // 2 // 16
        num_tiles_x = (front_camera.width + 15) // 16
        tile_idx = tile_y * num_tiles_x + tile_x

        start = int(tile_bins.starts[tile_idx])
        end = int(tile_bins.ends[tile_idx])

        if start >= 0 and end > start:
            sorted_ids = tile_bins.gauss_ids_sorted[start:end]
            sorted_depths = [float(projected.depths[int(i)]) for i in sorted_ids]

            for i in range(len(sorted_depths) - 1):
                assert sorted_depths[i] <= sorted_depths[i + 1], (
                    f"Depths are not sorted: {sorted_depths}"
                )


# =============================================================================

# 3 Gaussian test

# =============================================================================


class TestMultipleOcclusion:
    """Occlusion order of multiple Gaussians"""

    def test_three_layer_occlusion(self, front_camera):
        """
        3-layer occlusion: red (front) -> green (middle) -> blue (back)

        Result should have red dominant and blue least
        """
        red = make_colored_gaussian([0.0, 0.0, 2.0], [3.0, -3.0, -3.0], 2.0)
        green = make_colored_gaussian([0.0, 0.0, 3.0], [-3.0, 3.0, -3.0], 2.0)
        blue = make_colored_gaussian([0.0, 0.0, 4.0], [-3.0, -3.0, 3.0], 2.0)

        combined = GaussianSet(
            positions=mx.concatenate([red.positions, green.positions, blue.positions]),
            log_scales=mx.concatenate([red.log_scales, green.log_scales, blue.log_scales]),
            quats=mx.concatenate([red.quats, green.quats, blue.quats]),
            opacity=mx.concatenate([red.opacity, green.opacity, blue.opacity]),
            sh=mx.concatenate([red.sh, green.sh, blue.sh]),
        )

        image = render_gaussians(combined, front_camera, background=(0, 0, 0))

        r = float(image[32, 32, 0])
        g = float(image[32, 32, 1])
        b = float(image[32, 32, 2])

        #  >  >

        assert r > g, f"Red should be greater than green: R={r:.3f}, G={g:.3f}"
        assert g > b, f"Green should be greater than blue: G={g:.3f}, B={b:.3f}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
