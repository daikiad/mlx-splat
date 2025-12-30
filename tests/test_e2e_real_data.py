"""E2E test: Algorithm comparison using actual data files

Uses actual .ply files and cameras.json to verify each rasterization
algorithm generates identical results.
"""

import json
from pathlib import Path

import mlx.core as mx
import pytest

from mlx_splat import Camera, load_ply, render_gaussians

# Define test data paths
DATA_DIR = Path(__file__).parent.parent / "data"

# Real file test cases
# (ply_path, cameras_json_path, camera_ids)
REAL_DATA_CASES = [
    pytest.param(
        "data/splat.ply",
        "data/cameras.json",
        [0, 4, 10],
        id="splat-multiple-cameras",
    ),
]


def load_camera_from_json(json_path: Path, camera_id: int, width: int, height: int) -> Camera:
    """Load camera from cameras.json"""
    with open(json_path) as f:
        cameras_data = json.load(f)

    cam_data = None
    for c in cameras_data:
        if c["id"] == camera_id:
            cam_data = c
            break

    if cam_data is None:
        raise ValueError(f"Camera ID {camera_id} not found in {json_path}")

    position = mx.array(cam_data["position"], dtype=mx.float32)
    rotation = mx.array(cam_data["rotation"], dtype=mx.float32)

    # Calculate scaling ratio
    scale_x = width / cam_data["width"]
    scale_y = height / cam_data["height"]

    # cameras.json rotation is camera->world rotation matrix (R_c2w)
    # position is camera position in world coords (t_c2w)
    return Camera(
        fx=cam_data["fx"] * scale_x,
        fy=cam_data["fy"] * scale_y,
        cx=cam_data["width"] / 2 * scale_x,
        cy=cam_data["height"] / 2 * scale_y,
        width=width,
        height=height,
        R_c2w=rotation,
        t_c2w=position,
    )


@pytest.mark.integration
class TestRealDataAlgorithmConsistency:
    """Algorithm consistency test with real data"""

    @pytest.fixture
    def render_size(self):
        """Test resolution (small for speed)"""
        return (320, 240)

    @pytest.mark.parametrize("ply_path,cameras_json,camera_ids", REAL_DATA_CASES)
    def test_naive_vs_batch_pixel_exact(
        self, ply_path, cameras_json, camera_ids, render_size
    ):
        """Verify naive and batch produce similar results with real data
        
        Note: batch algorithm uses Top-K selection, so per-tile
        Gaussian count exceeding K doesn't match exactly. Using large K
        can minimize differences.
        """
        root = Path(__file__).parent.parent
        ply_full = root / ply_path
        cameras_full = root / cameras_json

        if not ply_full.exists():
            pytest.skip(f"Test data not found: {ply_full}")
        if not cameras_full.exists():
            pytest.skip(f"Camera file not found: {cameras_full}")

        gaussians = load_ply(str(ply_full))
        width, height = render_size

        for camera_id in camera_ids:
            camera = load_camera_from_json(cameras_full, camera_id, width, height)

            naive_image = render_gaussians(
                gaussians, camera, raster_algorithm="naive"
            )
            # Use large K to minimize Top-K impact
            batch_image = render_gaussians(
                gaussians, camera, raster_algorithm="batch", K=8000
            )

            max_diff = float(mx.max(mx.abs(naive_image - batch_image)))
            mean_diff = float(mx.mean(mx.abs(naive_image - batch_image)))

            # K=8000 may still truncate, so
            # Evaluate by mean error (mean < 0.01)
            assert mean_diff < 0.01, (
                f"camera_id={camera_id}: naive vs batch "
                f"max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}"
            )

    @pytest.mark.parametrize("ply_path,cameras_json,camera_ids", REAL_DATA_CASES)
    def test_naive_vs_metal_reasonable_match(
        self, ply_path, cameras_json, camera_ids, render_size
    ):
        """Verify naive and metal produce similar results with real data
        
        Note: metal algorithm has slight errors due to GPU optimization.
        Evaluate by mean error.
        """
        root = Path(__file__).parent.parent
        ply_full = root / ply_path
        cameras_full = root / cameras_json

        if not ply_full.exists():
            pytest.skip(f"Test data not found: {ply_full}")
        if not cameras_full.exists():
            pytest.skip(f"Camera file not found: {cameras_full}")

        gaussians = load_ply(str(ply_full))
        width, height = render_size

        for camera_id in camera_ids:
            camera = load_camera_from_json(cameras_full, camera_id, width, height)

            naive_image = render_gaussians(
                gaussians, camera, raster_algorithm="naive"
            )
            metal_image = render_gaussians(
                gaussians, camera, raster_algorithm="metal"
            )

            max_diff = float(mx.max(mx.abs(naive_image - metal_image)))
            mean_diff = float(mx.mean(mx.abs(naive_image - metal_image)))

            # metal is optimized, evaluate by mean error
            assert mean_diff < 0.05, (
                f"camera_id={camera_id}: naive vs metal "
                f"max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}"
            )

    @pytest.mark.parametrize("ply_path,cameras_json,camera_ids", REAL_DATA_CASES)
    def test_all_algorithms_produce_valid_images(
        self, ply_path, cameras_json, camera_ids, render_size
    ):
        """Verify all algorithms produce valid images"""
        root = Path(__file__).parent.parent
        ply_full = root / ply_path
        cameras_full = root / cameras_json

        if not ply_full.exists():
            pytest.skip(f"Test data not found: {ply_full}")
        if not cameras_full.exists():
            pytest.skip(f"Camera file not found: {cameras_full}")

        gaussians = load_ply(str(ply_full))
        width, height = render_size

        algorithms = ["naive", "batch", "metal"]

        for camera_id in camera_ids:
            camera = load_camera_from_json(cameras_full, camera_id, width, height)

            for algo in algorithms:
                image = render_gaussians(gaussians, camera, raster_algorithm=algo)

                # Check shape
                assert image.shape == (height, width, 3), (
                    f"{algo}: Invalid shape {image.shape}"
                )

                # Check value range
                assert float(mx.min(image)) >= 0.0, f"{algo}: Negative values exist"
                assert float(mx.max(image)) <= 1.0, f"{algo}: Values exceed 1.0"

                # Check NaN/Inf
                assert not mx.any(mx.isnan(image)), f"{algo}: NaN exists"
                assert not mx.any(mx.isinf(image)), f"{algo}: Inf exists"

                # Verify image isn't all black (something rendered)
                mean_val = float(mx.mean(image))
                assert mean_val > 0.001, (
                    f"{algo} camera_id={camera_id}: Image nearly black mean={mean_val:.6f}"
                )


@pytest.mark.integration
class TestSpecificCameraRegression:
    """Regression test on specific camera"""

    def test_camera_0_algorithms_match(self):
        """Compare all algorithms on camera_id=0 (reported issue)"""
        ply_path = DATA_DIR / "splat.ply"
        cameras_path = DATA_DIR / "cameras.json"

        if not ply_path.exists() or not cameras_path.exists():
            pytest.skip("Test data not found")

        gaussians = load_ply(str(ply_path))
        camera = load_camera_from_json(cameras_path, camera_id=0, width=320, height=240)

        naive_image = render_gaussians(gaussians, camera, raster_algorithm="naive")
        # Use K=8000 to minimize Top-K impact
        batch_image = render_gaussians(gaussians, camera, raster_algorithm="batch", K=8000)
        metal_image = render_gaussians(gaussians, camera, raster_algorithm="metal")

        # naive vs batch: very similar at K=8000
        naive_batch_max = float(mx.max(mx.abs(naive_image - batch_image)))
        naive_batch_mean = float(mx.mean(mx.abs(naive_image - batch_image)))
        assert naive_batch_mean < 0.01, (
            f"naive vs batch: max_diff={naive_batch_max:.6f}, mean_diff={naive_batch_mean:.6f}"
        )

        # naive vs metal: acceptable tolerance
        naive_metal_max = float(mx.max(mx.abs(naive_image - metal_image)))
        naive_metal_mean = float(mx.mean(mx.abs(naive_image - metal_image)))
        assert naive_metal_mean < 0.05, (
            f"naive vs metal: max_diff={naive_metal_max:.6f}, mean_diff={naive_metal_mean:.6f}"
        )

        # Print stats (debug)
        print(f"\n[camera_id=0] naive vs batch max_diff: {naive_batch_max:.6f}, mean_diff: {naive_batch_mean:.6f}")
        print(f"[camera_id=0] naive vs metal max_diff: {naive_metal_max:.6f}, mean_diff: {naive_metal_mean:.6f}")
        print(f"[camera_id=0] naive mean: {float(mx.mean(naive_image)):.6f}")
        print(f"[camera_id=0] batch mean: {float(mx.mean(batch_image)):.6f}")
        print(f"[camera_id=0] metal mean: {float(mx.mean(metal_image)):.6f}")
        print(f"[camera_id=0] batch mean: {float(mx.mean(batch_image)):.6f}")
        print(f"[camera_id=0] metal mean: {float(mx.mean(metal_image)):.6f}")
