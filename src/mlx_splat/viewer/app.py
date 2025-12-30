"""DearPyGui-based 3D Gaussian Splatting Viewer Application.

Provides an interactive 3D Gaussian Splatting rendering viewer.
"""

import array
import os
import time

import numpy as np

try:
    import dearpygui.dearpygui as dpg
except ImportError:
    dpg = None

import contextlib

import mlx.core as mx

import mlx_splat
from mlx_splat.viewer.camera import (
    OrbitState,
    apply_arcball_drag,
    axis_angle_to_rotation_matrix,
    camera_basis_from_orbit,
    compute_camera_from_orbit,
    compute_point_cloud_centroid,
    extract_yaw_pitch_roll_from_R,
    override_camera_intrinsics,
    pan_lookat_point,
    pan_target,
    rotation_yaw_pitch_roll,
    simple_zoom,
)

# Constant roll applied to viewer camera to match render_3dgs orientation
RENDER_ROLL_BIAS = np.pi / 2.0  # +90 degrees


def render_frame(
    gaussians,
    camera: mlx_splat.Camera,
    background: tuple[float, float, float],
    projection_algorithm: str,
    raster_algorithm: str,
    tile_algorithm: str,
    tile_size: tuple[int, int],
    max_gaussians_per_tile: int,
    sigma_cut: float,
    eps: float,
    clip_thresh: float,
):
    """Render a frame using mlx_splat."""
    image = mlx_splat.render_gaussians(
        gaussians,
        camera,
        background=background,
        projection_algorithm=projection_algorithm,
        tile_algorithm=tile_algorithm,
        raster_algorithm=raster_algorithm,
        tile_size=tile_size,
        verbose=False,
        max_gaussians_per_tile=max_gaussians_per_tile,
        sigma_cut=sigma_cut,
        eps=eps,
        clip_thresh=clip_thresh,
    )
    mx.eval(image)
    img = np.array(image)
    img = np.clip(img, 0.0, 1.0)
    img8 = (img * 255.0 + 0.5).astype(np.uint8)
    return img8


class DearPyGuiViewer:
    """DearPyGui-based 3D Gaussian Splatting viewer."""

    def __init__(
        self,
        gaussians,
        orbit: OrbitState,
        display_width: int,
        display_height: int,
        w0: int,
        h0: int,
        fx0: float,
        fy0: float,
        cx0: float,
        cy0: float,
        args,
        initial_cameras=None,
        point_cloud_centroid=None,
    ):
        self.gaussians = gaussians
        self.orbit = orbit
        self.display_width = display_width
        self.display_height = display_height
        self.w0 = w0
        self.h0 = h0
        self.fx0 = fx0
        self.fy0 = fy0
        self.cx0 = cx0
        self.cy0 = cy0
        self.args = args
        self.initial_cameras = initial_cameras
        self.point_cloud_centroid = point_cloud_centroid

        # Input state
        self.left_down = False
        self.middle_down = False
        self.right_down = False
        self.last_mouse = None
        self.dirty = True

        # Performance tracking
        self.last_render_ms = 0.0
        self.fps_ema = 0.0
        self.frame_count = 0
        self.last_fps_time = time.time()

        # UI state
        self.show_axis = True
        self.show_camera_info = True
        self.show_fps = True
        self.log_camera = bool(args.log_camera)
        self._updating_from_ui = False
        self._render_area_pos = (0, 0)
        self._drag_active = False
        self._last_drag_delta = {0: (0, 0), 1: (0, 0), 2: (0, 0)}
        self._camera_input_cooldown = 0

        # Sensitivity settings
        self.orbit_sens = float(args.orbit_sensitivity)
        self.roll_sens = float(args.roll_sensitivity)
        self.pan_sens = float(args.pan_sensitivity)
        self.wheel_sens = float(args.wheel_sensitivity)
        self.dolly_drag_sens = 0.0035

        # Render parameters
        self.clip_thresh = 0.01
        self.sigma_cut = float(args.sigma_cut)
        self.max_gaussians = int(args.max_gaussians_per_tile)

        # Algorithm selection (can be changed in UI)
        self.projection_algorithm = "fast"  # "fast" or "standard"
        self.raster_algorithm = args.algorithm  # "naive", "batch", or "metal"
        self.tile_algorithm = args.tile_algorithm  # "global" only

        # Pre-allocate texture buffer (RGBA float32 for macOS Metal)
        self._texture_buffer = array.array("f", [0.0] * (display_width * display_height * 4))

        # First render flag for PNG save
        self.first_render_done = False

        # Texture tag tracking
        self._texture_id = 0
        self._current_texture_tag = "render_texture"

    def _update_texture(self, img_uint8: np.ndarray):
        """Convert RGB uint8 to RGBA float32 and update texture."""
        h, w = img_uint8.shape[:2]

        expected_size = self.display_width * self.display_height * 4
        actual_size = h * w * 4
        if expected_size != actual_size:
            print(
                f"⚠️ Texture size mismatch: expected {self.display_width}x{self.display_height}, got {w}x{h}"
            )

        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[:, :, :3] = img_uint8.astype(np.float32) / 255.0
        flat = rgba.ravel()
        for i in range(len(flat)):
            self._texture_buffer[i] = flat[i]
        texture_tag = getattr(self, "_current_texture_tag", "render_texture")
        dpg.set_value(texture_tag, self._texture_buffer)

    def _render_scene(self):
        """Render the 3DGS scene."""
        W, H = self.display_width, self.display_height
        fx_eff, fy_eff, cx_eff, cy_eff = override_camera_intrinsics(
            self.w0, self.h0, self.fx0, self.fy0, W, H
        )
        cam = compute_camera_from_orbit(self.orbit, W, H, fx_eff, fy_eff, cx_eff, cy_eff)

        if self.log_camera:
            right, up, forward = camera_basis_from_orbit(self.orbit)
            cam_pos = self.orbit.target - forward * self.orbit.distance
            print(
                f"[cam] {W}x{H} fx={fx_eff:.1f} dist={self.orbit.distance:.3f} "
                f"pos={np.round(cam_pos, 3)} target={np.round(self.orbit.target, 3)}"
            )

        img8 = render_frame(
            self.gaussians,
            cam,
            tuple(self.args.background),
            self.projection_algorithm,
            self.raster_algorithm,
            self.tile_algorithm,
            tuple(self.args.tile_size),
            self.max_gaussians,
            self.sigma_cut,
            self.args.eps,
            self.clip_thresh,
        )

        if not self.first_render_done and (self.args.save_png or self.args.save_and_exit):
            self._save_png(img8)

        self.first_render_done = True
        return img8, cam

    def _resize_display(self, new_width: int, new_height: int):
        """Resize display resolution and recreate texture."""
        new_width = max(16, new_width)
        new_height = max(16, new_height)

        if new_width == self.display_width and new_height == self.display_height:
            return

        _old_width, old_height = self.display_width, self.display_height
        self.display_width = new_width
        self.display_height = new_height

        height_scale = new_height / old_height
        self.fx0 = self.fx0 * height_scale
        self.fy0 = self.fy0 * height_scale
        self.cx0 = new_width / 2.0
        self.cy0 = new_height / 2.0
        self.w0 = new_width
        self.h0 = new_height

        self._texture_buffer = array.array("f", [0.0] * (new_width * new_height * 4))

        self._texture_id = getattr(self, "_texture_id", 0) + 1
        new_texture_tag = f"render_texture_{self._texture_id}"
        old_texture_tag = (
            f"render_texture_{self._texture_id - 1}" if self._texture_id > 1 else "render_texture"
        )

        with dpg.texture_registry():
            dpg.add_raw_texture(
                width=new_width,
                height=new_height,
                default_value=self._texture_buffer,
                format=dpg.mvFormat_Float_rgba,
                tag=new_texture_tag,
            )

        if dpg.does_item_exist("render_image"):
            dpg.configure_item(
                "render_image", texture_tag=new_texture_tag, pmax=(new_width, new_height)
            )

        if dpg.does_item_exist("main_drawlist"):
            dpg.configure_item("main_drawlist", width=new_width, height=new_height)

        # Update child_window size to match new display size
        if dpg.does_item_exist("render_child_window"):
            dpg.configure_item(
                "render_child_window",
                width=new_width + 10,
                height=new_height + 10,
            )

        if dpg.does_item_exist(old_texture_tag):
            with contextlib.suppress(Exception):
                dpg.delete_item(old_texture_tag)

        self._current_texture_tag = new_texture_tag

        sidebar_width = 280
        padding = 40
        window_width = new_width + sidebar_width + padding
        window_height = new_height + padding + 40
        dpg.set_viewport_width(window_width)
        dpg.set_viewport_height(window_height)

        if dpg.does_item_exist("input_width"):
            dpg.set_value("input_width", new_width)
        if dpg.does_item_exist("input_height"):
            dpg.set_value("input_height", new_height)

        self.dirty = True

    def _save_png(self, img8: np.ndarray):
        """Save rendered image as PNG."""
        from PIL import Image as PILImage

        print(f"\n📸 PNG saved: {self.args.output_path}")
        output_dir = os.path.dirname(self.args.output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        pil_image = PILImage.fromarray(img8)
        pil_image.save(self.args.output_path)
        file_size = os.path.getsize(self.args.output_path) / 1024
        print(f"✅ Save complete: {file_size:.0f} KB")
        print(f"📐 Resolution: {img8.shape[1]}x{img8.shape[0]}")

        if self.args.save_and_exit:
            print("🚪 --save_and_exit: Exiting now")
            dpg.stop_dearpygui()

    def _update_camera_info(self, cam):
        """Update camera info panel."""
        if self._camera_input_cooldown > 0:
            self._camera_input_cooldown -= 1
            return

        camera_inputs = [
            "input_distance",
            "input_rotation",
            "input_target",
            "input_fov",
            "input_pos",
        ]
        for input_tag in camera_inputs:
            if dpg.does_item_exist(input_tag) and dpg.is_item_active(input_tag):
                return

        right, up, forward = camera_basis_from_orbit(self.orbit)
        camera_pos = self.orbit.target - forward * self.orbit.distance

        display_yaw, display_pitch, display_roll = extract_yaw_pitch_roll_from_R(self.orbit.R)

        dpg.set_value("input_pos", [camera_pos[0], camera_pos[1], camera_pos[2]])

        dpg.set_value("input_distance", self.orbit.distance)
        dpg.set_value(
            "input_rotation",
            [np.degrees(display_yaw), np.degrees(display_pitch), np.degrees(display_roll)],
        )
        dpg.set_value(
            "input_target", [self.orbit.target[0], self.orbit.target[1], self.orbit.target[2]]
        )

        # Calculate vertical FOV (vFOV) from vertical focal length
        vfov = 2 * np.degrees(np.arctan(self.display_height / (2 * self.fy0)))
        dpg.set_value("input_fov", vfov)

    def _update_fps(self):
        """Update FPS display."""
        self.frame_count += 1
        now = time.time()
        elapsed = now - self.last_fps_time
        if elapsed >= 0.5:
            fps = self.frame_count / elapsed
            self.fps_ema = 0.9 * self.fps_ema + 0.1 * fps if self.fps_ema > 0 else fps
            dpg.set_value(
                "fps_text",
                f"FPS: {self.fps_ema:5.1f}   render: {self.last_render_ms:6.1f} ms",
            )
            self.frame_count = 0
            self.last_fps_time = now

    def _draw_3d_axis(self, cam):
        """Draw 3D axis overlay using DearPyGui drawlist."""
        dpg.delete_item("axis_drawlist", children_only=True)

        axis_length = 0.3
        origin_world = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        x_axis_world = np.array([axis_length, 0.0, 0.0], dtype=np.float32)
        y_axis_world = np.array([0.0, axis_length, 0.0], dtype=np.float32)
        z_axis_world = np.array([0.0, 0.0, axis_length], dtype=np.float32)

        def world_to_screen(point_world):
            w2c_R = np.array(cam.w2c_R)
            w2c_t = np.array(cam.w2c_t)
            point_cam = w2c_R @ point_world + w2c_t
            if point_cam[2] <= 0.1:
                return None
            x_screen = cam.fx * (point_cam[0] / point_cam[2]) + cam.cx
            y_screen = cam.fy * (point_cam[1] / point_cam[2]) + cam.cy
            if 0 <= x_screen < cam.width and 0 <= y_screen < cam.height:
                return float(x_screen), float(y_screen)
            return None

        origin_screen = world_to_screen(origin_world)
        x_screen = world_to_screen(x_axis_world)
        y_screen = world_to_screen(y_axis_world)
        z_screen = world_to_screen(z_axis_world)

        if origin_screen is not None:
            if x_screen is not None:
                dpg.draw_line(
                    origin_screen,
                    x_screen,
                    color=(255, 64, 64, 255),
                    thickness=3,
                    parent="axis_drawlist",
                )
                dpg.draw_circle(x_screen, 4, color=(255, 64, 64, 255), parent="axis_drawlist")
            if y_screen is not None:
                dpg.draw_line(
                    origin_screen,
                    y_screen,
                    color=(64, 255, 64, 255),
                    thickness=3,
                    parent="axis_drawlist",
                )
                dpg.draw_circle(y_screen, 4, color=(64, 255, 64, 255), parent="axis_drawlist")
            if z_screen is not None:
                dpg.draw_line(
                    origin_screen,
                    z_screen,
                    color=(64, 128, 255, 255),
                    thickness=3,
                    parent="axis_drawlist",
                )
                dpg.draw_circle(z_screen, 4, color=(64, 128, 255, 255), parent="axis_drawlist")
            dpg.draw_circle(origin_screen, 5, color=(255, 255, 255, 255), parent="axis_drawlist")

    def _save_screenshot(self):
        """Open Finder save dialog to save rendered image."""
        import datetime
        import subprocess

        from PIL import Image as PILImage

        # Render current frame first
        img8, _ = self._render_scene()

        # Generate default filename
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        default_filename = f"render_{timestamp}.png"

        # Use AppleScript to show native save dialog (macOS)
        script = f'''
        set defaultName to "{default_filename}"
        set savePath to POSIX path of (choose file name with prompt "Save Rendered Image" default name defaultName)
        return savePath
        '''

        try:
            result = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=60,
            )
            output_path = result.stdout.strip()

            if output_path and result.returncode == 0:
                # Ensure .png extension
                if not output_path.lower().endswith(".png"):
                    output_path += ".png"

                pil_image = PILImage.fromarray(img8)
                pil_image.save(output_path)
                file_size = os.path.getsize(output_path) / 1024
                print(f"📸 Screenshot saved: {output_path} ({file_size:.0f} KB)")
            elif result.returncode != 0:
                # User cancelled
                print("💡 Save cancelled")
        except subprocess.TimeoutExpired:
            print("⚠️ Save dialog timed out")
        except Exception as e:
            print(f"⚠️ Save dialog error: {e}")

    def _open_file(self):
        """Open file dialog to load a new PLY file."""
        import subprocess

        script = """
        set selectedFile to POSIX path of (choose file of type {"ply"} with prompt "Open PLY File")
        return selectedFile
        """

        try:
            result = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=60,
            )
            file_path = result.stdout.strip()

            if file_path and result.returncode == 0:
                # Reload with new PLY file
                try:
                    from mlx_splat.io_utils import load_ply

                    print(f"Loading {file_path}...")
                    self.gaussians = load_ply(file_path)
                    self.point_cloud_centroid = compute_point_cloud_centroid(
                        self.gaussians.positions
                    )
                    print(f"Loaded {len(self.gaussians)} gaussians from {file_path}")

                    # Reset camera to fit new scene
                    if self.args.cameras and self.initial_cameras:
                        cam0 = self.initial_cameras[self.args.camera_id]
                        init_pos = np.array(cam0.t_c2w, dtype=np.float32)
                        scene_distance = float(np.linalg.norm(init_pos - self.point_cloud_centroid))
                    else:
                        scene_distance = 5.0
                    look_dir = self.point_cloud_centroid - (
                        self.point_cloud_centroid + np.array([1, 0, 0])
                    )
                    look_dir = look_dir / (np.linalg.norm(look_dir) + 1e-8)
                    self.orbit = OrbitState(
                        distance=scene_distance,
                        target=self.point_cloud_centroid.copy(),
                        R=rotation_yaw_pitch_roll(
                            float(np.arctan2(look_dir[0], look_dir[2])),
                            float(np.arcsin(np.clip(-look_dir[1], -1.0, 1.0))),
                            0.0,
                        ),
                    )
                    self.dirty = True
                    print("Camera reset to fit new scene")
                except Exception as e:
                    print(f"Error loading file: {e}")
        except subprocess.TimeoutExpired:
            print("⚠️ File dialog timed out")
        except Exception as e:
            print(f"⚠️ File dialog error: {e}")

    def _show_about(self):
        """Show about dialog."""
        print("3DGS Viewer v0.1.0")
        print("MLX-based 3D Gaussian Splatting renderer for Apple Silicon")

    def _on_mouse_down(self, sender, app_data):
        """Handle mouse button press."""
        button = app_data[0]
        hold_time = app_data[1]

        if hold_time > 0.05:
            return

        if button == 0:
            self.left_down = True
            self._drag_active = True
            self.last_mouse = None
        elif button == 1:
            self.right_down = True
            self._drag_active = True
            self.last_mouse = None
        elif button == 2:
            self.middle_down = True
            self._drag_active = True
            self.last_mouse = None

    def _on_mouse_up(self, sender, app_data):
        """Handle mouse button release."""
        button = app_data[0] if isinstance(app_data, list | tuple) else app_data
        if button == 0:
            self.left_down = False
        elif button == 1:
            self.right_down = False
        elif button == 2:
            self.middle_down = False

        if not (self.left_down or self.middle_down or self.right_down):
            self._drag_active = False

    def _on_mouse_move(self, sender, app_data):
        """Handle mouse movement for camera control."""
        if not self._drag_active:
            return
        if not (self.left_down or self.middle_down or self.right_down):
            return

        current_x = app_data[0]
        current_y = app_data[1]

        if self.last_mouse is None:
            rx, ry = self._render_area_pos
            in_render_area = (
                rx <= current_x <= rx + self.display_width
                and ry <= current_y <= ry + self.display_height
            )
            if not in_render_area:
                self._drag_active = False
                return
            self.last_mouse = (current_x, current_y)
            return

        dx = current_x - self.last_mouse[0]
        dy = current_y - self.last_mouse[1]
        self.last_mouse = (current_x, current_y)

        if abs(dx) < 0.5 and abs(dy) < 0.5:
            return

        if self.left_down:
            button = 0
        elif self.right_down:
            button = 1
        elif self.middle_down:
            button = 2
        else:
            return

        shift = dpg.is_key_down(dpg.mvKey_LShift) or dpg.is_key_down(dpg.mvKey_RShift)
        ctrl = dpg.is_key_down(dpg.mvKey_LControl) or dpg.is_key_down(dpg.mvKey_RControl)

        if button == 2:  # Middle
            if shift and not ctrl:
                dx_r = -(dx * np.cos(-RENDER_ROLL_BIAS) - dy * np.sin(-RENDER_ROLL_BIAS))
                dy_r = -(dx * np.sin(-RENDER_ROLL_BIAS) + dy * np.cos(-RENDER_ROLL_BIAS))
                pan_lookat_point(self.orbit, dx_r, dy_r, self.pan_sens)
            elif ctrl and not shift:
                zoom_ratio = self.dolly_drag_sens * abs(dy)
                zoom_ratio = float(np.clip(zoom_ratio, 0, 0.15))
                factor = 1.0 + zoom_ratio if dy > 0 else 1.0 - zoom_ratio
                simple_zoom(self.orbit, factor)
            else:
                self._apply_arcball(dx, dy)
            self.dirty = True

        elif button == 0:  # Left
            if shift:
                dx_r = -(dx * np.cos(-RENDER_ROLL_BIAS) - dy * np.sin(-RENDER_ROLL_BIAS))
                dy_r = -(dx * np.sin(-RENDER_ROLL_BIAS) + dy * np.cos(-RENDER_ROLL_BIAS))
                pan_lookat_point(self.orbit, dx_r, dy_r, self.pan_sens)
            else:
                self._apply_arcball(dx, dy)
            self.dirty = True

        elif button == 1:  # Right
            dx_r = -(dx * np.cos(-RENDER_ROLL_BIAS) - dy * np.sin(-RENDER_ROLL_BIAS))
            dy_r = -(dx * np.sin(-RENDER_ROLL_BIAS) + dy * np.cos(-RENDER_ROLL_BIAS))
            pan_lookat_point(self.orbit, dx_r, dy_r, self.pan_sens)
            self.dirty = True

    def _apply_arcball(self, dx: float, dy: float):
        """Apply arcball rotation from mouse delta."""
        if self.last_mouse is None:
            return

        cx = float(self.display_width) * 0.5
        cy = float(self.display_height) * 0.5

        rx, ry = self._render_area_pos
        curr_x = self.last_mouse[0] - rx
        curr_y = self.last_mouse[1] - ry
        last_x = curr_x - dx
        last_y = curr_y - dy

        c = np.cos(-RENDER_ROLL_BIAS)
        s = np.sin(-RENDER_ROLL_BIAS)
        ldx, ldy = last_x - cx, last_y - cy
        ndx, ndy = curr_x - cx, curr_y - cy
        lxr = cx + (ldx * c - ldy * s)
        lyr = cy + (ldx * s + ldy * c)
        mxr = cx + (ndx * c - ndy * s)
        myr = cy + (ndx * s + ndy * c)

        apply_arcball_drag(self.orbit, lxr, lyr, mxr, myr, self.display_width, self.display_height)

    def _on_mouse_wheel(self, sender, app_data):
        """Handle mouse wheel for zoom (only when cursor is in viewport)."""
        # Check if mouse is hovering over the drawlist (render area)
        try:
            if not dpg.is_item_hovered("main_drawlist"):
                return
        except Exception:
            # Fallback: check mouse position
            mouse_pos = dpg.get_mouse_pos()
            rx, ry = self._render_area_pos
            in_render_area = (
                rx <= mouse_pos[0] <= rx + self.display_width
                and ry <= mouse_pos[1] <= ry + self.display_height
            )
            if not in_render_area:
                return

        delta = app_data
        zoom_ratio = self.wheel_sens
        factor = 1.0 - zoom_ratio if delta > 0 else 1.0 + zoom_ratio
        simple_zoom(self.orbit, factor)
        self.dirty = True

    def _is_viewport_hovered(self):
        """Check if the 3D viewport is currently hovered by the mouse."""
        try:
            return dpg.is_item_hovered("main_drawlist")
        except Exception:
            # Fallback: check mouse position
            mouse_pos = dpg.get_mouse_pos()
            rx, ry = self._render_area_pos
            return (
                rx <= mouse_pos[0] <= rx + self.display_width
                and ry <= mouse_pos[1] <= ry + self.display_height
            )

    def _is_ui_input_active(self):
        """Check if any UI input field is currently active."""
        # List of input field tags that should block camera controls
        input_tags = [
            "input_pos",
            "input_target",
            "input_distance",
            "input_rotation",
            "input_fov",
            "input_width",
            "input_height",
            "input_clip_thresh",
            "input_sigma_cut",
            "input_max_gaussians",
        ]
        return any(dpg.does_item_exist(tag) and dpg.is_item_active(tag) for tag in input_tags)

    def _on_key_press(self, sender, app_data):
        """Handle key press events."""
        # Skip camera controls if UI input is active or viewport not hovered
        if self._is_ui_input_active():
            return

        # Global keys that work regardless of viewport focus
        key = app_data
        if key == dpg.mvKey_Escape:
            dpg.stop_dearpygui()
            return
        elif key == dpg.mvKey_P:
            self._save_screenshot()
            return

        # Camera controls only when viewport is hovered
        if not self._is_viewport_hovered():
            return

        if key == dpg.mvKey_R:
            self._reset_camera()
        elif key == dpg.mvKey_C:
            self.show_camera_info = not self.show_camera_info
            dpg.configure_item("camera_panel", show=self.show_camera_info)
            self.dirty = True
        elif key == dpg.mvKey_F:
            self.show_fps = not self.show_fps
            dpg.configure_item("fps_text", show=self.show_fps)
        elif key == dpg.mvKey_X:
            self.show_axis = not self.show_axis
            dpg.configure_item("axis_drawlist", show=self.show_axis)
            self.dirty = True
        elif key == dpg.mvKey_L:
            self.log_camera = not self.log_camera
            print(f"[viewer] log_camera={'ON' if self.log_camera else 'OFF'}")

    def _reset_camera(self):
        """Reset camera to initial position."""
        if self.args.cameras and self.initial_cameras:
            cam0 = self.initial_cameras[self.args.camera_id]
            init_pos = np.array(cam0.t_c2w, dtype=np.float32)
            scene_distance = float(np.linalg.norm(init_pos - self.point_cloud_centroid))
            look_dir = self.point_cloud_centroid - init_pos
            look_dir = look_dir / (np.linalg.norm(look_dir) + 1e-8)
            initial_yaw = float(np.arctan2(look_dir[0], look_dir[2]))
            initial_pitch = float(np.arcsin(np.clip(-look_dir[1], -1.0, 1.0)))
            self.orbit = OrbitState(
                distance=scene_distance,
                target=self.point_cloud_centroid.copy(),
                R=rotation_yaw_pitch_roll(initial_yaw, initial_pitch, 0.0),
            )
        else:
            self.orbit = OrbitState(
                distance=max(self.orbit.distance, 1.0),
                target=self.point_cloud_centroid.copy(),
                R=rotation_yaw_pitch_roll(0.0, 0.0, 0.0),
            )
        self.dirty = True

    def _check_continuous_keys(self):
        """Check continuously held keys for camera control."""
        # Skip camera controls if UI input is active or viewport not hovered
        if self._is_ui_input_active():
            return
        if not self._is_viewport_hovered():
            return

        changed = False

        if dpg.is_key_down(dpg.mvKey_Q):
            roll_delta = 2.0 * self.roll_sens
            forward = self.orbit.R[:, 2]
            R_roll = axis_angle_to_rotation_matrix(forward, roll_delta)
            self.orbit.R = (R_roll @ self.orbit.R).astype(np.float32)
            changed = True
        if dpg.is_key_down(dpg.mvKey_E):
            roll_delta = -2.0 * self.roll_sens
            forward = self.orbit.R[:, 2]
            R_roll = axis_angle_to_rotation_matrix(forward, roll_delta)
            self.orbit.R = (R_roll @ self.orbit.R).astype(np.float32)
            changed = True
        if dpg.is_key_down(dpg.mvKey_W):
            self.orbit.distance = max(0.2, self.orbit.distance * 0.98)
            changed = True
        if dpg.is_key_down(dpg.mvKey_S):
            self.orbit.distance = min(1000.0, self.orbit.distance / 0.98)
            changed = True

        pan_px = 4.0
        if dpg.is_key_down(dpg.mvKey_Left):
            pan_target(self.orbit, -pan_px * self.pan_sens, 0.0, self.fx0, self.fy0)
            changed = True
        if dpg.is_key_down(dpg.mvKey_Right):
            pan_target(self.orbit, pan_px * self.pan_sens, 0.0, self.fx0, self.fy0)
            changed = True
        if dpg.is_key_down(dpg.mvKey_Up):
            pan_target(self.orbit, 0.0, -pan_px * self.pan_sens, self.fx0, self.fy0)
            changed = True
        if dpg.is_key_down(dpg.mvKey_Down):
            pan_target(self.orbit, 0.0, pan_px * self.pan_sens, self.fx0, self.fy0)
            changed = True

        if changed:
            self.dirty = True

    def _on_camera_input(self, sender, app_data):
        """Handle camera parameter input changes from UI."""
        try:
            tag = dpg.get_item_alias(sender) if isinstance(sender, int) else sender
        except Exception:
            tag = str(sender)

        self._camera_input_cooldown = 5

        if tag == "input_distance":
            self.orbit.distance = max(0.1, float(app_data))
        elif tag == "input_rotation":
            # Normalize angles to appropriate ranges
            # Yaw: -180° to +180°
            yaw_deg = float(app_data[0])
            yaw_deg = ((yaw_deg + 180) % 360) - 180  # Normalize to [-180, 180]
            yaw = np.radians(yaw_deg)

            # Pitch: -89° to +89° (avoid gimbal lock at poles)
            pitch_deg = np.clip(float(app_data[1]), -89.0, 89.0)
            pitch = np.radians(pitch_deg)

            # Roll: -180° to +180°
            roll_deg = float(app_data[2])
            roll_deg = ((roll_deg + 180) % 360) - 180  # Normalize to [-180, 180]
            roll = np.radians(roll_deg)

            self.orbit.R = rotation_yaw_pitch_roll(yaw, pitch, roll)
        elif tag == "input_pos":
            forward = self.orbit.R[:, 2]
            new_pos = np.array([float(app_data[0]), float(app_data[1]), float(app_data[2])])
            self.orbit.target = new_pos + forward * self.orbit.distance
        elif tag == "input_target":
            self.orbit.target = np.array(
                [float(app_data[0]), float(app_data[1]), float(app_data[2])]
            )
        elif tag == "input_fov":
            # Update vertical focal length from vFOV (vertical field of view)
            vfov_rad = np.radians(float(app_data))
            self.fy0 = self.display_height / (2 * np.tan(vfov_rad / 2))
            self.fx0 = self.fy0
        elif tag == "input_width":
            new_width = int(app_data)
            if new_width >= 64 and new_width != self.display_width:
                self._resize_display(new_width, self.display_height)
        elif tag == "input_height":
            new_height = int(app_data)
            if new_height >= 64 and new_height != self.display_height:
                self._resize_display(self.display_width, new_height)
        self.dirty = True

    def _on_algorithm_change(self, sender, app_data):
        """Handle algorithm selection changes."""
        try:
            tag = dpg.get_item_alias(sender) if isinstance(sender, int) else sender
        except Exception:
            tag = str(sender)

        if tag == "combo_projection":
            self.projection_algorithm = app_data
        elif tag == "combo_raster":
            self.raster_algorithm = app_data

        self.dirty = True

    def _on_render_param_change(self, sender, app_data):
        """Handle render parameter changes."""
        try:
            tag = dpg.get_item_alias(sender) if isinstance(sender, int) else sender
        except Exception:
            tag = str(sender)

        if tag == "input_clip_thresh":
            self.clip_thresh = float(app_data)
        elif tag == "input_sigma_cut":
            self.sigma_cut = float(app_data)
        elif tag == "input_max_gaussians":
            self.max_gaussians = int(app_data)

        self.dirty = True

    def setup_ui(self):
        """Initialize DearPyGui UI."""
        dpg.create_context()

        with dpg.texture_registry():
            dpg.add_raw_texture(
                width=self.display_width,
                height=self.display_height,
                default_value=self._texture_buffer,
                format=dpg.mvFormat_Float_rgba,
                tag="render_texture",
            )

        panel_width = 280

        with dpg.window(label="3DGS Viewer", tag="main_window", no_scrollbar=True):
            # Menu bar
            with dpg.menu_bar():
                with dpg.menu(label="File"):
                    dpg.add_menu_item(label="Open...", callback=self._open_file)
                    dpg.add_menu_item(label="Save Image As...", callback=self._save_screenshot)
                    dpg.add_separator()
                    dpg.add_menu_item(label="Exit", callback=lambda: dpg.stop_dearpygui())
                with dpg.menu(label="View"):
                    dpg.add_menu_item(
                        label="Show Demo Window",
                        callback=lambda: dpg.show_tool(dpg.mvTool_ItemRegistry),
                    )
                    dpg.add_menu_item(
                        label="Show Style Editor", callback=lambda: dpg.show_tool(dpg.mvTool_Style)
                    )
                    dpg.add_menu_item(
                        label="Show DearPyGui Demo", callback=lambda: dpg.show_imgui_demo()
                    )
                with dpg.menu(label="Help"):
                    dpg.add_menu_item(label="About", callback=self._show_about)

            with dpg.group(horizontal=True):
                with (
                    dpg.child_window(
                        width=self.display_width + 10,
                        height=self.display_height + 10,
                        no_scrollbar=True,
                        border=False,
                        tag="render_child_window",
                    ),
                    dpg.drawlist(
                        width=self.display_width,
                        height=self.display_height,
                        tag="main_drawlist",
                    ),
                ):
                    dpg.draw_image(
                        "render_texture",
                        (0, 0),
                        (self.display_width, self.display_height),
                        tag="render_image",
                    )
                    with dpg.draw_layer(tag="axis_drawlist"):
                        pass

                with dpg.child_window(width=panel_width, border=False):
                    dpg.add_text("Performance", color=(200, 200, 255))
                    dpg.add_separator()
                    dpg.add_text("FPS: --   render: -- ms", tag="fps_text", show=self.show_fps)
                    dpg.add_spacer(height=10)

                    dpg.add_text("Camera", color=(200, 200, 255))
                    dpg.add_separator()
                    with dpg.group(tag="camera_panel", show=self.show_camera_info):
                        init_forward = self.orbit.R[:, 2]
                        init_cam_pos = self.orbit.target - init_forward * self.orbit.distance

                        dpg.add_drag_floatx(
                            label="Position",
                            default_value=[init_cam_pos[0], init_cam_pos[1], init_cam_pos[2]],
                            size=3,
                            speed=0.01,
                            tag="input_pos",
                            callback=self._on_camera_input,
                            width=180,
                        )
                        dpg.add_spacer(height=3)

                        dpg.add_drag_floatx(
                            label="Target",
                            default_value=[
                                self.orbit.target[0],
                                self.orbit.target[1],
                                self.orbit.target[2],
                            ],
                            size=3,
                            speed=0.01,
                            tag="input_target",
                            callback=self._on_camera_input,
                            width=180,
                        )
                        dpg.add_spacer(height=5)

                        init_yaw, init_pitch, init_roll = extract_yaw_pitch_roll_from_R(
                            self.orbit.R
                        )

                        dpg.add_drag_float(
                            label="Distance",
                            default_value=self.orbit.distance,
                            min_value=0.1,
                            max_value=50.0,
                            speed=0.05,
                            tag="input_distance",
                            callback=self._on_camera_input,
                            width=120,
                        )
                        dpg.add_drag_floatx(
                            label="Rotation (YPR °)",
                            default_value=[
                                np.degrees(init_yaw),
                                np.degrees(init_pitch),
                                np.degrees(init_roll),
                            ],
                            size=3,
                            speed=1.0,
                            min_value=-180.0,
                            max_value=180.0,
                            clamped=False,
                            tag="input_rotation",
                            callback=self._on_camera_input,
                            width=180,
                        )

                        dpg.add_spacer(height=3)
                        # Vertical FOV (vFOV) based on display height and vertical focal length
                        vfov_default = 2 * np.degrees(
                            np.arctan(self.display_height / (2 * self.fy0))
                        )
                        dpg.add_drag_float(
                            label="vFOV (°)",
                            default_value=vfov_default,
                            min_value=10.0,
                            max_value=120.0,
                            speed=0.5,
                            tag="input_fov",
                            callback=self._on_camera_input,
                            width=120,
                        )

                        dpg.add_spacer(height=5)
                        dpg.add_separator()
                        dpg.add_spacer(height=5)
                        dpg.add_text("Resolution:", color=(180, 180, 220))
                        dpg.add_input_int(
                            label="Width",
                            default_value=self.display_width,
                            min_value=64,
                            max_value=3840,
                            min_clamped=True,
                            max_clamped=True,
                            step=0,
                            tag="input_width",
                            on_enter=True,
                            callback=self._on_camera_input,
                            width=120,
                        )
                        dpg.add_input_int(
                            label="Height",
                            default_value=self.display_height,
                            min_value=64,
                            max_value=2160,
                            min_clamped=True,
                            max_clamped=True,
                            step=0,
                            tag="input_height",
                            on_enter=True,
                            callback=self._on_camera_input,
                            width=120,
                        )

                        dpg.add_spacer(height=5)
                        dpg.add_separator()
                        dpg.add_spacer(height=5)
                        dpg.add_text("Algorithms:", color=(180, 180, 220))
                        dpg.add_combo(
                            label="Projection",
                            items=["fast", "standard"],
                            default_value=self.projection_algorithm,
                            tag="combo_projection",
                            callback=self._on_algorithm_change,
                            width=120,
                        )
                        dpg.add_combo(
                            label="Rasterization",
                            items=["metal", "batch", "naive"],
                            default_value=self.raster_algorithm,
                            tag="combo_raster",
                            callback=self._on_algorithm_change,
                            width=120,
                        )

                        dpg.add_spacer(height=5)
                        dpg.add_separator()
                        dpg.add_spacer(height=5)
                        dpg.add_text("Render Settings:", color=(180, 180, 220))
                        dpg.add_drag_float(
                            label="Clip Thresh",
                            default_value=self.clip_thresh,
                            min_value=0.0001,
                            max_value=1.0,
                            speed=0.0001,
                            format="%.4f",
                            tag="input_clip_thresh",
                            callback=self._on_render_param_change,
                            width=120,
                        )
                        dpg.add_drag_float(
                            label="Sigma Cut",
                            default_value=self.sigma_cut,
                            min_value=0.5,
                            max_value=20.0,
                            speed=0.1,
                            format="%.1f",
                            tag="input_sigma_cut",
                            callback=self._on_render_param_change,
                            width=120,
                        )
                        dpg.add_drag_int(
                            label="Max G/Tile",
                            default_value=self.max_gaussians,
                            min_value=64,
                            max_value=100000,
                            speed=100,
                            tag="input_max_gaussians",
                            callback=self._on_render_param_change,
                            width=120,
                        )
                    dpg.add_spacer(height=10)

                    dpg.add_button(
                        label="Save Image As... (P)",
                        callback=lambda: self._save_screenshot(),
                        width=200,
                    )
                    dpg.add_spacer(height=10)

                    with dpg.collapsing_header(label="Help", default_open=False):
                        dpg.add_text("Mouse:", color=(180, 180, 220))
                        dpg.add_text("  L/M drag: Orbit", bullet=True)
                        dpg.add_text("  Shift+drag: Pan", bullet=True)
                        dpg.add_text("  Ctrl+M drag: Dolly", bullet=True)
                        dpg.add_text("  R drag: Pan", bullet=True)
                        dpg.add_text("  Scroll: Zoom (in viewport)", bullet=True)
                        dpg.add_spacer(height=3)
                        dpg.add_text("Keys:", color=(180, 180, 220))
                        dpg.add_text("  W/S: Zoom", bullet=True)
                        dpg.add_text("  Q/E: Roll", bullet=True)
                        dpg.add_text("  Arrows: Pan", bullet=True)
                        dpg.add_text("  R: Reset Camera", bullet=True)
                        dpg.add_text("  P: Save Image As...", bullet=True)
                        dpg.add_text("  X: Toggle Axis", bullet=True)
                        dpg.add_text("  C: Toggle Camera Info", bullet=True)
                        dpg.add_text("  F: Toggle FPS", bullet=True)
                        dpg.add_text("  L: Toggle Log Camera", bullet=True)
                        dpg.add_text("  ESC: Quit", bullet=True)

        with dpg.handler_registry():
            dpg.add_mouse_down_handler(callback=self._on_mouse_down)
            dpg.add_mouse_release_handler(callback=self._on_mouse_up)
            dpg.add_mouse_move_handler(callback=self._on_mouse_move)
            dpg.add_mouse_wheel_handler(callback=self._on_mouse_wheel)
            dpg.add_key_press_handler(callback=self._on_key_press)

        dpg.create_viewport(
            title="mlx_splat - 3DGS Viewer",
            width=self.display_width + panel_width + 50,
            height=self.display_height + 60,
        )
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("main_window", True)

    def run(self):
        """Main render loop."""
        self.setup_ui()

        while dpg.is_dearpygui_running():
            if dpg.does_item_exist("main_drawlist"):
                pos = dpg.get_item_pos("main_drawlist")
                if dpg.does_item_exist("main_window"):
                    win_pos = dpg.get_item_pos("main_window")
                    self._render_area_pos = (pos[0] + win_pos[0], pos[1] + win_pos[1])
                else:
                    self._render_area_pos = pos

            self._check_continuous_keys()

            if self.dirty:
                # Clear dirty flag to detect changes during render
                self.dirty = False
                needs_rerender = False

                t0 = time.perf_counter()
                img8, cam = self._render_scene()
                self._update_texture(img8)
                self.last_render_ms = (time.perf_counter() - t0) * 1000.0

                # Check if dirty flag was set during render (user continued to interact)
                if self.dirty:
                    needs_rerender = True
                    self.dirty = False

                if self.show_axis:
                    self._draw_3d_axis(cam)
                if self.show_camera_info:
                    self._update_camera_info(cam)

                mx.clear_cache()

                # If changes occurred during render, re-render with latest params
                if needs_rerender:
                    self.dirty = True

            self._update_fps()
            dpg.render_dearpygui_frame()

        dpg.destroy_context()
