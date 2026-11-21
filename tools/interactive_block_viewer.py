#!/usr/bin/env python3
"""Real-time Tk viewer for 3DGS with Morton block AABB overlays.

The rendering path uses the locally installed Python extension built from
``submodules/diff-gaussian-rasterization``. Morton blocks are visualized on top
of the CUDA-rasterized image; they are not used to replace depth sorting.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
from PIL import Image, ImageTk
import tkinter as tk

from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.graphics_utils import focal2fov, getProjectionMatrix
from tools.reorder_ply_morton import reorder_ply_file
from utils.morton_blocks import (
    DEFAULT_MORTON_BITS,
    GaussianBlock,
    ellipsoid_axis_extents,
    morton_order,
)


BLOCK_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (255, 48, 48),
    (64, 255, 64),
    (80, 128, 255),
    (255, 232, 48),
    (48, 255, 224),
    (255, 64, 208),
    (255, 144, 32),
    (176, 255, 32),
    (32, 255, 144),
    (32, 176, 255),
    (176, 64, 255),
    (255, 48, 128),
)

# Bottom square, top square, vertical edges.
BOX_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (0, 4),
    (1, 3), (1, 5),
    (2, 3), (2, 6),
    (3, 7),
    (4, 5), (4, 6),
    (5, 7),
    (6, 7),
)


@dataclass
class CameraState:
    """A minimal orbit/pan/zoom camera used by the interactive viewer."""

    target: np.ndarray
    yaw: float
    pitch: float
    distance: float

    @classmethod
    def from_camera_json(cls, entry: Dict[str, object], scene_center: np.ndarray) -> "CameraState":
        position = np.asarray(entry["position"], dtype=np.float64)
        rotation = np.asarray(entry["rotation"], dtype=np.float64)
        # cameras.json stores a camera-to-world rotation. Its columns are the
        # camera's right/up/forward axes in world space.
        forward = rotation[:, 2]
        forward = forward / np.linalg.norm(forward)
        delta = scene_center - position
        depth = float(np.dot(delta, forward))
        if not math.isfinite(depth) or depth <= 0.1:
            depth = max(1.0, float(np.linalg.norm(delta)) * 0.25)
        target = position + forward * depth
        pitch = math.asin(float(np.clip(forward[1], -1.0, 1.0)))
        yaw = math.atan2(float(forward[0]), float(forward[2]))
        return cls(target=target, yaw=yaw, pitch=pitch, distance=max(0.05, depth))

    def position(self) -> np.ndarray:
        return self.target - self.forward() * self.distance

    def forward(self) -> np.ndarray:
        cos_pitch = math.cos(self.pitch)
        return np.asarray(
            [cos_pitch * math.sin(self.yaw), math.sin(self.pitch), cos_pitch * math.cos(self.yaw)],
            dtype=np.float64,
        )

    def right_and_up(self) -> Tuple[np.ndarray, np.ndarray]:
        world_up = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
        forward = self.forward()
        if abs(float(np.dot(world_up, forward))) > 0.999:
            world_up = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(world_up, forward)
        right /= np.linalg.norm(right)
        up = np.cross(forward, right)
        up /= np.linalg.norm(up)
        return right, up

    def world_view(self) -> np.ndarray:
        right, up = self.right_and_up()
        rotation = np.stack((right, up, self.forward()))
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = rotation
        transform[:3, 3] = -rotation @ self.position()
        return transform

    def orbit(self, dx: float, dy: float) -> None:
        self.yaw -= dx
        self.pitch = float(np.clip(self.pitch + dy, -math.pi / 2 + 0.01, math.pi / 2 - 0.01))

    def pan(self, dx: float, dy: float) -> None:
        right, up = self.right_and_up()
        scale = self.distance * 0.0015
        self.target = self.target - right * dx * scale + up * dy * scale

    def zoom(self, factor: float) -> None:
        self.distance = float(np.clip(self.distance * factor, 0.02, 1.0e6))

    def move(self, forward_distance: float, strafe_distance: float) -> None:
        """Translate the camera in its local horizontal plane.

        Positive values move forward and right; negative values move backward
        and left. Moving the orbit target by the same vector also moves the
        camera without changing the view direction.
        """
        right, _ = self.right_and_up()
        self.target = (
            self.target
            + self.forward() * forward_distance
            + right * strafe_distance
        )


def parse_selection(value: str, item_count: int) -> List[int] | None:
    """Parse ``all`` or a comma/range list such as ``0,3-5``."""
    value = value.strip().lower()
    if not value or value == "all":
        return None
    if item_count <= 0:
        raise ValueError("there are no blocks to select")
    selected: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not match:
            raise ValueError(f"invalid selection token {part!r}; use all or 0,3-5")
        begin = int(match.group(1))
        end = int(match.group(2) or begin)
        if begin > end:
            raise ValueError(f"descending range is not supported: {part}")
        selected.update(range(begin, end + 1))
    invalid = [index for index in selected if index < 0 or index >= item_count]
    if invalid:
        raise ValueError(f"block indices out of range [0, {item_count - 1}]: {sorted(invalid)[:10]}")
    return sorted(selected)


def parse_cfg_args(path: Path) -> Dict[str, object]:
    """Safely parse the ``Namespace(...)`` config written by 3DGS training."""
    tree = ast.parse(path.read_text(encoding="utf-8").strip(), mode="exec")
    if len(tree.body) != 1 or not isinstance(tree.body[0].value, ast.Call):
        raise ValueError(f"unsupported cfg_args format: {path}")
    call = tree.body[0].value
    if not isinstance(call.func, ast.Name) or call.func.id != "Namespace":
        raise ValueError(f"unsupported cfg_args format: {path}")
    return {
        keyword.arg: ast.literal_eval(keyword.value)
        for keyword in call.keywords
        if keyword.arg is not None
    }


def find_latest_ply(model_path: Path) -> Path:
    """Return the newest trained ``point_cloud.ply`` under a model directory."""
    candidates: List[Tuple[int, Path]] = []
    for path in model_path.glob("point_cloud/iteration_*/point_cloud.ply"):
        match = re.search(r"iteration_(\d+)", str(path.parent))
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise FileNotFoundError(f"no point_cloud.ply found under {model_path}")
    return max(candidates, key=lambda item: item[0])[1]


def effective_camera_size(entry: Dict[str, object], resolution: object) -> Tuple[int, int]:
    """Apply the training resolution rule to a cameras.json entry."""
    width, height = int(entry["width"]), int(entry["height"])
    if resolution in (1, 2, 4, 8):
        scale = float(resolution)
    elif resolution == -1:
        scale = width / 1600.0 if width > 1600 else 1.0
    else:
        scale = float(width) / float(resolution)
    return max(1, round(width / scale)), max(1, round(height / scale))


def aabb_corner_array(blocks: Sequence[GaussianBlock]) -> np.ndarray:
    """Convert blocks to an (N, 8, 3) cube-corner array.

    Corner indices are binary x/y/z masks, matching ``BOX_EDGES``:
    0=(min,min,min), 1=(max,min,min), 2=(max,max,min),
    3=(min,max,min), 4=(min,min,max), 5=(max,min,max),
    6=(max,max,max), 7=(min,max,max).
    """
    corners = np.empty((len(blocks), 8, 3), dtype=np.float64)
    for index, block in enumerate(blocks):
        lower = np.asarray(block.aabb_min)
        upper = np.asarray(block.aabb_max)
        for corner_index in range(8):
            x = upper[0] if corner_index & 1 else lower[0]
            y = upper[1] if corner_index & 2 else lower[1]
            z = upper[2] if corner_index & 4 else lower[2]
            corners[index, corner_index] = (x, y, z)
    return corners


class RasterRenderer:
    """Thin wrapper around diff_gaussian_rasterization's Python API."""

    def __init__(
        self,
        gaussians: GaussianModel,
        width: int,
        height: int,
        fovx: float,
        fovy: float,
        background: Sequence[float],
    ):
        self.gaussians = gaussians
        self.width = int(width)
        self.height = int(height)
        self.fovx = float(fovx)
        self.fovy = float(fovy)
        self.background = torch.tensor(background, dtype=torch.float32, device="cuda")
        self.znear = 0.01
        self.zfar = 100.0

    def _settings(self, state: CameraState) -> GaussianRasterizationSettings:
        world_view = torch.tensor(state.world_view(), dtype=torch.float32).T.cuda()
        projection = getProjectionMatrix(self.znear, self.zfar, self.fovx, self.fovy).T.cuda()
        full_projection = world_view @ projection
        fields = set(GaussianRasterizationSettings._fields)
        kwargs: Dict[str, object] = {
            "image_height": self.height,
            "image_width": self.width,
            "tanfovx": math.tan(self.fovx * 0.5),
            "tanfovy": math.tan(self.fovy * 0.5),
            "bg": self.background,
            "scale_modifier": 1.0,
            "viewmatrix": world_view,
            "projmatrix": full_projection,
            "sh_degree": self.gaussians.active_sh_degree,
            "campos": torch.tensor(state.position(), dtype=torch.float32, device="cuda"),
            "prefiltered": False,
            "debug": False,
        }
        # The repository currently has an extension build with optional quality
        # controls. Keep the viewer compatible with both API generations.
        if "antialiasing" in fields:
            kwargs["antialiasing"] = False
        if "filter_variance" in fields:
            kwargs["filter_variance"] = 0.0
        if "alpha_threshold" in fields:
            kwargs["alpha_threshold"] = 0.0
        if "coverage_floor" in fields:
            kwargs["coverage_floor"] = False
        return GaussianRasterizationSettings(**kwargs)

    def render(self, state: CameraState) -> np.ndarray:
        with torch.no_grad():
            means2d = torch.zeros_like(self.gaussians.get_xyz)
            rasterizer = GaussianRasterizer(raster_settings=self._settings(state))
            outputs = rasterizer(
                means3D=self.gaussians.get_xyz,
                means2D=means2d,
                shs=self.gaussians.get_features,
                opacities=self.gaussians.get_opacity,
                scales=self.gaussians.get_scaling,
                rotations=self.gaussians.get_rotation,
            )
            rendering = outputs[0]
            image = rendering.detach().permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
        return (image * 255.0).round().astype(np.uint8)


class InteractiveBlockViewer(tk.Tk):
    def __init__(
        self,
        model_path: Path,
        ply_path: Path,
        cameras: Sequence[Dict[str, object]],
        initial_camera_index: int,
        block_size: int,
        width: int,
        sigma: float,
        output_path: Path,
    ):
        super().__init__()
        self.title("3DGS Morton Block Viewer")
        self.model_path = model_path
        self.ply_path = ply_path
        self.cameras = list(cameras)
        self.camera_index = initial_camera_index
        self.width = width
        self.sigma = sigma
        self.output_path = output_path
        self.block_size = block_size
        self.show_blocks = tk.BooleanVar(value=True)
        self.line_width = tk.IntVar(value=2)
        self.line_alpha = tk.DoubleVar(value=0.85)
        self.block_selection = tk.StringVar(value="all")
        self.render_scheduled = False
        self.movement_scheduled = False
        self.movement_keys: set[str] = set()
        self.last_frame_time = 0.0
        self.render_ms = 0.0
        self.drawn_blocks = 0
        self.selected_blocks: List[int] | None = None

        if not self.cameras:
            raise ValueError("cameras.json contains no cameras")
        if not 0 <= self.camera_index < len(self.cameras):
            raise ValueError(f"camera index {self.camera_index} is out of range [0, {len(self.cameras) - 1}]")

        print(f"Loading {ply_path} ({ply_path.stat().st_size / (1024**2):.1f} MiB)...")
        cfg = parse_cfg_args(model_path / "cfg_args") if (model_path / "cfg_args").is_file() else {}
        sh_degree = int(cfg.get("sh_degree", 3))
        self.gaussians = GaussianModel(sh_degree)
        self.gaussians.load_ply(str(ply_path))
        positions = self.gaussians.get_xyz.detach().cpu().numpy().astype(np.float64)
        self.scene_center = (np.min(positions, axis=0) + np.max(positions, axis=0)) * 0.5

        # Morton order and ellipsoid support do not depend on block size. Cache
        # them so moving the block-size slider does not re-sort three million
        # Gaussians.
        print("Computing stable Morton order and Gaussian extents...")
        order, self.morton_report = morton_order(positions, bits=DEFAULT_MORTON_BITS)
        self.sorted_positions = np.ascontiguousarray(positions[order])
        scales = self.gaussians.get_scaling.detach().cpu().numpy().astype(np.float64)
        rotations = self.gaussians.get_rotation.detach().cpu().numpy().astype(np.float64)
        self.sorted_extents = np.ascontiguousarray(ellipsoid_axis_extents(scales, rotations)[order])
        self.camera = CameraState.from_camera_json(self.cameras[self.camera_index], self.scene_center)
        self.initial_camera = CameraState.from_camera_json(self.cameras[self.camera_index], self.scene_center)

        camera = self.cameras[self.camera_index]
        source_width, source_height = effective_camera_size(camera, cfg.get("resolution", -1))
        aspect = source_height / source_width
        self.height = max(1, round(self.width * aspect))
        fovx = focal2fov(float(camera["fx"]), source_width)
        fovy = focal2fov(float(camera["fy"]), source_height)
        background = [1.0, 1.0, 1.0] if cfg.get("white_background", False) else [0.0, 0.0, 0.0]
        self.renderer = RasterRenderer(self.gaussians, self.width, self.height, fovx, fovy, background)

        self._build_ui()
        self._rebuild_blocks()
        self._render_now()
        for key in ("w", "a", "s", "d"):
            self.bind(f"<KeyPress-{key.upper()}>", self._on_movement_key_press)
            self.bind(f"<KeyRelease-{key.upper()}>", self._on_movement_key_release)
        self.bind("<KeyPress-w>", self._on_movement_key_press)
        self.bind("<KeyPress-a>", self._on_movement_key_press)
        self.bind("<KeyPress-s>", self._on_movement_key_press)
        self.bind("<KeyPress-d>", self._on_movement_key_press)
        self.bind("<KeyRelease-w>", self._on_movement_key_release)
        self.bind("<KeyRelease-a>", self._on_movement_key_release)
        self.bind("<KeyRelease-s>", self._on_movement_key_release)
        self.bind("<KeyRelease-d>", self._on_movement_key_release)
        self.bind("<Key-r>", lambda event: self._reset_camera())
        self.bind("<Key-R>", lambda event: self._reset_camera())

    def _build_ui(self) -> None:
        self.geometry(f"{self.width + 330}x{self.height + 40}")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)

        panel = tk.Frame(self, width=320, padx=10, pady=10)
        panel.grid(row=0, column=0, sticky="nsw")
        panel.columnconfigure(1, weight=1)

        tk.Label(panel, text="3DGS Morton Block Viewer", font=("Segoe UI", 12, "bold")).grid(row=0, column=0, columnspan=2, sticky="w")
        camera_row = tk.Frame(panel)
        camera_row.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        tk.Button(camera_row, text="<", width=3, command=self._previous_camera).pack(side="left")
        self.camera_label = tk.Label(camera_row, width=24, anchor="center")
        self.camera_label.pack(side="left", fill="x", expand=True)
        tk.Button(camera_row, text=">", width=3, command=self._next_camera).pack(side="left")
        self._update_camera_label()

        tk.Label(panel, text="Block size (Gaussians)").grid(row=2, column=0, sticky="w", pady=(10, 0))
        # Match the overlap-analysis range: every power of two through 2^21.
        block_sizes = [2**power for power in range(6, 22)]
        self.block_sizes = block_sizes
        try:
            selected_size = min(
                (size for size in block_sizes if size >= self.block_size),
                default=block_sizes[-1],
            )
        except ValueError:
            selected_size = block_sizes[-1]
        self.block_size = selected_size
        self.block_size_scale = tk.Scale(
            panel,
            from_=0,
            to=len(block_sizes) - 1,
            resolution=1,
            orient="horizontal",
            label=self._block_size_label(selected_size),
            command=lambda value: self._queue_block_size(value),
        )
        self.block_size_scale.set(block_sizes.index(selected_size))
        self.block_size_scale.grid(row=3, column=0, columnspan=2, sticky="ew")
        self.block_size_scale.bind("<ButtonRelease-1>", lambda event: self._apply_block_size())

        tk.Label(panel, text="AABB sigma").grid(row=4, column=0, sticky="w", pady=(10, 0))
        self.sigma_scale = tk.Scale(
            panel,
            from_=0.0,
            to=5.0,
            resolution=0.1,
            orient="horizontal",
            variable=tk.DoubleVar(value=self.sigma),
            command=lambda value: self._queue_sigma(value),
        )
        self.sigma_scale.set(self.sigma)
        self.sigma_scale.grid(row=5, column=0, columnspan=2, sticky="ew")
        self.sigma_scale.bind("<ButtonRelease-1>", lambda event: self._apply_block_size())

        tk.Label(panel, text="Block indices").grid(row=6, column=0, sticky="w", pady=(10, 0))
        self.block_selection_entry = tk.Entry(panel, textvariable=self.block_selection)
        self.block_selection_entry.grid(row=7, column=0, columnspan=2, sticky="ew")
        self.block_selection_entry.bind("<Return>", lambda event: self._apply_selection())

        tk.Checkbutton(panel, text="Show block AABBs", variable=self.show_blocks, command=self.schedule_render).grid(row=8, column=0, columnspan=2, sticky="w", pady=(10, 0))
        tk.Label(panel, text="Line width").grid(row=9, column=0, sticky="w")
        tk.Scale(panel, from_=1, to=8, orient="horizontal", variable=self.line_width, command=lambda value: self.schedule_render()).grid(row=10, column=0, columnspan=2, sticky="ew")
        tk.Label(panel, text="Line alpha").grid(row=11, column=0, sticky="w")
        tk.Scale(panel, from_=0.0, to=1.0, resolution=0.05, orient="horizontal", variable=self.line_alpha, command=lambda value: self.schedule_render()).grid(row=12, column=0, columnspan=2, sticky="ew")

        self.info_label = tk.Label(panel, justify="left", anchor="w")
        self.info_label.grid(row=13, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        tk.Button(panel, text="Save current preview", command=self._save_snapshot).grid(row=14, column=0, columnspan=2, sticky="ew", pady=(10, 0))

        instructions = tk.Label(
            panel,
            justify="left",
            anchor="w",
            text=(
                "Controls\n"
                "Left drag: orbit\n"
                "Right drag: pan\n"
                "Wheel: zoom\n"
                "W/S: move forward/backward\n"
                "A/D: strafe left/right\n"
                "R: reset camera\n"
                "Selection: all or 0,3-5"
            ),
        )
        instructions.grid(row=15, column=0, columnspan=2, sticky="ew", pady=(12, 0))

        self.canvas = tk.Canvas(self, width=self.width, height=self.height, background="#111111", highlightthickness=0)
        self.canvas.grid(row=0, column=1, sticky="nsew")
        self.canvas.bind("<B1-Motion>", self._on_left_drag)
        self.canvas.bind("<ButtonPress-1>", self._remember_mouse)
        self.canvas.bind("<ButtonPress-3>", self._remember_mouse)
        self.canvas.bind("<B3-Motion>", self._on_right_drag)
        self.canvas.bind("<Button-4>", lambda event: self._zoom_at(0.9))
        self.canvas.bind("<Button-5>", lambda event: self._zoom_at(1.1))
        self.canvas.bind("<MouseWheel>", lambda event: self._zoom_at(0.9 if event.delta > 0 else 1.1))
        self.last_mouse: Tuple[float, float] = (0.0, 0.0)

    def _remember_mouse(self, event: tk.Event) -> None:
        self.last_mouse = (float(event.x), float(event.y))
        self.canvas.focus_set()

    def _on_movement_key_press(self, event: tk.Event) -> None:
        # Do not fly through the scene while typing a block-selection string.
        if isinstance(event.widget, tk.Entry):
            return
        key = event.keysym.lower()
        if key not in ("w", "a", "s", "d"):
            return
        self.movement_keys.add(key)
        self._schedule_movement()

    def _on_movement_key_release(self, event: tk.Event) -> None:
        self.movement_keys.discard(event.keysym.lower())

    def _schedule_movement(self) -> None:
        if self.movement_keys and not self.movement_scheduled:
            self.movement_scheduled = True
            self.after(16, self._movement_tick)

    def _movement_tick(self) -> None:
        self.movement_scheduled = False
        if not self.movement_keys:
            return

        now = time.perf_counter()
        delta = 1.0 / 60.0 if self.last_frame_time == 0.0 else now - self.last_frame_time
        delta = float(np.clip(delta, 1.0 / 240.0, 0.1))
        self.last_frame_time = now

        forward = int("w" in self.movement_keys) - int("s" in self.movement_keys)
        strafe = int("d" in self.movement_keys) - int("a" in self.movement_keys)
        speed = max(0.1, self.camera.distance * 0.75)
        self.camera.move(forward * speed * delta, strafe * speed * delta)
        self.schedule_render()
        self._schedule_movement()

    def _on_left_drag(self, event: tk.Event) -> None:
        dx = event.x - self.last_mouse[0]
        dy = event.y - self.last_mouse[1]
        self.last_mouse = (float(event.x), float(event.y))
        self.camera.orbit(dx * 0.005, dy * 0.005)
        self.schedule_render()

    def _on_right_drag(self, event: tk.Event) -> None:
        dx = event.x - self.last_mouse[0]
        dy = event.y - self.last_mouse[1]
        self.last_mouse = (float(event.x), float(event.y))
        self.camera.pan(dx, dy)
        self.schedule_render()

    def _zoom_at(self, factor: float) -> None:
        self.camera.zoom(factor)
        self.schedule_render()

    def _reset_camera(self) -> None:
        self.movement_keys.clear()
        self.camera = CameraState.from_camera_json(self.cameras[self.camera_index], self.scene_center)
        self.schedule_render()

    def _previous_camera(self) -> None:
        self.camera_index = (self.camera_index - 1) % len(self.cameras)
        self._load_camera()

    def _next_camera(self) -> None:
        self.camera_index = (self.camera_index + 1) % len(self.cameras)
        self._load_camera()

    def _load_camera(self) -> None:
        self.camera = CameraState.from_camera_json(self.cameras[self.camera_index], self.scene_center)
        self._update_camera_label()
        self.schedule_render()

    def _update_camera_label(self) -> None:
        name = str(self.cameras[self.camera_index].get("img_name", f"camera {self.camera_index}"))
        self.camera_label.config(text=f"{self.camera_index}: {name[:20]}")

    def _block_size_label(self, size: int) -> str:
        return f"{size:,} Gaussians"

    def _queue_block_size(self, scale_index: object) -> None:
        try:
            index = int(scale_index)
        except (TypeError, ValueError):
            return
        if not 0 <= index < len(self.block_sizes):
            return
        self.block_size = self.block_sizes[index]
        self.block_size_scale.config(label=self._block_size_label(self.block_size))

    def _queue_sigma(self, value: object) -> None:
        try:
            self.sigma = max(0.0, float(value))
        except (TypeError, ValueError):
            return

    def _apply_block_size(self) -> None:
        self._rebuild_blocks()
        self.schedule_render()

    def _apply_selection(self) -> None:
        try:
            self.selected_blocks = parse_selection(self.block_selection.get(), len(self.blocks))
            self.schedule_render()
        except ValueError as error:
            self.info_label.config(text=f"Selection error:\n{error}")

    def _rebuild_blocks(self) -> None:
        started = time.perf_counter()
        extents = self.sorted_extents * self.sigma
        blocks: List[GaussianBlock] = []
        for index, begin in enumerate(range(0, self.sorted_positions.shape[0], self.block_size)):
            end = min(begin + self.block_size, self.sorted_positions.shape[0])
            lower = np.min(self.sorted_positions[begin:end] - extents[begin:end], axis=0)
            upper = np.max(self.sorted_positions[begin:end] + extents[begin:end], axis=0)
            blocks.append(
                GaussianBlock(
                    index=index,
                    begin=begin,
                    end=end,
                    aabb_min=(float(lower[0]), float(lower[1]), float(lower[2])),
                    aabb_max=(float(upper[0]), float(upper[1]), float(upper[2])),
                )
            )
        self.blocks = blocks
        self.block_report = {
            **self.morton_report,
            "block_size": self.block_size,
            "block_count": len(blocks),
            "sigma": self.sigma,
        }
        self.block_corners = aabb_corner_array(self.blocks)
        self._apply_selection()
        print(
            f"Built {len(self.blocks)} Morton blocks "
            f"(size={self.block_size}, sigma={self.sigma:.1f}) in {time.perf_counter() - started:.3f}s"
        )

    def schedule_render(self) -> None:
        if not self.render_scheduled:
            self.render_scheduled = True
            self.after(16, self._render_now)

    def _render_now(self) -> None:
        self.render_scheduled = False
        started = time.perf_counter()
        base = self.renderer.render(self.camera)
        self.render_ms = (time.perf_counter() - started) * 1000.0
        frame, self.drawn_blocks = self._overlay_blocks(base)
        image = Image.fromarray(frame, mode="RGB")
        self.photo = ImageTk.PhotoImage(image=image)
        if not hasattr(self, "canvas_image"):
            self.canvas_image = self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        else:
            self.canvas.itemconfig(self.canvas_image, image=self.photo)
        self._update_info()

    def _overlay_blocks(self, base: np.ndarray) -> Tuple[np.ndarray, int]:
        if not self.show_blocks.get():
            return base, 0
        frame = cv2.cvtColor(base, cv2.COLOR_RGB2BGR)
        overlay = np.zeros_like(frame)
        selected = self.selected_blocks if self.selected_blocks is not None else range(len(self.blocks))
        drawn = 0
        if self.blocks:
            projection = self.renderer._settings(self.camera).projmatrix.detach().cpu().numpy().astype(np.float64)
            for block_index in selected:
                corners = self.block_corners[block_index]
                homogeneous = np.concatenate((corners, np.ones((8, 1))), axis=1)
                clip = homogeneous @ projection
                denominator = clip[:, 3]
                valid = (denominator > 1e-8) & np.isfinite(clip).all(axis=1) & (clip[:, 2] >= 0.0)
                if not np.all(valid):
                    continue
                ndc_x = clip[:, 0] / denominator
                ndc_y = clip[:, 1] / denominator
                pixels = np.column_stack(
                    (
                        ((ndc_x + 1.0) * self.renderer.width - 1.0) * 0.5,
                        ((1.0 - ndc_y) * self.renderer.height - 1.0) * 0.5,
                    )
                )
                if (
                    np.max(pixels[:, 0]) < -2.0 * self.renderer.width
                    or np.min(pixels[:, 0]) > 3.0 * self.renderer.width
                    or np.max(pixels[:, 1]) < -2.0 * self.renderer.height
                    or np.min(pixels[:, 1]) > 3.0 * self.renderer.height
                ):
                    continue
                color = BLOCK_COLORS[block_index % len(BLOCK_COLORS)]
                points = pixels.astype(np.int32)
                line_width = self.line_width.get()
                for first, second in BOX_EDGES:
                    cv2.line(
                        overlay,
                        (int(points[first][0]), int(points[first][1])),
                        (int(points[second][0]), int(points[second][1])),
                        color,
                        line_width,
                        cv2.LINE_AA,
                    )
                drawn += 1
            alpha = float(self.line_alpha.get())
            frame = cv2.addWeighted(frame, 1.0 - alpha, overlay, alpha, 0.0)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), drawn

    def _update_info(self) -> None:
        selected_count = len(self.blocks) if self.selected_blocks is None else len(self.selected_blocks)
        self.info_label.config(
            text=(
                f"Gaussians: {self.gaussians.get_xyz.shape[0]:,}\n"
                f"Blocks: {len(self.blocks):,} / shown {self.drawn_blocks:,}\n"
                f"Render: {self.render_ms:.1f} ms\n"
                f"Camera: {self.camera_index + 1}/{len(self.cameras)}"
            )
        )

    def _save_snapshot(self) -> None:
        self.output_path.mkdir(parents=True, exist_ok=True)
        base = self.renderer.render(self.camera)
        frame, drawn = self._overlay_blocks(base)
        Image.fromarray(frame, mode="RGB").save(self.output_path / "block_preview.png", optimize=True)
        Image.fromarray(base, mode="RGB").save(self.output_path / "render.png", optimize=True)
        selected = self.selected_blocks if self.selected_blocks is not None else range(len(self.blocks))
        manifest = {
            "schema_version": 1,
            "model_path": str(self.model_path),
            "ply_path": str(self.ply_path),
            "camera_index": self.camera_index,
            "camera_name": self.cameras[self.camera_index].get("img_name"),
            "view_resolution": [self.renderer.width, self.renderer.height],
            **self.block_report,
            "selected_block_count": len(self.blocks) if self.selected_blocks is None else len(self.selected_blocks),
            "drawn_block_count": drawn,
            "line_width": self.line_width.get(),
            "line_alpha": self.line_alpha.get(),
            "block_indices": self.selected_blocks,
            "block_palette": [list(color) for color in BLOCK_COLORS],
            "blocks": [
                {
                    **self.blocks[index].as_dict(),
                    "color_rgb": list(BLOCK_COLORS[index % len(BLOCK_COLORS)]),
                }
                for index in selected
            ],
        }
        with (self.output_path / "blocks.json").open("w", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, ensure_ascii=False)
        self.info_label.config(text=f"Saved:\n{self.output_path}")


def self_test() -> None:
    """Exercise pure viewer logic without loading a model or opening a window."""
    assert parse_selection("all", 4) is None
    assert parse_selection("", 4) is None
    assert parse_selection("0,2-3", 4) == [0, 2, 3]
    for invalid in ("4", "0-4", "a", "3-1"):
        try:
            parse_selection(invalid, 4)
        except ValueError:
            pass
        else:
            raise AssertionError(f"parse_selection accepted {invalid!r}")

    entry = {
        "position": [1.0, 1.0, 1.0],
        "rotation": np.eye(3).tolist(),
    }
    state = CameraState.from_camera_json(entry, np.asarray([1.0, 1.0, 3.0]))
    assert math.isclose(state.distance, 2.0, rel_tol=1e-9)
    assert np.allclose(state.forward(), [0.0, 0.0, 1.0])
    world_view = state.world_view()
    assert np.allclose(world_view[:3, :3], np.eye(3))
    assert np.allclose(world_view[:3, 3], [-1.0, -1.0, -1.0])

    moved = CameraState(
        target=np.asarray([0.0, 0.0, 0.0]),
        yaw=0.0,
        pitch=0.0,
        distance=1.0,
    )
    moved.move(2.0, 0.0)
    np.testing.assert_allclose(moved.target, [0.0, 0.0, 2.0], atol=1e-12)
    moved.move(0.0, -3.0)
    np.testing.assert_allclose(moved.target, [-3.0, 0.0, 2.0], atol=1e-12)


def ensure_morton_order(ply_path: Path) -> Dict[str, object]:
    """Ensure a model PLY is stored in stable Morton row order.

    A report written next to the PLY is used as a completion marker. If the PLY
    is newer than the report, the PLY is reordered again. The first reorder
    keeps a pre-Morton backup; later reorders reuse that backup instead of
    replacing it.
    """
    ply_path = ply_path.resolve()
    report_path = ply_path.parent / "morton_reorder_report.json"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            report = None
        if (
            isinstance(report, dict)
            and report.get("in_place") is True
            and int(report.get("points", 0)) > 0
            and report_path.stat().st_mtime >= ply_path.stat().st_mtime
        ):
            return {"status": "already_morton_ordered", "report": report_path}

    backup_path = ply_path.with_name("point_cloud_pre_morton.ply")
    report = reorder_ply_file(
        ply_path,
        in_place=True,
        backup_path=backup_path if not backup_path.exists() else None,
        overwrite=True,
    )
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {"status": "morton_reordered", "report": report_path, **report}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Interactive 3DGS Morton-block AABB viewer")
    parser.add_argument("model_path", nargs="?", type=Path, help="trained 3DGS output directory")
    parser.add_argument("--camera_index", type=int, default=0)
    parser.add_argument("--block_size", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1280, help="preview width in pixels")
    parser.add_argument("--aabb_sigma", type=float, default=3.0)
    parser.add_argument("--output_path", type=Path, default=None, help="snapshot output directory")
    parser.add_argument("--ensure-morton", action="store_true", help="reorder the newest PLY in place before loading it")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="load, render once, and exit without entering mainloop")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.self_test:
        self_test()
        print("self-test passed")
        return
    if args.model_path is None:
        build_parser().error("model_path is required unless --self-test or --smoke is used")
    model_path = args.model_path.resolve()
    cameras_path = model_path / "cameras.json"
    if not cameras_path.is_file():
        raise FileNotFoundError(f"cameras.json not found: {cameras_path}")
    with cameras_path.open("r", encoding="utf-8") as stream:
        cameras = json.load(stream)
    ply_path = find_latest_ply(model_path)
    if args.ensure_morton:
        morton_status = ensure_morton_order(ply_path)
        print(f"Morton PLY: {morton_status['status']}")
    output_path = args.output_path or model_path / "block_preview_interactive"
    if args.block_size <= 0:
        raise ValueError("--block_size must be positive")
    if args.width <= 0:
        raise ValueError("--width must be positive")
    viewer = InteractiveBlockViewer(
        model_path=model_path,
        ply_path=ply_path,
        cameras=cameras,
        initial_camera_index=args.camera_index,
        block_size=args.block_size,
        width=args.width,
        sigma=args.aabb_sigma,
        output_path=output_path,
    )
    if args.smoke:
        viewer.update_idletasks()
        viewer.update()
        print(
            f"smoke render: {viewer.render_ms:.1f} ms, "
            f"blocks={len(viewer.blocks)}, drawn={viewer.drawn_blocks}, "
            f"resolution={viewer.width}x{viewer.height}"
        )
        viewer.destroy()
    else:
        viewer.mainloop()


if __name__ == "__main__":
    main()



