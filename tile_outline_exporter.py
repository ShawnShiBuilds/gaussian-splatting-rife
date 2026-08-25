from __future__ import annotations

import csv
import json
import math
import os

import numpy as np
import torch
from PIL import Image


SH_C0 = 0.28209479177387814


def _projection_terms(xyz, camera):
    projection = camera.full_proj_transform.detach().to(device=xyz.device, dtype=xyz.dtype)
    ones = torch.ones((xyz.shape[0], 1), dtype=xyz.dtype, device=xyz.device)
    clip = torch.cat((xyz, ones), dim=1) @ projection
    denominator = clip[:, 3]
    safe_denominator = denominator.clamp_min(1e-8)
    denominator_squared = safe_denominator * safe_denominator
    jacobian_x = (
        projection[:3, 0][None, :] * safe_denominator[:, None]
        - clip[:, 0, None] * projection[:3, 3][None, :]
    ) / denominator_squared[:, None]
    jacobian_y = -(
        projection[:3, 1][None, :] * safe_denominator[:, None]
        - clip[:, 1, None] * projection[:3, 3][None, :]
    ) / denominator_squared[:, None]
    jacobian = torch.stack(
        (jacobian_x * (camera.image_width * 0.5), jacobian_y * (camera.image_height * 0.5)),
        dim=1,
    )

    ndc = clip[:, :2] / safe_denominator[:, None]
    centers = torch.stack(
        (((ndc[:, 0] + 1.0) * camera.image_width - 1.0) * 0.5,
         ((1.0 - ndc[:, 1]) * camera.image_height - 1.0) * 0.5),
        dim=1,
    )
    valid = (denominator > 1e-8) & torch.isfinite(centers).all(dim=1) & torch.isfinite(jacobian).all(dim=(1, 2))
    return centers, jacobian, valid, denominator


def _projected_covariance(gaussians, camera, indices):
    xyz = gaussians.get_xyz.detach()[indices]
    _, jacobian, valid, denominator = _projection_terms(xyz, camera)

    rotation = gaussians.get_rotation.detach()[indices]
    w, x, y, z = torch.nn.functional.normalize(rotation, dim=1).unbind(dim=1)
    rotation_matrix = torch.empty((rotation.shape[0], 3, 3), dtype=rotation.dtype, device=rotation.device)
    rotation_matrix[:, 0, 0] = 1 - 2 * (y * y + z * z)
    rotation_matrix[:, 0, 1] = 2 * (x * y - w * z)
    rotation_matrix[:, 0, 2] = 2 * (x * z + w * y)
    rotation_matrix[:, 1, 0] = 2 * (x * y + w * z)
    rotation_matrix[:, 1, 1] = 1 - 2 * (x * x + z * z)
    rotation_matrix[:, 1, 2] = 2 * (y * z - w * x)
    rotation_matrix[:, 2, 0] = 2 * (x * z - w * y)
    rotation_matrix[:, 2, 1] = 2 * (y * z + w * x)
    rotation_matrix[:, 2, 2] = 1 - 2 * (x * x + y * y)
    scaling = gaussians.get_scaling.detach()[indices]
    covariance_3d = rotation_matrix @ torch.diag_embed(scaling * scaling) @ rotation_matrix.transpose(1, 2)
    covariance_2d = jacobian @ covariance_3d @ jacobian.transpose(1, 2)
    covariance_2d[:, 0, 0] += 0.3
    covariance_2d[:, 1, 1] += 0.3

    valid &= torch.isfinite(covariance_2d).all(dim=(1, 2))
    return covariance_2d, valid, denominator


def _quadratic_rect_min(inverse, center, rect):
    x0, y0, x1, y1 = rect
    if x0 <= center[0] <= x1 and y0 <= center[1] <= y1:
        return 0.0
    a, b, c = inverse[0, 0], inverse[0, 1], inverse[1, 1]
    candidates = []
    for x in (x0, x1):
        dx = x - center[0]
        dy = np.clip(-b * dx / c, y0 - center[1], y1 - center[1])
        candidates.append(a * dx * dx + 2 * b * dx * dy + c * dy * dy)
    for y in (y0, y1):
        dy = y - center[1]
        dx = np.clip(-b * dy / a, x0 - center[0], x1 - center[0])
        candidates.append(a * dx * dx + 2 * b * dx * dy + c * dy * dy)
    return float(min(candidates))


def _ellipse_intersects_rect(center, covariance, rect):
    if not np.isfinite(covariance).all() or np.linalg.det(covariance) <= 0:
        return False, None
    inverse = np.linalg.inv(covariance)
    return _quadratic_rect_min(inverse, center, rect) <= 9.0, inverse


def _draw_conic_outline(canvas, center, inverse, crop_x, crop_y, color):
    height, width = canvas.shape[:2]
    a, b, c = inverse[0, 0], inverse[0, 1], inverse[1, 1]
    global_y = np.arange(crop_y, crop_y + height, dtype=np.float64) + 0.5
    dy = global_y - center[1]
    linear = 2.0 * b * dy
    discriminant = linear * linear - 4.0 * a * (c * dy * dy - 9.0)
    valid = discriminant >= 0.0
    for sign in (-1.0, 1.0):
        roots = center[0] + (-linear[valid] + sign * np.sqrt(discriminant[valid])) / (2.0 * a)
        local_x = np.rint(roots - crop_x - 0.5).astype(np.int64)
        local_y = np.flatnonzero(valid)
        inside = (local_x >= 0) & (local_x < width)
        canvas[local_y[inside], local_x[inside]] = color

    global_x = np.arange(crop_x, crop_x + width, dtype=np.float64) + 0.5
    dx = global_x - center[0]
    linear = 2.0 * b * dx
    discriminant = linear * linear - 4.0 * c * (a * dx * dx - 9.0)
    valid = discriminant >= 0.0
    for sign in (-1.0, 1.0):
        roots = center[1] + (-linear[valid] + sign * np.sqrt(discriminant[valid])) / (2.0 * c)
        local_y = np.rint(roots - crop_y - 0.5).astype(np.int64)
        local_x = np.flatnonzero(valid)
        inside = (local_y >= 0) & (local_y < height)
        canvas[local_y[inside], local_x[inside]] = color


class CenterTileOutlineExporter:
    def __init__(self, camera, output_dir, interval=100, output_width=1920, output_height=1080, tile_size=16, canvas_size=128, projection_chunk_size=131072):
        self.camera = camera
        self.output_dir = os.path.abspath(output_dir)
        self.frame_dir = os.path.join(self.output_dir, "frames")
        os.makedirs(self.frame_dir, exist_ok=True)
        self.interval = int(interval)
        self.output_width = int(output_width)
        self.output_height = int(output_height)
        self.tile_size = int(tile_size)
        self.canvas_size = int(canvas_size)
        self.projection_chunk_size = int(projection_chunk_size)
        if self.tile_size <= 0 or self.canvas_size < self.tile_size or self.interval <= 0:
            raise ValueError("tile size, canvas size, and interval must be positive; canvas must contain tile")
        if self.projection_chunk_size <= 0:
            raise ValueError("projection chunk size must be positive")
        self.tile_x = (self.output_width - self.tile_size) // 2
        self.tile_y = (self.output_height - self.tile_size) // 2
        self.crop_x = (self.output_width - self.canvas_size) // 2
        self.crop_y = (self.output_height - self.canvas_size) // 2
        self.rows = []

    def export(self, gaussians, iteration):
        sx = self.output_width / self.camera.image_width
        sy = self.output_height / self.camera.image_height
        rect = (self.tile_x, self.tile_y, self.tile_x + self.tile_size, self.tile_y + self.tile_size)
        xyz = gaussians.get_xyz.detach()
        scaling = gaussians.get_scaling.detach()
        index_chunks = []
        scale_xy = torch.tensor([sx, sy], device=xyz.device, dtype=xyz.dtype)
        for start in range(0, xyz.shape[0], self.projection_chunk_size):
            end = min(start + self.projection_chunk_size, xyz.shape[0])
            centers_chunk, jacobian, valid, _ = _projection_terms(xyz[start:end], self.camera)
            centers_chunk = centers_chunk * scale_xy
            max_scale = scaling[start:end].amax(dim=1)
            # Frobenius norm is a conservative screen-space radius bound because
            # lambda_max(J R S^2 R^T J^T) <= ||J||_F^2 max(S)^2.
            radius_bound = 3.0 * torch.linalg.matrix_norm(jacobian, ord="fro", dim=(1, 2)) * max_scale * max(sx, sy)
            coarse = valid & (
                (centers_chunk[:, 0] + radius_bound >= rect[0]) & (centers_chunk[:, 0] - radius_bound <= rect[2])
                & (centers_chunk[:, 1] + radius_bound >= rect[1]) & (centers_chunk[:, 1] - radius_bound <= rect[3])
            )
            index_chunks.append(torch.nonzero(coarse, as_tuple=False).squeeze(1) + start)
        indices = torch.cat(index_chunks) if index_chunks else torch.empty(0, device=xyz.device, dtype=torch.long)
        centers, _, _, _ = _projection_terms(xyz[indices], self.camera)
        centers = centers * scale_xy
        covariance, precise_valid, depth = _projected_covariance(gaussians, self.camera, indices)
        scale_matrix = torch.tensor([[sx, 0.0], [0.0, sy]], device=centers.device, dtype=centers.dtype)
        covariance = scale_matrix[None, :, :] @ covariance @ scale_matrix[None, :, :]
        centers_cpu = centers.cpu().numpy()
        covariance_cpu = covariance.cpu().numpy()
        precise_valid = precise_valid.cpu().numpy()
        depth = depth.cpu().numpy()
        rgb = torch.clamp(SH_C0 * gaussians.get_features_dc.detach()[indices, 0, :] + 0.5, 0.0, 1.0)
        rgb = (rgb.cpu().numpy() * 255.0).round().astype(np.uint8)

        outlines = []
        for local_index in range(len(indices)):
            if not precise_valid[local_index]:
                continue
            intersects, inverse = _ellipse_intersects_rect(centers_cpu[local_index], covariance_cpu[local_index], rect)
            if intersects:
                outlines.append((depth[local_index], centers_cpu[local_index], inverse, rgb[local_index]))
        outlines.sort(key=lambda item: item[0], reverse=True)
        canvas = np.zeros((self.canvas_size, self.canvas_size, 3), dtype=np.uint8)
        for _, center, inverse, color in outlines:
            _draw_conic_outline(canvas, center, inverse, self.crop_x, self.crop_y, color)
        tile_offset = (self.canvas_size - self.tile_size) // 2
        tile_end = tile_offset + self.tile_size - 1
        canvas[tile_offset, tile_offset:tile_end + 1] = 255
        canvas[tile_end, tile_offset:tile_end + 1] = 255
        canvas[tile_offset:tile_end + 1, tile_offset] = 255
        canvas[tile_offset:tile_end + 1, tile_end] = 255
        path = os.path.join(self.frame_dir, f"iter_{iteration:06d}.png")
        Image.fromarray(canvas, mode="RGB").save(path, optimize=True)
        self.rows.append((iteration, int(gaussians.get_xyz.shape[0]), len(indices), len(outlines), path))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def finalize(self):
        with open(os.path.join(self.output_dir, "counts.csv"), "w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["iteration", "scene_gaussian_count", "bbox_candidates", "tile_intersections", "frame_path"])
            writer.writerows(self.rows)
        manifest = {
            "schema_version": 1,
            "camera": self.camera.image_name,
            "iterations": [row[0] for row in self.rows],
            "interval": self.interval,
            "view_resolution": [self.output_width, self.output_height],
            "tile_pixel_rect_xywh": [self.tile_x, self.tile_y, self.tile_size, self.tile_size],
            "canvas_pixel_rect_xywh": [self.crop_x, self.crop_y, self.canvas_size, self.canvas_size],
            "outline": "3-sigma projected covariance ellipse; exact polygon/containment intersection with center tile",
            "color": "clamp(0.28209479177387814 * features_dc + 0.5, 0, 1)",
            "background": "black; the center 16x16 tile is marked with a one-pixel white border",
        }
        with open(os.path.join(self.output_dir, "manifest.json"), "w", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
