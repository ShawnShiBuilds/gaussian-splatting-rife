#!/usr/bin/env python3
"""Generate values and gradients for one isotropic screen-space Gaussian."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render an isotropic 2D Gaussian and export analytic/finite-difference gradients."
    )
    parser.add_argument("--width", type=int, default=100)
    parser.add_argument("--height", type=int, default=100)
    parser.add_argument("--sigma", type=float, default=10.0, help="Screen-space standard deviation in pixels.")
    parser.add_argument("--amplitude", type=float, default=1.0)
    parser.add_argument("--center-x", type=float, default=None)
    parser.add_argument("--center-y", type=float, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis_outputs/single_gaussian_100x100"),
    )
    return parser.parse_args()


def gaussian(x: float, y: float, cx: float, cy: float, sigma: float, amplitude: float) -> float:
    radius_sq = (x - cx) ** 2 + (y - cy) ** 2
    return amplitude * math.exp(-radius_sq / (2.0 * sigma**2))


def make_grid(
    width: int, height: int, cx: float, cy: float, sigma: float, amplitude: float
) -> list[list[float]]:
    return [
        [gaussian(x, y, cx, cy, sigma, amplitude) for x in range(width)]
        for y in range(height)
    ]


def analytic_gradient(
    value: float, x: int, y: int, cx: float, cy: float, sigma: float
) -> tuple[float, float, float]:
    gx = -(x - cx) * value / sigma**2
    gy = -(y - cy) * value / sigma**2
    return gx, gy, math.hypot(gx, gy)


def forward_difference(
    values: list[list[float]], x: int, y: int, width: int, height: int
) -> tuple[float | None, float | None, float | None]:
    fdx = values[y][x + 1] - values[y][x] if x + 1 < width else None
    fdy = values[y + 1][x] - values[y][x] if y + 1 < height else None
    fd_magnitude = math.hypot(fdx, fdy) if fdx is not None and fdy is not None else None
    return fdx, fdy, fd_magnitude


def format_number(value: float | None) -> str:
    return "" if value is None else f"{value:.12e}"


def write_values_csv(
    path: Path,
    values: list[list[float]],
    width: int,
    height: int,
    cx: float,
    cy: float,
    sigma: float,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["x", "y", "color", "grad_x", "grad_y", "grad_magnitude", "forward_dx", "forward_dy", "forward_magnitude"]
        )
        for y in range(height):
            for x in range(width):
                value = values[y][x]
                gx, gy, magnitude = analytic_gradient(value, x, y, cx, cy, sigma)
                fdx, fdy, fd_magnitude = forward_difference(values, x, y, width, height)
                writer.writerow(
                    [
                        x,
                        y,
                        format_number(value),
                        format_number(gx),
                        format_number(gy),
                        format_number(magnitude),
                        format_number(fdx),
                        format_number(fdy),
                        format_number(fd_magnitude),
                    ]
                )


def write_matrix_csv(path: Path, values: list[list[float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        for row in values:
            writer.writerow(f"{value:.8f}" for value in row)


def write_center_row_csv(
    path: Path,
    values: list[list[float]],
    width: int,
    row: int,
    cx: float,
    cy: float,
    sigma: float,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["x", "y", "color", "grad_x", "grad_y", "grad_magnitude", "forward_dx"])
        for x in range(width):
            value = values[row][x]
            gx, gy, magnitude = analytic_gradient(value, x, row, cx, cy, sigma)
            fdx = values[row][x + 1] - value if x + 1 < width else None
            writer.writerow(
                [x, row, format_number(value), format_number(gx), format_number(gy), format_number(magnitude), format_number(fdx)]
            )


def color_map(value: float) -> tuple[int, int, int]:
    value = min(1.0, max(0.0, value))
    stops = ((0.0, (16, 20, 28)), (0.25, (32, 98, 152)), (0.5, (35, 168, 132)), (0.75, (238, 190, 66)), (1.0, (255, 250, 230)))
    for index in range(len(stops) - 1):
        left_pos, left_color = stops[index]
        right_pos, right_color = stops[index + 1]
        if value <= right_pos:
            t = (value - left_pos) / (right_pos - left_pos)
            return tuple(round(a + t * (b - a)) for a, b in zip(left_color, right_color))
    return stops[-1][1]


def diverging_map(value: float) -> tuple[int, int, int]:
    value = min(1.0, max(-1.0, value))
    neutral = (244, 244, 240)
    target = (188, 53, 57) if value >= 0 else (33, 102, 172)
    t = abs(value)
    return tuple(round(a + t * (b - a)) for a, b in zip(neutral, target))


def write_images(
    output_dir: Path,
    values: list[list[float]],
    width: int,
    height: int,
    cx: float,
    cy: float,
    sigma: float,
    amplitude: float,
) -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise RuntimeError("PNG output requires Pillow (pip install pillow).") from exc

    gradients = [
        [analytic_gradient(values[y][x], x, y, cx, cy, sigma) for x in range(width)]
        for y in range(height)
    ]
    max_gradient = amplitude * math.exp(-0.5) / sigma
    image_data = {
        "color_heatmap.png": [[color_map(values[y][x] / amplitude) for x in range(width)] for y in range(height)],
        "gradient_x.png": [[diverging_map(gradients[y][x][0] / max_gradient) for x in range(width)] for y in range(height)],
        "gradient_y.png": [[diverging_map(gradients[y][x][1] / max_gradient) for x in range(width)] for y in range(height)],
        "gradient_magnitude.png": [[color_map(gradients[y][x][2] / max_gradient) for x in range(width)] for y in range(height)],
    }

    grayscale = Image.new("L", (width, height))
    grayscale.putdata(
        [round(255 * min(1.0, max(0.0, value / amplitude))) for row in values for value in row]
    )
    grayscale.save(output_dir / "render_grayscale.png")

    panel_size = 400
    panels = []
    for filename, pixels in image_data.items():
        image = Image.new("RGB", (width, height))
        image.putdata([pixel for row in pixels for pixel in row])
        image.save(output_dir / filename)
        if list(image.get_flattened_data()) != [pixel for row in pixels for pixel in row]:
            raise RuntimeError(f"Pixel round-trip verification failed for {filename}")
        panels.append(image.resize((panel_size, panel_size), Image.Resampling.NEAREST))

    labels = ("Color C", "Analytic dC/dx", "Analytic dC/dy", "Gradient magnitude")
    overview = Image.new("RGB", (panel_size * 2, panel_size * 2 + 52), (250, 250, 247))
    draw = ImageDraw.Draw(overview)
    for index, (panel, label) in enumerate(zip(panels, labels)):
        column = index % 2
        row = index // 2
        x0 = column * panel_size
        y0 = row * (panel_size + 26)
        overview.paste(panel, (x0, y0 + 26))
        draw.text((x0 + 8, y0 + 6), label, fill=(20, 20, 20))
    overview.save(output_dir / "overview.png")

    plot_width, plot_height = 800, 420
    margin_left, margin_right, margin_top, margin_bottom = 70, 25, 35, 55
    plot = Image.new("RGB", (plot_width, plot_height), (250, 250, 247))
    draw = ImageDraw.Draw(plot)
    x0, y0 = margin_left, plot_height - margin_bottom
    x1, y1 = plot_width - margin_right, margin_top
    draw.line((x0, y0, x1, y0), fill=(30, 30, 30), width=2)
    draw.line((x0, y0, x0, y1), fill=(30, 30, 30), width=2)
    draw.text((12, 12), f"Center row y={math.floor(cy)}: color (yellow) and dC/dx (blue/red)", fill=(20, 20, 20))
    draw.text((x1 - 55, y0 + 25), "x pixel", fill=(20, 20, 20))
    draw.text((8, y1), "normalized", fill=(20, 20, 20))
    zero_y = y0 - (y0 - y1) / 2
    draw.line((x0, zero_y, x1, zero_y), fill=(170, 170, 170), width=1)
    center_row = int(math.floor(cy))
    color_points = []
    gradient_points = []
    for x in range(width):
        px = x0 + x * (x1 - x0) / (width - 1)
        value = values[center_row][x] / amplitude
        gx = gradients[center_row][x][0] / max_gradient
        color_points.append((px, y0 - value * (y0 - y1)))
        gradient_points.append((px, zero_y - gx * (y0 - y1) / 2))
    draw.line(color_points, fill=(218, 161, 29), width=3)
    draw.line(gradient_points, fill=(40, 105, 170), width=3)
    plot.save(output_dir / "center_row_profile.png")


def write_summary(
    path: Path,
    values: list[list[float]],
    width: int,
    height: int,
    cx: float,
    cy: float,
    sigma: float,
    amplitude: float,
) -> None:
    samples = []
    max_sample = (-1.0, 0, 0)
    max_forward = (-1.0, 0, 0)
    for y in range(height):
        for x in range(width):
            _, _, magnitude = analytic_gradient(values[y][x], x, y, cx, cy, sigma)
            if magnitude > max_sample[0]:
                max_sample = (magnitude, x, y)
            _, _, forward_magnitude = forward_difference(values, x, y, width, height)
            if forward_magnitude is not None and forward_magnitude > max_forward[0]:
                max_forward = (forward_magnitude, x, y)

    sample_points = ((49, 49), (50, 49), (59, 49), (60, 49), (69, 49), (0, 0))
    for x, y in sample_points:
        if x >= width or y >= height:
            continue
        value = values[y][x]
        gx, gy, magnitude = analytic_gradient(value, x, y, cx, cy, sigma)
        fdx, fdy, _ = forward_difference(values, x, y, width, height)
        samples.append((x, y, value, gx, gy, magnitude, fdx, fdy))

    theoretical_max = amplitude * math.exp(-0.5) / sigma
    lines = [
        f"# Single isotropic Gaussian: {width} x {height} numerical result",
        "",
        f"- Image: `{width} x {height}` pixels; pixel samples are at integer coordinates.",
        f"- Center: `({cx:.6g}, {cy:.6g})` pixels.",
        f"- Standard deviation: `sigma = {sigma:.6g}` pixels.",
        f"- Amplitude: `A = {amplitude:.6g}`; black background.",
        "- Color: `C(x,y) = A exp(-((x-cx)^2 + (y-cy)^2)/(2 sigma^2))`.",
        "- Analytic gradient: `grad C = -(C/sigma^2) (x-cx, y-cy)`.",
        "- Forward difference: `dx = C(x+1,y)-C(x,y)`, `dy = C(x,y+1)-C(x,y)`.",
        "",
        "## Extrema",
        "",
        f"- Largest sampled color: `{max(max(row) for row in values):.12e}`.",
        f"- Theoretical maximum gradient magnitude: `{theoretical_max:.12e}` at radius `r = sigma = {sigma:.6g}`.",
        f"- Largest sampled analytic gradient: `{max_sample[0]:.12e}` at pixel `({max_sample[1]}, {max_sample[2]})`.",
        f"- Largest sampled forward-difference magnitude: `{max_forward[0]:.12e}` at pixel `({max_forward[1]}, {max_forward[2]})`.",
        "",
        "## Selected pixels",
        "",
        "| x | y | color | grad_x | grad_y | |grad| | forward_dx | forward_dy |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for x, y, value, gx, gy, magnitude, fdx, fdy in samples:
        lines.append(
            f"| {x} | {y} | {value:.9e} | {gx:.9e} | {gy:.9e} | {magnitude:.9e} | {fdx:.9e} | {fdy:.9e} |"
        )
    lines.extend(
        [
            "",
            f"`gaussian_values.csv` contains all {width * height:,} pixels and both gradient definitions. "
            f"`color_matrix.csv` is the {height} x {width} color matrix without coordinate columns.",
            "`render_grayscale.png` is the actual white-on-black scalar rendering; "
            "the overview uses false color only to make small values and gradient signs visible.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.width <= 0 or args.height <= 0:
        raise ValueError("width and height must be positive")
    if args.sigma <= 0.0:
        raise ValueError("sigma must be positive")
    if args.amplitude <= 0.0:
        raise ValueError("amplitude must be positive")

    cx = (args.width - 1) / 2.0 if args.center_x is None else args.center_x
    cy = (args.height - 1) / 2.0 if args.center_y is None else args.center_y
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    values = make_grid(args.width, args.height, cx, cy, args.sigma, args.amplitude)
    center_row = int(math.floor(cy))
    write_values_csv(output_dir / "gaussian_values.csv", values, args.width, args.height, cx, cy, args.sigma)
    write_matrix_csv(output_dir / "color_matrix.csv", values)
    write_center_row_csv(output_dir / f"center_row_y{center_row}.csv", values, args.width, center_row, cx, cy, args.sigma)
    write_images(output_dir, values, args.width, args.height, cx, cy, args.sigma, args.amplitude)
    write_summary(output_dir / "README.md", values, args.width, args.height, cx, cy, args.sigma, args.amplitude)
    print(f"Wrote Gaussian analysis to {output_dir}")


if __name__ == "__main__":
    main()
