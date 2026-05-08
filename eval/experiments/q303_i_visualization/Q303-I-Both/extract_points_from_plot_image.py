#!/usr/bin/env python3
"""
Recover scatter coordinates from the rendered plot image only.

The extractor intentionally ignores the CSV/JSON sidecar artifacts and works
from raster information:
- discover the dominant blue/red marker core colors from the image
- find connected components for those exact core colors
- drop the legend marker in the upper-right
- calibrate axes from gridline spacing visible in the image
- convert marker-center pixels into chart coordinates
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Component:
    area: int
    x0: int
    y0: int
    x1: int
    y1: int
    cx: float
    cy: float


def load_image(image_path: Path) -> np.ndarray:
    return np.array(Image.open(image_path).convert("RGBA"))


def dominant_series_colors(rgb: np.ndarray) -> dict[str, tuple[int, int, int]]:
    pixels = rgb.reshape(-1, 3)
    chromatic = []
    for pixel in pixels:
        r, g, b = (int(channel) for channel in pixel)
        if max(r, g, b) - min(r, g, b) <= 8:
            continue
        if min(r, g, b) < 40:
            continue
        if min(r, g, b) > 230 and max(r, g, b) > 245:
            continue
        chromatic.append((r, g, b))

    counts = Counter(chromatic)
    blue = None
    red = None
    for color, _ in counts.most_common():
        r, g, b = color
        if blue is None and b > r:
            blue = color
        if red is None and r > b:
            red = color
        if blue is not None and red is not None:
            break

    if blue is None or red is None:
        raise RuntimeError("Failed to detect dominant blue/red series colors from the image")

    return {"infer": blue, "target": red}


def connected_components(mask: np.ndarray) -> list[Component]:
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    components: list[Component] = []

    for y in range(height):
        for x in range(width):
            if not mask[y, x] or visited[y, x]:
                continue

            stack = [(y, x)]
            visited[y, x] = True
            xs: list[int] = []
            ys: list[int] = []

            while stack:
                cy, cx = stack.pop()
                xs.append(cx)
                ys.append(cy)
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))

            area = len(xs)
            components.append(
                Component(
                    area=area,
                    x0=min(xs),
                    y0=min(ys),
                    x1=max(xs),
                    y1=max(ys),
                    cx=float(sum(xs) / area),
                    cy=float(sum(ys) / area),
                )
            )

    return components


def group_centers(indices: np.ndarray, min_run: int) -> list[float]:
    if len(indices) == 0:
        return []

    centers: list[float] = []
    start = int(indices[0])
    previous = int(indices[0])
    run_length = 1

    for idx in indices[1:]:
        idx = int(idx)
        if idx == previous + 1:
            previous = idx
            run_length += 1
            continue

        if run_length >= min_run:
            centers.append((start + previous) / 2.0)
        start = previous = idx
        run_length = 1

    if run_length >= min_run:
        centers.append((start + previous) / 2.0)

    return centers


def detect_axis_calibration(rgb: np.ndarray) -> dict[str, float]:
    gray_mask = np.all((rgb >= 230) & (rgb <= 245), axis=2)
    dark_mask = np.all(rgb < 60, axis=2)

    plot_band_rows = slice(40, rgb.shape[0] - 120)
    plot_band_cols = slice(120, rgb.shape[1] - 10)

    vertical_counts = gray_mask[plot_band_rows, plot_band_cols].sum(axis=0)
    vertical_threshold = max(100, int(vertical_counts.max() * 0.8))
    vertical_indices = np.where(vertical_counts >= vertical_threshold)[0] + plot_band_cols.start
    vertical_centers = group_centers(vertical_indices, min_run=1)
    if len(vertical_centers) < 3:
        raise RuntimeError("Failed to detect vertical gridlines for x-axis calibration")

    vertical_centers.sort()
    x_step = float(np.mean(np.diff(vertical_centers[: min(8, len(vertical_centers))])))
    x_left = float(vertical_centers[0] - x_step)
    x_right = float(x_left + x_step * (0.43 / 0.05))

    horizontal_counts = gray_mask[plot_band_rows, plot_band_cols].sum(axis=1)
    horizontal_threshold = max(100, int(horizontal_counts.max() * 0.8))
    horizontal_indices = np.where(horizontal_counts >= horizontal_threshold)[0] + plot_band_rows.start
    horizontal_centers = group_centers(horizontal_indices, min_run=1)
    if len(horizontal_centers) < 3:
        raise RuntimeError("Failed to detect horizontal gridlines for y-axis calibration")

    horizontal_centers.sort()
    y_step = float(np.mean(np.diff(horizontal_centers)))
    y_top = float(horizontal_centers[0] - y_step)
    y_bottom = float(horizontal_centers[-1] + y_step)

    axis_column = int(np.argmax(dark_mask[:, : rgb.shape[1] // 4].sum(axis=0)))
    axis_row = int(np.argmax(dark_mask[rgb.shape[0] // 2 :, :].sum(axis=1)) + rgb.shape[0] // 2)

    return {
        "x_left": x_left,
        "x_right": x_right,
        "y_top": y_top,
        "y_bottom": y_bottom,
        "axis_column": float(axis_column),
        "axis_row": float(axis_row),
        "x_step_pixels": x_step,
        "y_step_pixels": y_step,
    }


def filter_data_components(components: list[Component], width: int) -> list[Component]:
    filtered = [component for component in components if component.area >= 100]
    filtered.sort(key=lambda component: (component.y0, component.x0))

    # Remove the legend marker, which is the top-most large component in the upper-right.
    legend_candidates = [
        component
        for component in filtered
        if component.cx > width * 0.75 and component.cy < 200
    ]
    if legend_candidates:
        legend = min(legend_candidates, key=lambda component: component.cy)
        filtered = [component for component in filtered if component != legend]

    filtered.sort(key=lambda component: (component.cx, component.cy))
    return filtered


def components_to_matrix(components: list[Component], calibration: dict[str, float]) -> list[list[float]]:
    x_left = calibration["x_left"]
    x_right = calibration["x_right"]
    y_top = calibration["y_top"]
    y_bottom = calibration["y_bottom"]

    xs = []
    ys = []
    for component in components:
        x_value = (component.cx - x_left) * 0.43 / (x_right - x_left)
        y_value = 1.0 + (y_bottom - component.cy) * 4.0 / (y_bottom - y_top)
        xs.append(float(x_value))
        ys.append(float(y_value))

    return [xs, ys]


def build_output(image_path: Path) -> dict:
    rgba = load_image(image_path)
    rgb = rgba[:, :, :3]
    colors = dominant_series_colors(rgb)
    calibration = detect_axis_calibration(rgb)

    result = {
        "image_path": str(image_path),
        "detected_colors": {name: list(color) for name, color in colors.items()},
        "axis_calibration": calibration,
        "series": {},
    }

    for name, color in colors.items():
        mask = np.all(rgb == np.array(color, dtype=np.uint8), axis=2)
        components = connected_components(mask)
        data_components = filter_data_components(components, rgb.shape[1])
        matrix = components_to_matrix(data_components, calibration)
        result["series"][name] = {
            "count": len(data_components),
            "components": [
                {
                    "area": component.area,
                    "bbox": [component.x0, component.y0, component.x1, component.y1],
                    "center_px": [component.cx, component.cy],
                }
                for component in data_components
            ],
            "matrix": matrix,
        }

    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image-path",
        type=Path,
        default=Path("cluster_distance_vs_mock_quality__jina-v3.png"),
    )
    parser.add_argument("--pretty", action="store_true")
    args = parser.parse_args()

    output = build_output(args.image_path)
    indent = 2 if args.pretty else None
    print(json.dumps(output, indent=indent, sort_keys=True))


if __name__ == "__main__":
    main()
