"""Pixel-only colour descriptors: dominant colours, HSV histogram, layout.

No model is involved. Colour names reuse the project's 11-colour palette
(``src.color_retrieval.palette``) so they match the existing colour search.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from src.color_retrieval.palette import COLOR_NAMES, PALETTE_LAB, rgb_to_lab

from .config import ColorConfig


def _lab_to_rgb(lab):
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16) / 116
    fx, fz = fy + lab[..., 1] / 500, fy - lab[..., 2] / 200
    delta = 6 / 29

    def inverse(f):
        return np.where(f > delta, f ** 3, 3 * delta ** 2 * (f - 4 / 29))

    xyz = np.stack((inverse(fx), inverse(fy), inverse(fz)), axis=-1) * [0.95047, 1.0, 1.08883]
    linear = xyz @ np.asarray([[3.2404542, -0.9692660, 0.0556434],
                               [-1.5371385, 1.8760108, -0.2040259],
                               [-0.4985314, 0.0415560, 1.0572252]])
    linear = np.clip(linear, 0, 1)
    rgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.clip(np.round(rgb * 255), 0, 255).astype(int)


def _kmeans(points, k, iterations):
    """Deterministic k-means++ (seed 0) in Lab space."""
    rng = np.random.default_rng(0)
    k = min(k, len(np.unique(points.round(1), axis=0)))
    centers = [points[rng.integers(len(points))]]
    for _ in range(1, k):
        distance = np.min(((points[:, None] - np.asarray(centers)[None]) ** 2).sum(-1), axis=1)
        total = distance.sum()
        centers.append(points[rng.choice(len(points), p=distance / total)] if total > 0 else points[0])
    centers = np.asarray(centers, dtype=np.float64)
    for _ in range(iterations):
        labels = ((points[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
        updated = np.asarray([points[labels == i].mean(0) if np.any(labels == i) else centers[i]
                              for i in range(len(centers))])
        if np.allclose(updated, centers, atol=1e-3):
            centers = updated
            break
        centers = updated
    labels = ((points[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
    return centers, labels


def dominant_colors(image: Image.Image, config: ColorConfig):
    sample = image.convert("RGB").resize((config.sample_size, config.sample_size), Image.Resampling.BOX)
    pixels = np.asarray(sample, dtype=np.uint8).reshape(-1, 3)
    lab = rgb_to_lab(pixels).astype(np.float64)
    centers, labels = _kmeans(lab, config.num_colors, config.kmeans_iterations)
    counts = np.bincount(labels, minlength=len(centers))
    colors = []
    for index in np.argsort(-counts, kind="stable"):
        if counts[index] == 0:
            continue
        rgb = _lab_to_rgb(centers[index])
        name = COLOR_NAMES[int(((PALETTE_LAB - centers[index]) ** 2).sum(1).argmin())]
        colors.append({"hex": "#{:02x}{:02x}{:02x}".format(*rgb), "ratio": round(float(counts[index] / counts.sum()), 4),
                       "name": name, "lab": [round(float(v), 2) for v in centers[index]]})
    return colors


def color_histogram(image: Image.Image, config: ColorConfig):
    """L1-normalised joint HSV histogram, comparable across images."""
    sample = image.convert("RGB").resize((config.sample_size, config.sample_size), Image.Resampling.BOX)
    hsv = np.asarray(sample.convert("HSV"), dtype=np.int64).reshape(-1, 3)
    bins = np.asarray(config.histogram_bins)
    index = np.minimum(hsv * bins // 256, bins - 1)
    flat = (index[:, 0] * bins[1] + index[:, 1]) * bins[2] + index[:, 2]
    histogram = np.bincount(flat, minlength=int(bins.prod())).astype(np.float32)
    return histogram / histogram.sum()


def layout_descriptor(image: Image.Image, config: ColorConfig):
    """Zero-mean, unit-norm low-resolution luminance map (scene structure)."""
    small = np.asarray(image.convert("L").resize(config.layout_size, Image.Resampling.BOX), dtype=np.float32).ravel()
    small -= small.mean()
    norm = np.linalg.norm(small)
    return small / norm if norm > 1e-6 else small


def histogram_similarity(query, histograms):
    """Histogram intersection in [0, 1]."""
    return np.minimum(np.asarray(histograms), np.asarray(query)[None, :]).sum(axis=-1)

