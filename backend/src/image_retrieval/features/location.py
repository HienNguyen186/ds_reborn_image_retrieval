"""Location signals and scene/location clustering.

Priority of real location evidence: EXIF GPS > labels file > folder name
(only when explicitly enabled). Without any of them, clusters are visual
scene estimates only: they never claim a geographic place and no GPS is
invented.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from .config import LocationConfig

GPS_IFD = 0x8825
KIND_PREFIX = {"geo": "geo", "label": "loc", "visual": "vis"}
KIND_DESCRIPTION = {
    "geo": "Nhóm theo GPS EXIF, tách tiếp theo đặc điểm ảnh",
    "label": "Nhóm theo nhãn vị trí có sẵn, tách tiếp theo đặc điểm ảnh",
    "visual": "Cụm vị trí/khung cảnh ước lượng từ hình ảnh; không phải địa điểm địa lý đã xác minh",
}


def _rational(value):
    try:
        if isinstance(value, tuple):
            return float(value[0]) / float(value[1])
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _degrees(values, ref):
    if not values or len(values) != 3:
        return None
    parts = [_rational(v) for v in values]
    if any(p is None for p in parts):
        return None
    degrees = parts[0] + parts[1] / 60 + parts[2] / 3600
    return -degrees if str(ref).upper().startswith(("S", "W")) else degrees


def read_exif_gps(path: Path):
    """Return {lat, lon[, alt]} from EXIF, or None. Rejects (0, 0) placeholders."""
    try:
        with Image.open(path) as image:
            gps = image.getexif().get_ifd(GPS_IFD)
    except (OSError, ValueError):
        return None
    if not gps:
        return None
    lat, lon = _degrees(gps.get(2), gps.get(1, "N")), _degrees(gps.get(4), gps.get(3, "E"))
    if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
        return None
    result = {"lat": round(lat, 7), "lon": round(lon, 7)}
    altitude = _rational(gps.get(6)) if gps.get(6) is not None else None
    if altitude is not None:
        result["alt"] = round(-altitude if gps.get(5) in (1, b"\x01") else altitude, 2)
    return result


def load_labels(path: Path | None):
    """CSV (columns image_id|filename and location|label) or JSON {key: label}."""
    if path is None:
        return {}
    if not path.is_file():
        raise ValueError(f"Không tìm thấy file nhãn vị trí: {path}")
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return {str(k): str(v).strip() for k, v in data.items() if str(v).strip()}
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row.get("image_id") or row.get("filename") or "").strip()
            value = (row.get("location") or row.get("label") or "").strip()
            if key and value:
                labels[key] = value
    return labels


def location_evidence(photo, config: LocationConfig, labels):
    """Real location evidence for one image, or {"source": "none"}."""
    if config.use_exif_gps:
        gps = read_exif_gps(photo.path)
        if gps:
            return {"source": "exif_gps", "gps": gps}
    label = labels.get(photo.image_id) or labels.get(photo.path.name)
    if label:
        return {"source": "labels_file", "label": label}
    if config.folder_as_location:
        parent = PurePosixPath(photo.image_id).parent.parts
        if parent:
            return {"source": "folder", "label": "/".join(parent[:config.folder_depth])}
    return {"source": "none"}


def haversine_m(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (a["lat"], a["lon"], b["lat"], b["lon"]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * math.asin(math.sqrt(min(1.0, h)))


def _gps_groups(items, radius):
    """Greedy leader grouping by GPS distance (deterministic by image order)."""
    leaders, groups = [], {}
    for image_id, gps in items:
        for number, leader in enumerate(leaders):
            if haversine_m(leader, gps) <= radius:
                groups[image_id] = number
                break
        else:
            groups[image_id] = len(leaders)
            leaders.append(gps)
    return groups, leaders


def cosine(query, matrix):
    return np.asarray(matrix) @ np.asarray(query)


def layout_similarity(query, matrix):
    """Correlation of zero-mean layouts; two flat (structureless) images match."""
    matrix, query = np.asarray(matrix), np.asarray(query)
    flat_rows = np.linalg.norm(matrix, axis=-1) < 1e-6
    flat_query = np.linalg.norm(query) < 1e-6
    return np.where(flat_rows & flat_query, 1.0, matrix @ query)


def intersection(query, matrix):
    return np.minimum(np.asarray(matrix), np.asarray(query)[None, :]).sum(axis=-1)


def _centroid(matrix, rows, function):
    mean = matrix[rows].mean(axis=0)
    if function in (cosine, layout_similarity):
        norm = np.linalg.norm(mean)
        mean = mean / norm if norm > 1e-9 else mean
    return mean


def _visual_clusters(signals, refine_passes):
    """Leader clustering where EVERY available signal must exceed its threshold.

    ``signals`` maps name -> (matrix, threshold, similarity function).
    Requiring all signals prevents merging images that are only semantically
    close (e.g. two different kitchens with similar SigLIP embeddings).
    """
    count = len(next(iter(signals.values()))[0])
    labels = -np.ones(count, dtype=int)

    def passing(query_by_name):
        sims = {name: function(query_by_name[name], matrix) for name, (matrix, _, function) in signals.items()}
        ok = np.all([sims[name] >= threshold for name, (_, threshold, _) in signals.items()], axis=0)
        return ok, np.mean([sims[name] for name in signals], axis=0)

    for row in range(count):
        if labels[row] >= 0:
            continue
        ok, _ = passing({name: matrix[row] for name, (matrix, _, _) in signals.items()})
        cluster = labels.max() + 1
        labels[np.flatnonzero(ok & (labels < 0))] = cluster
        labels[row] = cluster

    for _ in range(refine_passes):
        clusters = sorted(set(labels.tolist()))
        scores = []
        for cluster in clusters:
            rows = np.flatnonzero(labels == cluster)
            ok, mean = passing({name: _centroid(matrix, rows, function)
                                for name, (matrix, _, function) in signals.items()})
            scores.append(np.where(ok, mean, -np.inf))
        scores = np.asarray(scores)
        best = np.asarray(clusters)[scores.argmax(axis=0)]
        updated = np.where(np.isfinite(scores.max(axis=0)), best, labels)
        remap = {old: new for new, old in enumerate(dict.fromkeys(updated.tolist()))}
        updated = np.asarray([remap[v] for v in updated.tolist()])
        if np.array_equal(updated, labels):
            break
        labels = updated
    return labels


def cluster_images(image_ids, evidence, signals, config: LocationConfig):
    """Assign cluster IDs.

    1. Partition by real location evidence (GPS radius groups or labels);
       images with different real locations are never merged.
    2. Inside each partition, split by visual signals (all must agree).
    ``signals``: name -> (matrix aligned with image_ids, threshold, function).
    """
    partitions = {}
    gps_items = [(i, evidence[i]["gps"]) for i in image_ids if evidence[i]["source"] == "exif_gps"]
    gps_groups, gps_leaders = _gps_groups(gps_items, config.gps_radius_m)
    for image_id in image_ids:
        item = evidence[image_id]
        if item["source"] == "exif_gps":
            key = ("geo", str(gps_groups[image_id]))
        elif item["source"] in {"labels_file", "folder"}:
            key = ("label", item["label"])
        else:
            key = ("visual", "")
        partitions.setdefault(key, []).append(image_id)
    position = {image_id: row for row, image_id in enumerate(image_ids)}
    assignments, clusters, counters = {}, [], {kind: 0 for kind in KIND_PREFIX}
    for (kind, name), members in sorted(partitions.items()):
        rows = [position[m] for m in members]
        local = {key: (matrix[rows], threshold, function) for key, (matrix, threshold, function) in signals.items()}
        labels = _visual_clusters(local, config.refine_passes) if local else np.zeros(len(rows), dtype=int)
        for sub in dict.fromkeys(labels.tolist()):
            subset = [members[i] for i in np.flatnonzero(labels == sub)]
            cluster_id = f"{KIND_PREFIX[kind]}-{counters[kind]:04d}"
            counters[kind] += 1
            info = {"cluster_id": cluster_id, "kind": kind, "size": len(subset),
                    "is_geographic": kind == "geo", "description": KIND_DESCRIPTION[kind]}
            if kind == "geo":
                info["gps_anchor"] = gps_leaders[int(name)]
            elif kind == "label":
                info["location_label"] = name
            clusters.append(info)
            for image_id in subset:
                assignments[image_id] = cluster_id
    return assignments, clusters
