"""Weighted similarity from separately inspectable, normalised components.

Each component is mapped to [0, 1] on its own scale before weighting:

* semantic: SigLIP 2 cosine, min-max normalised over the candidate set;
* people:   1 / (1 + |count_a - count_b| / people_scale);
* color:    HSV histogram intersection (already in [0, 1]);
* location: 1 for the same cluster; with GPS on both sides
            exp(-distance / gps_radius_m); otherwise 0.

A component missing for a candidate (not processed, error, disabled) is left
out and the remaining weights are renormalised for that candidate, so old
indexes without feature metadata still rank by SigLIP alone.
"""
from __future__ import annotations

import math

import numpy as np

from .config import COMPONENTS
from .location import haversine_m


def _minmax(values):
    values = np.asarray(values, dtype=np.float64)
    low, high = values.min(), values.max()
    return np.ones_like(values) if high - low < 1e-12 else (values - low) / (high - low)


def combine(query_photo, candidates, semantic, store, catalog, weights, people_scale, threshold, gps_radius_m):
    """Return per-candidate {"score", "components"} for ``candidates`` (image IDs).

    ``semantic``: dict image_id -> raw cosine, or None when no index is ready.
    """
    components = {name: [None] * len(candidates) for name in COMPONENTS}
    if semantic:
        known = [i for i, image_id in enumerate(candidates) if image_id in semantic]
        if known:
            normalised = _minmax([semantic[candidates[i]] for i in known])
            for i, value in zip(known, normalised):
                components["semantic"][i] = float(value)
    if store is not None:
        query_people = store.people_count(query_photo, threshold)
        query_hist = store.histogram(query_photo.image_id)
        query_location = store.section(query_photo, "location")
        for i, image_id in enumerate(candidates):
            photo = catalog.by_id[image_id]
            count = store.people_count(photo, threshold)
            if query_people is not None and count is not None:
                components["people"][i] = 1.0 / (1.0 + abs(query_people - count) / people_scale)
            hist = store.histogram(image_id)
            if query_hist is not None and hist is not None:
                components["color"][i] = float(np.minimum(query_hist, hist).sum())
            other = store.section(photo, "location")
            if query_location.get("cluster_id") and other.get("cluster_id"):
                if query_location["cluster_id"] == other["cluster_id"]:
                    components["location"][i] = 1.0
                elif query_location.get("gps") and other.get("gps"):
                    distance = haversine_m(query_location["gps"], other["gps"])
                    components["location"][i] = math.exp(-distance / gps_radius_m)
                else:
                    components["location"][i] = 0.0
    results = []
    for i in range(len(candidates)):
        parts = {name: components[name][i] for name in COMPONENTS}
        active = {name: weights[name] for name, value in parts.items() if value is not None and weights[name] > 0}
        total = sum(active.values())
        score = sum(weights[name] * parts[name] for name in active) / total if total else None
        results.append({"score": score, "components": {k: None if v is None else round(v, 6) for k, v in parts.items()},
                        "weights_used": {k: round(v / total, 6) for k, v in active.items()} if total else {}})
    return results
