"""Measure people counting against hand-labelled counts (no detector run).

CSV columns: ``image_id`` (or ``filename``) and ``count``. Stored detections
are re-counted at several thresholds, with and without duplicate cleanup,
so the best ``confidence_threshold`` can be picked from data.
"""
from __future__ import annotations

import csv
from pathlib import Path

from ..catalog import Catalog
from ..config import PROJECT_ROOT, Config
from .people import count_people
from .store import FeatureStore


def evaluate_people(config: Config, csv_path, thresholds):
    path = Path(csv_path)
    path = path if path.is_absolute() else PROJECT_ROOT / path
    store = FeatureStore.load(config.index_root, config.feature_config.people)
    if store is None:
        raise ValueError("Chưa có features.json; chạy .\\backend\\run.ps1 -Mode features -Only people trước.")
    catalog = Catalog(config.data_root)
    by_name = {}
    for photo in catalog.photos:
        by_name.setdefault(photo.path.name, []).append(photo)
    truth, missing = [], []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row.get("image_id") or row.get("filename") or "").strip()
            photo = catalog.by_id.get(key) or (by_name.get(key) or [None])[0]
            if photo is None or not str(row.get("count", "")).strip():
                missing.append(key)
                continue
            truth.append((photo, int(row["count"])))
    if not truth:
        raise ValueError("Không có dòng hợp lệ (cần cột image_id/filename và count).")
    report = {"images": len(truth), "missing_or_invalid": missing[:20], "results": []}
    for threshold in thresholds:
        for label, rules in (("raw", None), ("dedupe", config.feature_config.people)):
            errors, exact, unknown, signed = [], 0, 0, 0
            for photo, expected in truth:
                predicted = count_people(store.section(photo, "people"), threshold, rules)
                if predicted is None:
                    unknown += 1
                    continue
                errors.append(abs(predicted - expected))
                signed += predicted - expected
                exact += predicted == expected
            n = len(errors)
            report["results"].append({
                "threshold": threshold, "mode": label, "evaluated": n, "not_processed": unknown,
                "exact_accuracy": round(exact / n, 4) if n else None,
                "mae": round(sum(errors) / n, 4) if n else None,
                "mean_bias": round(signed / n, 4) if n else None,  # >0 over-counts, <0 under-counts
            })
    best = [r for r in report["results"] if r["mae"] is not None]
    report["best"] = min(best, key=lambda r: (r["mae"], -r["exact_accuracy"])) if best else None
    return report
