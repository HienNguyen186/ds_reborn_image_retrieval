"""Build people / colour / location features with per-image caches.

* Each task has its own cache under ``features/cache/<task>/<signature>``,
  keyed like the SigLIP cache (image path, size, mtime). Re-runs reuse it.
* Tasks not requested with ``tasks=...`` are read from cache only, so the
  detector is never loaded just to refresh colours or clusters.
* Failures are recorded per image (``status: "error"``); missing results
  stay ``not_processed``. A count is never defaulted to 0.
* SigLIP embeddings are only read (from index.npz) to help clustering.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from pathlib import Path

import numpy as np

from ..catalog import Catalog, load_image
from ..config import PROJECT_ROOT, Config
from .colors import color_histogram, dominant_colors, layout_descriptor
from .location import cluster_images, cosine, intersection, layout_similarity, load_labels, location_evidence
from .attributes import POSE_ACTIONS, LabelSet, action_zone_logits, context_box, torso_box, torso_color
from .people import TorchvisionPersonDetector, kept_detections
from .store import feature_root

logger = logging.getLogger(__name__)
TASKS = ("people", "persons", "colors", "clusters")


def _key(photo):
    return hashlib.sha256(json.dumps(photo.fingerprint).encode()).hexdigest()


def _atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez(stream, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def semantic_vectors(config: Config, catalog: Catalog):
    """Full-image SigLIP vectors from a matching index, else None (read only)."""
    path = config.index_root / "index.npz"
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"].item()))
            if metadata.get("signature") != config.signature or metadata.get("dataset") != catalog.fingerprint:
                return None
            records = json.loads(str(data["records"].item()))
            vectors = data["vectors"]
            return {record["image_id"]: vectors[row] for row, record in enumerate(records)
                    if record["label"] == "full"}
    except (OSError, ValueError, KeyError):
        return None


class FeatureBuilder:
    def __init__(self, config: Config, detector_factory=None, progress=None, stop=None, encoder_factory=None):
        self.config = config
        self.features = config.feature_config
        self.root = feature_root(config.index_root)
        self.detector_factory = detector_factory or (lambda people: TorchvisionPersonDetector(
            people, config.cache_root, config.local_files_only))
        self.detector = None
        self.encoder_factory = encoder_factory
        self.encoder = None
        self.progress = progress or (lambda message: None)
        self.stop = stop

    def _check_stop(self):
        if self.stop is not None and self.stop():
            raise KeyboardInterrupt

    # ---- people -----------------------------------------------------------
    def _people(self, photos, compute, rebuild):
        people = self.features.people
        if not people.enabled:
            return {p.image_id: {"status": "disabled"} for p in photos}
        cache = self.root / "cache" / "people" / people.signature
        results, pending = {}, []
        for photo in photos:
            cached = None if rebuild else _read_json(cache / f"{_key(photo)}.json")
            if cached and cached.get("status") == "ok":
                results[photo.image_id] = cached
            elif photo.error:
                results[photo.image_id] = {"status": "error", "error": f"Ảnh lỗi: {photo.error}"}
            elif compute:
                pending.append(photo)
            else:
                results[photo.image_id] = {"status": "not_processed"}
        for start in range(0, len(pending), people.batch_size):
            self._check_stop()
            batch = pending[start:start + people.batch_size]
            images, loaded = [], []
            for photo in batch:
                try:
                    images.append(load_image(photo))
                    loaded.append(photo)
                except Exception as exc:  # unreadable pixels: record, do not count as 0
                    results[photo.image_id] = {"status": "error", "error": f"Không đọc được ảnh: {exc}"}
            if not loaded:
                continue
            if self.detector is None:
                self.progress("Đang nạp detector người (lần đầu có thể tải weights)…")
                self.detector = self.detector_factory(people)
            try:
                outputs = self.detector.detect(images)
            except Exception:
                # Isolate the failing image instead of failing the whole batch.
                outputs = []
                for image in images:
                    try:
                        outputs.append(self.detector.detect([image])[0])
                    except Exception as exc:
                        outputs.append(exc)
            for photo, image, output in zip(loaded, images, outputs):
                image.close()
                if isinstance(output, Exception):
                    results[photo.image_id] = {"status": "error", "error": f"Detector lỗi: {output}"}
                    continue
                entry = {"status": "ok", "detections": output,
                         "detector": getattr(self.detector, "name", type(self.detector).__name__),
                         "store_min_confidence": people.store_min_confidence,
                         "image_size": [photo.width, photo.height]}
                _atomic_write(cache / f"{_key(photo)}.json", json.dumps(entry).encode())
                results[photo.image_id] = entry
            self.progress(f"Người: {min(start + people.batch_size, len(pending))}/{len(pending)} ảnh cần xử lý")
        return results

    # ---- persons: garment / pattern / action / crop embeddings -------------
    def _get_encoder(self):
        if self.encoder is None:
            self.progress("Đang nạp SigLIP 2 cho thuộc tính người…")
            if self.encoder_factory is None:
                from ..encoder import SiglipEncoder
                self.encoder_factory = SiglipEncoder
            self.encoder = self.encoder_factory(self.config)
        return self.encoder

    def _persons(self, photos, people, compute, rebuild):
        persons = self.features.persons
        people_cfg = self.features.people
        if not persons.enabled or not people_cfg.enabled:
            return {p.image_id: {"status": "disabled"} for p in photos}, {}
        signature = persons.signature(people_cfg, self.config.signature)
        cache = self.root / "cache" / "persons" / signature
        results, vectors, pending = {}, {}, []
        for photo in photos:
            path = cache / f"{_key(photo)}.npz"
            if path.exists() and not rebuild:
                try:
                    with np.load(path, allow_pickle=False) as data:
                        results[photo.image_id] = json.loads(str(data["entry"].item()))
                        vectors[photo.image_id] = data["vectors"].astype(np.float32)
                    continue
                except (OSError, ValueError, KeyError):
                    pass
            source = people[photo.image_id]
            if source.get("status") != "ok":
                results[photo.image_id] = {"status": "not_processed" if source.get("status") != "error" else "error",
                                           "reason": "Cần kết quả đếm người (task people) trước."}
            elif not compute:
                results[photo.image_id] = {"status": "not_processed"}
            else:
                pending.append(photo)
        if not pending:
            return results, vectors
        encoder = self._get_encoder()
        scale = float(getattr(encoder, "logit_scale", 100.0))
        label_sets = {name: LabelSet(labels, encoder.encode_text) for name, labels in persons.label_sets().items()}
        for number, photo in enumerate(pending, 1):
            self._check_stop()
            boxes = kept_detections(people[photo.image_id], people_cfg.confidence_threshold, people_cfg)
            boxes = boxes[:persons.max_persons_per_image]
            try:
                image = load_image(photo) if boxes else None
            except Exception as exc:
                results[photo.image_id] = {"status": "error", "error": f"Không đọc được ảnh: {exc}"}
                continue
            try:
                entry, person_vectors = {"status": "ok", "persons": []}, np.zeros((0, 0), np.float32)
                if boxes:
                    size = image.size
                    # Two SigLIP passes per person (torso + context); the context
                    # crop doubles as the person embedding for text search.
                    torso = [image.crop(torso_box(b["bbox"], size)) for b in boxes]
                    context = [image.crop(context_box(b["bbox"], size, persons.context_scale)) for b in boxes]
                    embedded = np.asarray(encoder.encode_images(torso + context), dtype=np.float32)
                    embedded /= np.maximum(np.linalg.norm(embedded, axis=1, keepdims=True), 1e-12)
                    n = len(boxes)
                    torso_vectors, context_vectors = embedded[:n], embedded[n:]
                    person_vectors = context_vectors
                    garments = label_sets["garment"].score(torso_vectors, scale)
                    patterns = label_sets["pattern"].score(torso_vectors, scale)
                    colors = label_sets["color"].score(torso_vectors, scale)
                    actions = label_sets["action"].score(context_vectors, scale)
                    for i, box in enumerate(boxes):
                        entry["persons"].append({
                            "bbox": box["bbox"], "confidence": box["confidence"],
                            "garment": garments[i], "pattern": patterns[i], "action": actions[i],
                            "color": colors[i],
                            "torso_color": torso_color(torso[i])})
                    for crop in torso + context:
                        crop.close()
            except Exception as exc:
                results[photo.image_id] = {"status": "error", "error": f"Không tính được thuộc tính người: {exc}"}
                continue
            finally:
                if image is not None:
                    image.close()
            _atomic_npz(cache / f"{_key(photo)}.npz", entry=json.dumps(entry, ensure_ascii=False),
                        vectors=person_vectors.astype(np.float16))
            results[photo.image_id], vectors[photo.image_id] = entry, person_vectors
            if number % 50 == 0:
                self.progress(f"Thuộc tính người: {number}/{len(pending)}")
        return results, vectors

    def _action_matrix(self):
        """Action text embeddings, cached on disk so SigLIP loads only once."""
        persons = self.features.persons
        signature = persons.signature(self.features.people, self.config.signature)
        path = self.root / "cache" / "persons" / signature / "_action_labels.npz"
        labels = persons.label_sets()["action"]
        prompts = json.dumps(labels, sort_keys=True, ensure_ascii=False)
        if path.exists():
            try:
                with np.load(path, allow_pickle=False) as data:
                    if list(data["keys"]) == list(labels) and str(data["prompts"].item()) == prompts:
                        return list(labels), data["matrix"], float(data["scale"])
            except (OSError, ValueError, KeyError):
                pass
        encoder = self._get_encoder()
        label_set = LabelSet(labels, encoder.encode_text)
        scale = float(getattr(encoder, "logit_scale", 100.0))
        _atomic_npz(path, keys=np.asarray(label_set.keys), matrix=label_set.matrix, scale=scale,
                    prompts=np.asarray(prompts))
        return label_set.keys, label_set.matrix, scale

    def _debias_actions(self, photos, persons, person_vectors, people=None):
        """Re-rank actions by dividing each label's probability by its mean over
        all people in the dataset (zero-shot prior correction).

        Raw single-frame zero-shot scores favour generic labels ("walking")
        for almost everyone; dividing by the dataset prior surfaces the label
        that is unusually likely for THIS person (e.g. hands under the tap).
        The raw top-3 is kept as ``action_raw``.
        """
        rows = [(photo.image_id, i) for photo in photos
                for i in range(len(person_vectors.get(photo.image_id, [])))
                if persons[photo.image_id].get("status") == "ok"]
        if len(rows) < 20:
            return None
        keys, matrix, scale = self._action_matrix()
        people_size = {image_id: (people or {}).get(image_id, {}).get("image_size") for image_id, _ in rows}
        vi = {k: v.get("vi", k) for k, v in self.features.persons.label_sets()["action"].items()}
        vectors = np.stack([person_vectors[image_id][i] for image_id, i in rows]).astype(np.float32)
        logits = vectors @ np.asarray(matrix).T * scale
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        prior = probs.mean(axis=0)
        adjusted = probs / prior
        weight = self.features.persons.action_zone_weight
        if weight > 0:  # where in the kitchen the person stands (fixed camera)
            boxes = [persons[image_id]["persons"][i]["bbox"] for image_id, i in rows]
            sizes = [people_size.get(image_id) or (1280, 720) for image_id, _ in rows]
            adjusted = adjusted * np.exp(action_zone_logits(keys, boxes, sizes, self.features.persons.zones, weight))
        adjusted /= adjusted.sum(axis=1, keepdims=True)
        for (image_id, i), row, raw in zip(rows, adjusted, probs):
            person = persons[image_id]["persons"][i]
            raw_order = np.argsort(-raw)[:3]
            person["action_raw"] = [{"label": keys[j], "vi": vi.get(keys[j], keys[j]), "prob": round(float(raw[j]), 4)}
                                    for j in raw_order]
            # Pose labels (cúi người, nhìn vào camera) describe HOW, not WHAT:
            # they go to action_multi only and never replace the main action.
            main = np.asarray([k not in POSE_ACTIONS for k in keys])
            order = [j for j in np.argsort(-row) if main[j]][:3]
            person["action"] = [{"label": keys[j], "vi": vi.get(keys[j], keys[j]), "prob": round(float(row[j]), 4)}
                                for j in order]
            # Every label above the floor, so one person can be e.g. "standing" and "looking_at_camera".
            floor = self.features.persons.action_multi_min
            multi = [j for j in np.argsort(-row)[:4] if row[j] >= floor]
            person["action_multi"] = [{"label": keys[j], "vi": vi.get(keys[j], keys[j]), "prob": round(float(row[j]), 4)}
                                      for j in multi]
        return {key: round(float(value), 5) for key, value in zip(keys, prior)}

    # ---- colours ----------------------------------------------------------
    def _colors(self, photos, compute, rebuild):
        colors = self.features.colors
        if not colors.enabled:
            return {p.image_id: {"status": "disabled"} for p in photos}, {}
        cache = self.root / "cache" / "colors" / colors.signature
        results, vectors = {}, {}
        for number, photo in enumerate(photos, 1):
            self._check_stop()
            path = cache / f"{_key(photo)}.npz"
            if path.exists() and not rebuild:
                try:
                    with np.load(path, allow_pickle=False) as data:
                        results[photo.image_id] = json.loads(str(data["entry"].item()))
                        vectors[photo.image_id] = (data["hist"].copy(), data["layout"].copy())
                    continue
                except (OSError, ValueError, KeyError):
                    pass
            if photo.error:
                results[photo.image_id] = {"status": "error", "error": f"Ảnh lỗi: {photo.error}"}
                continue
            if not compute:
                results[photo.image_id] = {"status": "not_processed"}
                continue
            try:
                image = load_image(photo)
                try:
                    entry = {"status": "ok", "dominant": dominant_colors(image, colors),
                             "histogram_space": "hsv", "histogram_bins": list(colors.histogram_bins)}
                    hist, layout = color_histogram(image, colors), layout_descriptor(image, colors)
                finally:
                    image.close()
            except Exception as exc:
                results[photo.image_id] = {"status": "error", "error": f"Không tính được màu: {exc}"}
                continue
            _atomic_npz(path, entry=json.dumps(entry), hist=hist, layout=layout)
            results[photo.image_id], vectors[photo.image_id] = entry, (hist, layout)
            if number % 100 == 0:
                self.progress(f"Màu: {number}/{len(photos)}")
        return results, vectors

    # ---- location / clusters ---------------------------------------------
    def _location(self, catalog, photos, color_vectors, compute_clusters, previous):
        location = self.features.location
        if not location.enabled:
            return {p.image_id: {"status": "disabled"} for p in photos}, [], {}
        labels = load_labels(location.labels_path(PROJECT_ROOT))
        evidence = {p.image_id: location_evidence(p, location, labels) for p in photos}
        if not compute_clusters and previous:
            # Keep earlier cluster IDs for unchanged images; refresh evidence only.
            results = {}
            for photo in photos:
                old = (previous.get("images", {}).get(photo.image_id) or {})
                old_location = old.get("location") if old.get("fingerprint") == photo.fingerprint else None
                results[photo.image_id] = {**(old_location or {"status": "not_processed"}), **evidence[photo.image_id]}
            return results, previous.get("clusters", []), previous.get("params", {}).get("location", {})
        usable = [p.image_id for p in photos if p.image_id in color_vectors]
        signals, used = {}, {}
        if usable:
            signals["color"] = (np.stack([color_vectors[i][0] for i in usable]), location.color_threshold, intersection)
            signals["layout"] = (np.stack([color_vectors[i][1] for i in usable]), location.layout_threshold, layout_similarity)
            semantic = semantic_vectors(self.config, catalog)
            if semantic is not None and all(i in semantic for i in usable):
                matrix = np.stack([semantic[i] for i in usable]).astype(np.float32)
                matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
                signals["semantic"] = (matrix, location.semantic_threshold, cosine)
            used = {name: float(threshold) for name, (_, threshold, _) in signals.items()}
        assignments, clusters = cluster_images(usable, evidence, signals, location) if usable else ({}, [])
        results = {}
        for photo in photos:
            item = dict(evidence[photo.image_id])
            if photo.image_id in assignments:
                cluster = assignments[photo.image_id]
                kind = cluster.split("-")[0]
                item.update(status="ok", cluster_id=cluster, is_geographic=kind == "geo",
                            cluster_kind={"geo": "geographic_location", "loc": "labelled_location",
                                          "vis": "visual_scene_estimate"}[kind])
            else:
                item.update(status="not_processed", cluster_id=None,
                            reason="Chưa có đặc trưng màu/layout để phân cụm.")
            results[photo.image_id] = item
        params = {**location.params(), "signals_used": used,
                  "semantic_source": "index.npz (SigLIP 2, chỉ đọc)" if "semantic" in used else None,
                  "geographic_evidence": sorted({e["source"] for e in evidence.values()})}
        return results, clusters, params

    # ---- orchestration ----------------------------------------------------
    def run(self, tasks=None, rebuild=False):
        tasks = set(tasks or TASKS)
        unknown = tasks - set(TASKS)
        if unknown:
            raise ValueError(f"Tác vụ không hợp lệ: {sorted(unknown)}; chọn trong {list(TASKS)}")
        started = time.time()
        catalog = Catalog(self.config.data_root)
        photos = catalog.photos
        if not photos:
            raise ValueError(f"Không tìm thấy ảnh tại {self.config.data_root}")
        previous = _read_json(self.root / "features.json")
        self.progress(f"Đặc trưng cho {len(photos)} ảnh; tác vụ: {', '.join(sorted(tasks))}")
        people = self._people(photos, "people" in tasks, rebuild and "people" in tasks)
        persons, person_vectors = self._persons(photos, people, "persons" in tasks, rebuild and "persons" in tasks)
        action_prior = self._debias_actions(photos, persons, person_vectors, people)
        colors, color_vectors = self._colors(photos, "colors" in tasks, rebuild and "colors" in tasks)
        location, clusters, location_params = self._location(
            catalog, photos, color_vectors, "clusters" in tasks or "colors" in tasks, previous)
        build_id = uuid.uuid4().hex
        people_cfg = self.features.people
        document = {
            "version": 1, "build_id": build_id, "created_at": time.time(), "dataset": catalog.fingerprint,
            "params": {
                "people": {"enabled": people_cfg.enabled, "model": people_cfg.model,
                           "signature": people_cfg.signature,
                           "store_min_confidence": people_cfg.store_min_confidence,
                           "confidence_threshold": people_cfg.confidence_threshold},
                "colors": {"enabled": self.features.colors.enabled, "signature": self.features.colors.signature,
                           "num_colors": self.features.colors.num_colors,
                           "histogram_bins": list(self.features.colors.histogram_bins),
                           "layout_size": list(self.features.colors.layout_size)},
                "location": location_params,
                "persons": {"enabled": self.features.persons.enabled,
                            "action_prior": action_prior,
                            "action_scoring": "softmax / dataset prior (debiased)" if action_prior else "softmax",
                            "signature": self.features.persons.signature(people_cfg, self.config.signature),
                            "siglip_signature": self.config.signature,
                            "labels": {name: {k: v.get("vi", k) for k, v in labels.items()}
                                       for name, labels in self.features.persons.label_sets().items()}},
            },
            "clusters": clusters,
            "images": {p.image_id: {"fingerprint": p.fingerprint, "people": people[p.image_id],
                                    "colors": colors[p.image_id], "location": location[p.image_id],
                                    "persons": persons[p.image_id]}
                       for p in photos},
        }
        person_ids, person_index, person_rows = [], [], []
        for photo in photos:
            matrix = person_vectors.get(photo.image_id)
            if matrix is not None and len(matrix):
                person_ids.extend([photo.image_id] * len(matrix))
                person_index.extend(range(len(matrix)))
                person_rows.append(matrix)
        _atomic_npz(self.root / "persons.npz", build_id=build_id, siglip_signature=self.config.signature,
                    image_ids=np.asarray(person_ids, dtype=str), person_index=np.asarray(person_index, dtype=np.int32),
                    vectors=(np.concatenate(person_rows) if person_rows else np.zeros((0, 1), np.float32)).astype(np.float16))
        ids = [p.image_id for p in photos if p.image_id in color_vectors]
        bins = int(np.prod(self.features.colors.histogram_bins))
        cells = int(np.prod(self.features.colors.layout_size))
        _atomic_npz(self.root / "vectors.npz", build_id=build_id, image_ids=np.asarray(ids, dtype=str),
                    color_hist=np.stack([color_vectors[i][0] for i in ids]) if ids else np.zeros((0, bins), np.float32),
                    layout=np.stack([color_vectors[i][1] for i in ids]) if ids else np.zeros((0, cells), np.float32))
        _atomic_write(self.root / "features.json", json.dumps(document, ensure_ascii=False).encode("utf-8"))
        summary = summarize(document)
        summary["elapsed_s"] = round(time.time() - started, 1)
        return summary


def summarize(document):
    counts = {}
    for entry in document.get("images", {}).values():
        for name in ("people", "persons", "colors", "location"):
            status = (entry.get(name) or {}).get("status", "not_processed")
            counts.setdefault(name, {}).setdefault(status, 0)
            counts[name][status] += 1
    kinds = {}
    for cluster in document.get("clusters", []):
        kinds[cluster["kind"]] = kinds.get(cluster["kind"], 0) + 1
    return {"images": len(document.get("images", {})), "status_counts": counts,
            "clusters": len(document.get("clusters", [])), "cluster_kinds": kinds,
            "params": document.get("params", {}), "created_at": document.get("created_at")}
