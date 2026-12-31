from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .catalog import Catalog, image_regions, load_image
from .config import Config
from .encoder import SiglipEncoder
from .features.config import validate_weights
from .features.similarity import combine
from .features.store import FeatureStoreCache

logger = logging.getLogger(__name__)


class IndexNotReady(RuntimeError):
    pass


def normalize(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    if vectors.ndim != 2 or vectors.shape[1] == 0 or not np.isfinite(vectors).all():
        raise ValueError("Embedding phải là ma trận hữu hạn hai chiều.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("Encoder trả về vector rỗng (zero vector).")
    return np.ascontiguousarray(vectors / norms)


def atomic_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez(stream, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class VectorStore:
    def __init__(self, vectors, records, metadata):
        self.vectors = normalize(vectors)
        if len(self.vectors) != len(records):
            raise ValueError("Index vector/metadata length mismatch.")
        self.records = records
        self.metadata = metadata
        self.rows_by_id = {}
        for row, record in enumerate(records):
            self.rows_by_id.setdefault(record["image_id"], []).append(row)
        # Precompute grouping once; avoid sorting all region vectors per query.
        self.image_ids = sorted(self.rows_by_id)
        self.id_array = np.asarray(self.image_ids)
        self.full_rows = np.asarray([next(row for row in self.rows_by_id[key]
                                          if records[row]["label"] == "full") for key in self.image_ids])
        width = max(len(rows) for rows in self.rows_by_id.values())
        self.region_rows = np.empty((len(self.image_ids), width), dtype=np.intp)
        for index, key in enumerate(self.image_ids):
            rows = self.rows_by_id[key]
            self.region_rows[index] = rows + [int(self.full_rows[index])] * (width-len(rows))
        self.faiss = None

    def score_matrix(self, queries):
        queries = normalize(queries)
        if queries.shape[1] != self.vectors.shape[1]:
            raise ValueError("Query/index dimensions differ. Build lại index với đúng model.")
        return (self.vectors @ queries.T).T

    def scores(self, query):
        query = normalize(query)
        if query.shape != (1, self.vectors.shape[1]):
            raise ValueError("Query/index dimensions differ. Build lại index với đúng model.")
        return self.score_matrix(query)[0]


class ImageSearchService:
    def __init__(self, config: Config, encoder_factory=None):
        self.config = config
        self.catalog = Catalog(config.data_root)
        self._encoder_factory = encoder_factory or SiglipEncoder
        self._encoder = None
        self._encoder_lock = threading.Lock()
        self._text_cache = OrderedDict()
        self.model_error = ""
        self._state_lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="image-index")
        self._stop = threading.Event()
        self.store = None
        self.error = ""
        self.build = {"state": "idle", "processed": 0, "total": len(self.catalog.photos), "message": ""}
        # People/colour/location metadata: optional, read-only here. The
        # detector is never loaded by the server (CLI `features` builds it).
        self._reasoner = None
        self._reasoning_client_factory = None  # tests inject a fake LLM client
        self._features = FeatureStoreCache(config.index_root, config.feature_config.people)
        from .features.captions import CaptionStore
        self._captions = CaptionStore(config.index_root)
        self._load_index()

    def _load_index(self):
        path = self.config.index_root / "index.npz"
        if not path.exists():
            return
        try:
            with np.load(path, allow_pickle=False) as data:
                metadata = json.loads(str(data["metadata"].item()))
                if metadata.get("signature") != self.config.signature:
                    raise ValueError("Cấu hình embedding đã đổi. Hãy tạo lại index.")
                if metadata.get("dataset") != self.catalog.fingerprint:
                    raise ValueError("Dữ liệu đã thay đổi. Hãy cập nhật index.")
                records = json.loads(str(data["records"].item()))
                store = VectorStore(data["vectors"], records, metadata)
            if set(store.rows_by_id) != set(self.catalog.by_id):
                raise ValueError("Index không khớp danh sách ảnh. Hãy tạo lại index.")
            self.store = store
        except Exception as exc:
            self.error = f"Không đọc được index: {exc}"
            logger.warning(self.error)

    @property
    def index_ready(self):
        return self.store is not None and self.store.metadata.get("dataset") == self.catalog.fingerprint

    def status(self):
        with self._state_lock:
            return {
                "image_count": len(self.catalog.photos),
                "indexed_images": len(self.store.rows_by_id) if self.index_ready else 0,
                "index_ready": self.index_ready,
                "model_id": self.config.model_id,
                "device": str(self._encoder.device) if self._encoder is not None else self.config.device,
                "region_mode": self.config.region_mode,
                "batches": self.catalog.batches,
                "build": dict(self.build),
                "error": self.error or None,
                "catalog_errors": [{"image_id": p.image_id, "error": p.error}
                                   for p in self.catalog.photos if p.error],
                "search_engine": "numpy-exact",
                "model_ready": self._encoder is not None,
                "model_error": self.model_error or None,
                "features": self.features_status(brief=True),
            }

    def _get_encoder(self):
        if self._encoder is None:
            self._encoder = self._encoder_factory(self.config)
        return self._encoder

    def _encode_cached(self, encoder, text):
        key = text.strip()
        if key in self._text_cache:
            self._text_cache.move_to_end(key)
            return self._text_cache[key]
        value = (normalize(encoder.encode_text(key)), getattr(encoder, "last_query_truncated", False))
        self._text_cache[key] = value
        if len(self._text_cache) > 256:
            self._text_cache.popitem(last=False)
        return value

    def prepare(self):
        """Load and warm the model before accepting HTTP searches."""
        try:
            with self._encoder_lock:
                self._encode_cached(self._get_encoder(), "người trong bếp")
            self.model_error = ""
        except Exception as exc:
            self.model_error = str(exc)
            logger.warning("Model warmup failed: %s", type(exc).__name__)

    def start_build(self, rebuild=False):
        with self._state_lock:
            if self.build["state"] == "running":
                return self.status()
            self.error = ""
            self.build = {"state": "running", "processed": 0, "total": len(self.catalog.photos),
                          "message": "Đang kiểm tra dữ liệu và nạp model (lần đầu cần tải checkpoint)…"}
            self._executor.submit(self._build, rebuild)
            return self.status()

    def _progress(self, **values):
        with self._state_lock:
            self.build.update(values)

    def _build(self, rebuild):
        try:
            catalog = Catalog(self.config.data_root)
            with self._state_lock:
                self.catalog = catalog
                self.build["total"] = len(catalog.photos)
            if not catalog.photos:
                raise ValueError(f"Không tìm thấy ảnh tại {self.config.data_root}")
            damaged = [p.image_id for p in catalog.photos if p.error]
            if damaged:
                raise ValueError(f"Có {len(damaged)} ảnh lỗi, ví dụ: {', '.join(damaged[:3])}. Sửa ảnh trước khi tạo index.")
            cache_dir = self.config.index_root / "cache" / self.config.signature
            records, chunks = [], []
            for number, photo in enumerate(catalog.photos, start=1):
                if self._stop.is_set():
                    raise RuntimeError("Đã dừng tạo index. Cache đã tạo được giữ để tiếp tục lần sau.")
                key = hashlib.sha256(json.dumps(photo.fingerprint).encode()).hexdigest()
                cache_path = cache_dir / f"{key}.npz"
                vectors, regions = None, None
                if cache_path.exists() and not rebuild:
                    try:
                        with np.load(cache_path, allow_pickle=False) as data:
                            vectors = normalize(data["vectors"])
                            regions = json.loads(str(data["regions"].item()))
                            if len(vectors) != len(regions) or regions[0]["label"] != "full":
                                vectors = None
                    except Exception:
                        vectors = None
                if vectors is None:
                    image = load_image(photo)
                    views, regions = image_regions(image, self.config.region_mode)
                    with self._encoder_lock:
                        encoder = self._get_encoder()
                        vectors = normalize(encoder.encode_images(views))
                    if len(vectors) != len(regions):
                        raise ValueError("Encoder trả về sai số lượng vector cho vùng ảnh.")
                    atomic_npz(cache_path, vectors=vectors, regions=json.dumps(regions))
                chunks.append(vectors)
                records.extend({"image_id": photo.image_id, **region} for region in regions)
                self._progress(processed=number, message=f"{number}/{len(catalog.photos)} · {photo.image_id}")
            current = Catalog(self.config.data_root)
            if current.fingerprint != catalog.fingerprint:
                raise RuntimeError("Dữ liệu bị thay đổi trong lúc tạo index. Chạy lại để cập nhật.")
            metadata = {"signature": self.config.signature, "dataset": catalog.fingerprint,
                        "model_id": self.config.model_id, "revision": self.config.revision,
                        "region_mode": self.config.region_mode, "created_at": time.time()}
            store = VectorStore(np.concatenate(chunks), records, metadata)
            atomic_npz(self.config.index_root / "index.npz", vectors=store.vectors,
                       records=json.dumps(records, ensure_ascii=False), metadata=json.dumps(metadata))
            with self._state_lock:
                self.store = store
                self.error = ""
                self.build.update(state="complete", message=f"Đã tạo index cho {len(catalog.photos)} ảnh.")
        except Exception as exc:
            logger.exception("Image index build failed")
            with self._state_lock:
                self.error = str(exc)
                self.build.update(state="failed", message=str(exc))

    def validate_batches(self, batches):
        allowed = {b["name"] for b in self.catalog.batches}
        if set(batches) - allowed:
            raise ValueError("Batch không tồn tại: " + ", ".join(sorted(set(batches) - allowed)))

    def browse(self, batch="", offset=0, limit=60):
        if batch:
            self.validate_batches([batch])
        photos = [p for p in self.catalog.photos if not batch or p.batch == batch]
        return {"items": [p.public() for p in photos[offset:offset + limit]], "total": len(photos)}

    def _ready_store(self):
        with self._state_lock:
            if not self.index_ready:
                raise IndexNotReady("Chưa có index phù hợp. Tại dsreborn, chạy .\\backend\\run.ps1 -Mode index rồi khởi động lại backend.")
            return self.store, self.catalog

    def _person_branch(self, store, vector):
        """Person-crop scores aligned with store.image_ids, or None if unavailable."""
        persons = self.config.feature_config.persons
        if not persons.use_in_search:
            return None
        feature_store = self.feature_store()
        if feature_store is None:
            return None
        return feature_store.person_scores(normalize(vector), store.image_ids, self.config.signature)

    def _image_scores(self, store, vector, use_regions):
        """AND-combined image scores plus what to report as the matched region."""
        score_sets = store.score_matrix(vector)
        full = score_sets[:, store.full_rows]
        person = None
        if use_regions:
            regional = score_sets[:, store.region_rows]
            regional_best = regional.max(axis=2)
            branch = self._person_branch(store, vector)
            if branch is not None:
                person = branch
                # Person crops are extra regions: take the better of the two.
                regional_best = np.fmax(regional_best, branch[0])
            clause_scores = .6 * full + .4 * regional_best
            best = regional.mean(axis=0).argmax(axis=1)
            best_rows = store.region_rows[np.arange(len(best)), best]
            grid_mean = regional.max(axis=2).mean(axis=0)
        else:
            clause_scores, best_rows, grid_mean = full, store.full_rows, None
        image_scores = .5 * clause_scores.mean(axis=0) + .5 * clause_scores.min(axis=0)
        return image_scores, best_rows, person, grid_mean

    def _rank(self, store, catalog, vector, top_k, batches, use_regions, exclude_id=None, image_ids=None,
              variants=None, variant_weight=0.5, rerank=None):
        """Rank images. ``variants``: alternative phrasings (OR) blended in.

        ``rerank``: optional callable(image_scores) -> (scores, person) that
        re-scores all images (per-person matching); ``person`` gives the crop
        offset to report as matched region (-1 = none).

        ``vector`` rows are AND clauses of the user's query; each variant is
        one extra full-query rewrite whose score is averaged, then mixed with
        weight ``variant_weight``.
        """
        self.validate_batches(batches)
        image_scores, best_rows, person, grid_mean = self._image_scores(store, vector, use_regions)
        if variants is not None and len(variants):
            variant_scores = np.mean([self._image_scores(store, v, use_regions)[0] for v in variants], axis=0)
            image_scores = (1 - variant_weight) * image_scores + variant_weight * variant_scores
        picked = None
        if rerank is not None:
            image_scores, picked = rerank(image_scores)
        allowed = np.ones(len(store.image_ids), dtype=bool)
        if exclude_id is not None:
            allowed &= store.id_array != exclude_id
        if batches:
            allowed &= np.asarray([catalog.by_id[key].batch in batches for key in store.image_ids])
        if image_ids is not None:
            allowed &= np.asarray([key in image_ids for key in store.image_ids])
        positions = np.flatnonzero(allowed)
        positions = positions[np.argsort(-image_scores[positions], kind="stable")[:top_k]]
        results = []
        feature_store = self.feature_store() if person is not None or picked is not None else None
        for position in positions:
            photo = catalog.by_id[store.image_ids[position]]
            region = store.records[int(best_rows[position])]
            matched = {key: region[key] for key in ("label", "bbox")}
            people = (feature_store.persons(photo) or []) if picked is not None and picked[position] >= 0 else []
            if people and picked[position] < len(people):
                index = int(picked[position])
                matched = {"label": f"person_{index}", "bbox": [int(v) for v in people[index]["bbox"]]}
            elif person is not None and np.isfinite(person[0][:, position]).all() \
                    and person[0][:, position].mean() > grid_mean[position]:
                index = feature_store.best_person(photo.image_id, person[1])
                people = feature_store.persons(photo) or []
                if index is not None and index < len(people):
                    matched = {"label": f"person_{index}", "bbox": [int(v) for v in people[index]["bbox"]]}
            results.append({**photo.public(), "score": round(float(image_scores[position]), 6),
                            "matched_region": matched})
        return results, int(allowed.sum())

    def search(self, query, top_k=60, batches=None, use_regions=True, image_ids=None, sub_queries=None,
               reasoning=False, people_confidence=None):
        started = time.perf_counter()
        store, catalog = self._ready_store()
        self.validate_batches(batches or [])
        warnings, expansion, reasoning_ms = [], None, 0.0
        if reasoning:
            reasoning_started = time.perf_counter()
            expansion, warning = self.reasoner().expand(query, self.reasoning_labels())
            reasoning_ms = (time.perf_counter() - reasoning_started) * 1000
            if warning:
                warnings.append(warning)
        with self._encoder_lock:
            encoding_started = time.perf_counter()
            encoder = self._get_encoder()
            vectors, truncated = [], False
            for text in sub_queries or [query]:
                encoded, was_truncated = self._encode_cached(encoder, text)
                vectors.append(encoded)
                truncated = truncated or was_truncated
            vector = np.concatenate(vectors, axis=0)
            variants = [self._encode_cached(encoder, text)[0] for text in (expansion or {}).get("sub_queries", [])]
            plan = self._people_plan(query, expansion) if use_regions else None
            if plan is not None:
                plan["vectors"] = [self._encode_cached(encoder, m["text"])[0][0] for m in plan["units"]]
            encoding_ms = (time.perf_counter()-encoding_started)*1000
        rank_started = time.perf_counter()
        settings = self.config.reasoning_config
        hints = self._query_hints(query, expansion)
        person_rerank = self._people_rerank(store, plan, people_confidence) if plan is not None else None
        caption_rerank = self._caption_rerank(store, vector, person_rerank) if use_regions else None
        # Per-person re-ranking already scores attributes/count over ALL images;
        # the older top-pool attribute boost is only used without it.
        rerank = bool(hints) and self.feature_store() is not None and person_rerank is None
        pool = top_k if not rerank else min(len(store.image_ids), max(top_k * 5, 300))
        results, total = self._rank(store, catalog, vector, pool, batches or [], use_regions, image_ids=image_ids,
                                    variants=variants or None, variant_weight=settings.variant_weight,
                                    rerank=caption_rerank or person_rerank)
        if rerank:
            results = self._apply_hints(results, hints, people_confidence)[:top_k]
        if truncated:
            warnings.append("Mô tả vượt giới hạn token của model; hãy rút gọn để giữ đủ chi tiết.")
        response = {"results": self.enrich(results), "query": query, "total": total,
                    "elapsed_ms": round((time.perf_counter() - started) * 1000, 1), "warnings": warnings,
                    "sub_queries": sub_queries or [],
                    "timing": {"encode_ms": round(encoding_ms, 2), "reasoning_ms": round(reasoning_ms, 1),
                               "rank_ms": round((time.perf_counter()-rank_started)*1000, 2)}}
        if reasoning:
            response["reasoning"] = expansion
        if hints:
            response["attribute_hints"] = hints
        if caption_rerank is not None:
            for item in results:
                entry = self._captions.entry(item["image_id"])
                if entry:
                    item["vlm_people"] = entry.get("people", [])
        if person_rerank is not None:
            response["people_query"] = {"persons": [{"text": m["text"], "count": m["count"], "zones": m["zones"]}
                                                    for m in plan["mentions"]],
                                        "people_total": plan["total"], "exact": plan["exact"]}
        return response

    # ---- per-person re-ranking -----------------------------------------
    def _people_plan(self, query, expansion=None):
        """Who the query describes (see features/query_people.py), or None."""
        persons = self.config.feature_config.persons
        store = self.feature_store()
        if not (persons.person_rerank and persons.use_in_search) or store is None or store.person_table() is None:
            return None
        from .features.query_people import MANY, parse_people_query
        plan = parse_people_query(query, self.reasoning_labels())
        if plan["total"] is None and expansion:
            low, high = expansion.get("people_min"), expansion.get("people_max")
            if low is not None or high is not None:
                plan["total"] = low if low is not None else high
                plan["exact"] = low is not None and low == high
        units = []
        for mention in plan["mentions"]:
            if 0 < mention["count"] < MANY:
                units += [mention] * mention["count"]
        plan["units"] = units[:6]
        if not plan["units"]:
            return None  # no person described: the attribute/count hint path handles it
        if len(plan["units"]) == 1 and expansion:
            # One described person: the LLM's attribute hints are about them.
            merged = {key: list(dict.fromkeys((plan["units"][0]["attributes"].get(key) or [])
                                              + list(expansion.get(key) or [])))
                      for key in ("garments", "patterns", "actions", "colors")}
            plan["units"] = [{**plan["units"][0], "attributes": merged}]
        return plan

    def _caption_rerank(self, store, vector, person_rerank=None):
        """Add w*z(similarity between the query and the VLM phrases) on top of
        the other scores; images without captions get 0 (neutral)."""
        weight = self.config.feature_config.captions.search_weight
        if weight <= 0:
            return None
        sims = self._captions.image_scores(np.asarray(vector)[0], store.image_ids, self.config.signature)
        if sims is None or not np.isfinite(sims).any():
            return None
        valid = np.isfinite(sims)
        boost = np.zeros(len(sims), dtype=np.float32)
        boost[valid] = (sims[valid] - sims[valid].mean()) / (sims[valid].std() + 1e-6)

        def rerank(image_scores):
            if person_rerank is not None:
                scores, picked = person_rerank(image_scores)
            else:
                values = np.asarray(image_scores, dtype=np.float32)
                scores, picked = (values - values.mean()) / (values.std() + 1e-6), None
            return scores + weight * boost, picked
        return rerank

    def _people_counts(self, store, threshold):
        """People count per image (aligned with store.image_ids); cached."""
        feature_store = self.feature_store()
        key = (id(feature_store), id(store), threshold)
        if getattr(self, "_counts_key", None) != key:
            counts = [feature_store.people_count(self.catalog.by_id[i], threshold) for i in store.image_ids]
            self._counts = np.asarray([np.nan if c is None else c for c in counts], dtype=np.float32)
            self._counts_key = key
        return self._counts

    def _people_rerank(self, store, plan, people_confidence=None):
        """Callable for ``_rank``: z(semantic) + w*z(person matching) + w*count fit."""
        from .features.query_people import zone_membership
        persons = self.config.feature_config.persons
        feature_store = self.feature_store()
        table = feature_store.person_table()
        units = []
        for mention, vector in zip(plan["units"], plan["vectors"]):
            sims = feature_store.person_vectors @ np.asarray(vector, dtype=np.float32)
            score = (sims - sims.mean()) / (sims.std() + 1e-6)
            attributes = feature_store.person_attribute_scores(mention["attributes"])
            if attributes is not None:  # probability -> roughly z scale
                score = score + persons.rerank_attribute_weight * 3 * (attributes - 0.2)
            for zone in mention["zones"]:
                score = score + persons.rerank_zone_weight * 2 * (
                    zone_membership(zone, table["boxes"], zones=persons.zones) - 0.5)
            units.append(score)
        counts = None
        if plan["total"] is not None and persons.rerank_count_weight > 0:
            counts = self._people_counts(store, self.people_threshold(people_confidence))

        def zscore(values):
            return (values - values.mean()) / (values.std() + 1e-6)

        def rerank(image_scores):
            scores = zscore(np.asarray(image_scores, dtype=np.float32))
            picked = None
            if units and persons.rerank_weight > 0:
                matched, picked = feature_store.assign_persons(np.stack(units), store.image_ids)
                scores = scores + persons.rerank_weight * zscore(matched)
            if counts is not None:
                total = float(plan["total"])
                diff = np.abs(counts - total) if plan["exact"] else np.maximum(0, total - counts)
                fit = np.where(np.isnan(counts), 0.5, np.exp(-np.nan_to_num(diff)))
                scores = scores + persons.rerank_count_weight * fit
            return scores, picked
        return rerank

    # ---- LLM query reasoning ---------------------------------------------
    def reasoner(self):
        if self._reasoner is None:
            from .reasoning import QueryReasoner
            self._reasoner = QueryReasoner(self.config.reasoning_config, self.config.index_root,
                                           self._reasoning_client_factory)
        return self._reasoner

    def reasoning_labels(self):
        from src.color_retrieval.palette import COLOR_NAMES
        store = self.feature_store()
        labels = (store.params.get("persons", {}).get("labels") if store is not None else None) or {
            name: {key: value.get("vi", key) for key, value in items.items()}
            for name, items in self.config.feature_config.persons.label_sets().items()}
        return {"color": {name: name for name in COLOR_NAMES}, **labels}

    def _query_hints(self, query, expansion):
        """Merge attribute words parsed from the query with LLM hints (if any)."""
        hints = {"garments": [], "patterns": [], "actions": [], "colors": [],
                 "people_min": None, "people_max": None}
        if self.config.feature_config.persons.auto_query_attributes:
            from .features.query_parse import parse_person_attributes
            for key, values in parse_person_attributes(query, self.reasoning_labels()).items():
                hints[key] = list(values)
        for key in ("garments", "patterns", "actions", "colors"):
            for value in (expansion or {}).get(key) or []:
                if value not in hints[key]:
                    hints[key].append(value)
        for key in ("people_min", "people_max"):
            hints[key] = (expansion or {}).get(key)
        active = any(hints[k] for k in ("garments", "patterns", "actions", "colors")) or \
            hints["people_min"] is not None or hints["people_max"] is not None
        return hints if active else None

    def _apply_hints(self, results, hints, people_confidence=None):
        """Soft re-rank; never filters anything out.

        + reasoning.hint_boost when the people count fits the LLM hint;
        + persons.attribute_boost × match score (0..1) of the best person for
        the garment/pattern/colour/action words. That person becomes the
        reported matched region.
        """
        store = self.feature_store()
        if store is None:
            return results
        threshold = self.people_threshold(people_confidence)
        people_boost = self.config.reasoning_config.hint_boost
        attribute_boost = self.config.feature_config.persons.attribute_boost
        low, high = hints.get("people_min"), hints.get("people_max")
        wants_attributes = any(hints.get(k) for k in ("garments", "patterns", "actions", "colors"))
        for item in results:
            photo = self.catalog.by_id[item["image_id"]]
            satisfied, bonus = [], 0.0
            if low is not None or high is not None:
                count = store.people_count(photo, threshold)
                if count is not None and (low is None or count >= low) and (high is None or count <= high):
                    satisfied.append("people")
                    bonus += people_boost
            if wants_attributes:
                score, index = store.attribute_score(photo, hints["garments"], hints["patterns"],
                                                     hints["actions"], hints["colors"])
                if score:
                    bonus += attribute_boost * score
                    item["attribute_match"] = round(score, 4)
                    if score >= 0.25:
                        satisfied.append("person_attributes")
                        person = (store.persons(photo) or [])[index]
                        item["matched_region"] = {"label": f"person_{index}",
                                                  "bbox": [int(v) for v in person["bbox"]]}
            if satisfied or bonus:
                item["score"] = round(item["score"] + bonus, 6)
                item["reasoning_hints"] = satisfied
        results.sort(key=lambda item: (-item["score"], item["image_id"]))
        return results

    def similar(self, image_id, top_k=60, batches=None, use_regions=True, image_ids=None):
        started = time.perf_counter()
        if image_id not in self.catalog.by_id:
            raise KeyError(image_id)
        store, catalog = self._ready_store()
        row = next(row for row in store.rows_by_id[image_id] if store.records[row]["label"] == "full")
        results, total = self._rank(store, catalog, store.vectors[row], top_k,
                                    batches or [], use_regions, exclude_id=image_id, image_ids=image_ids)
        return {"results": self.enrich(results), "query": image_id, "total": total,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 1)}

    # ---- optional people / colour / location features -------------------
    def feature_store(self):
        return self._features.get()

    def features_status(self, brief=False):
        from .features.pipeline import summarize
        store = self.feature_store()
        if store is None:
            return {"available": False, "error": self._features.error or None,
                    "hint": "Chạy .\\backend\\run.ps1 -Mode features để tạo đặc trưng người/màu/cụm."}
        summary = summarize(store.document)
        summary.update(available=True, stale=store.document.get("dataset") != self.catalog.fingerprint,
                       confidence_threshold=self.config.feature_config.people.confidence_threshold)
        if brief:
            summary.pop("params", None)
        return summary

    def people_threshold(self, value=None):
        threshold = self.config.feature_config.people.confidence_threshold if value is None else float(value)
        if not 0 < threshold <= 1:
            raise ValueError("people_confidence phải trong khoảng (0, 1].")
        return threshold

    def feature_filter(self, people_min=None, people_max=None, people_confidence=None, cluster_ids=None,
                       garments=None, patterns=None, actions=None, garment_colors=None):
        """Allowed image IDs for feature filters, or None when no filter is set.

        Images whose people count / person attributes are not processed or
        failed never match (they are not treated as 0 people / no match).
        Garment, pattern, action and colour must hold for the SAME person.
        """
        person_filter = any([garments, patterns, actions, garment_colors])
        if people_min is None and people_max is None and not cluster_ids and not person_filter:
            return None, []
        if people_min is not None and people_max is not None and people_min > people_max:
            raise ValueError("people_min không được lớn hơn people_max.")
        store = self.feature_store()
        if store is None:
            raise ValueError("Chưa có dữ liệu đặc trưng. Chạy .\\backend\\run.ps1 -Mode features trước khi lọc theo số người/cụm.")
        threshold = self.people_threshold(people_confidence)
        clusters = set(cluster_ids or [])
        if clusters - set(store.clusters):
            raise ValueError("Cụm không tồn tại: " + ", ".join(sorted(clusters - set(store.clusters))))
        if person_filter:
            labels = self.reasoning_labels()
            for values, name in ((garments, "garment"), (patterns, "pattern"), (actions, "action"),
                                 (garment_colors, "color")):
                bad = set(values or []) - set(labels.get(name, {}))
                if bad:
                    raise ValueError(f"Nhãn {name} không tồn tại: {', '.join(sorted(bad))}. "
                                     f"Chọn trong: {', '.join(labels.get(name, {}))}")
        min_prob = self.config.feature_config.persons.min_label_prob
        allowed, unknown, unknown_persons = set(), 0, 0
        for photo in self.catalog.photos:
            if person_filter:
                match = store.match_persons(photo, garments or (), patterns or (), actions or (),
                                            garment_colors or (), min_prob)
                if match is None:
                    unknown_persons += 1
                    continue
                if not match:
                    continue
            if people_min is not None or people_max is not None:
                count = store.people_count(photo, threshold)
                if count is None:
                    unknown += 1
                    continue
                if (people_min is not None and count < people_min) or (people_max is not None and count > people_max):
                    continue
            if clusters and store.section(photo, "location").get("cluster_id") not in clusters:
                continue
            allowed.add(photo.image_id)
        warnings = [f"{unknown} ảnh chưa có/không có kết quả đếm người nên bị loại khỏi bộ lọc số người."] if unknown else []
        if unknown_persons:
            warnings.append(f"{unknown_persons} ảnh chưa có thuộc tính người nên bị loại khỏi bộ lọc áo/hành động.")
        return allowed, warnings

    def enrich(self, results, people_confidence=None):
        """Add a compact `features` summary to result items when available."""
        store = self.feature_store()
        if store is None:
            return results
        threshold = self.people_threshold(people_confidence)
        for item in results:
            photo = self.catalog.by_id.get(item["image_id"])
            if photo is not None:
                item["features"] = store.summary(photo, threshold)
        return results

    def image_features(self, image_id, people_confidence=None):
        photo = self.catalog.by_id.get(image_id)
        if photo is None:
            raise KeyError(image_id)
        store = self.feature_store()
        threshold = self.people_threshold(people_confidence)
        if store is None:
            return {"image_id": image_id, "available": False, "people": {"status": "not_processed"},
                    "colors": {"status": "not_processed"}, "location": {"status": "not_processed"}}
        people = store.section(photo, "people")
        location = store.section(photo, "location")
        histogram = store.histogram(image_id)
        return {"image_id": image_id, "available": True,
                "people": {**people, "confidence_threshold": threshold,
                           "count": store.people_count(photo, threshold),
                           "detections": store.people_detections(photo, threshold),
                           "raw_detection_count": len(people.get("detections", [])) if people.get("status") == "ok" else None},
                "colors": {**store.section(photo, "colors"),
                           "histogram": None if histogram is None else [round(float(v), 5) for v in histogram]},
                "location": location,
                "cluster": store.clusters.get(location.get("cluster_id"))}

    def clusters(self, sample=6):
        store = self.feature_store()
        if store is None:
            return {"available": False, "clusters": []}
        members = {}
        for photo in self.catalog.photos:
            cluster = store.section(photo, "location").get("cluster_id")
            if cluster:
                members.setdefault(cluster, []).append(photo.image_id)
        return {"available": True, "params": store.params.get("location", {}),
                "clusters": [{**info, "sample_image_ids": members.get(key, [])[:sample]}
                             for key, info in store.clusters.items()]}

    def similar_combined(self, image_id, top_k=60, batches=None, use_regions=True, image_ids=None,
                         weights=None, people_confidence=None):
        """Similar images ranked by a weighted mix of normalised components."""
        started = time.perf_counter()
        photo = self.catalog.by_id.get(image_id)
        if photo is None:
            raise KeyError(image_id)
        features = self.config.feature_config
        weights = validate_weights(weights) if weights else features.similarity.weights
        self.validate_batches(batches or [])
        catalog, semantic, warnings = self.catalog, None, []
        if self.index_ready:
            store, catalog = self._ready_store()
            row = next(r for r in store.rows_by_id[image_id] if store.records[r]["label"] == "full")
            ranked, _ = self._rank(store, catalog, store.vectors[row], len(store.image_ids), batches or [],
                                   use_regions, exclude_id=image_id, image_ids=image_ids)
            semantic = {item["image_id"]: item["score"] for item in ranked}
            candidates = list(semantic)
        else:
            warnings.append("Chưa có index SigLIP 2; bỏ qua thành phần semantic.")
            candidates = [p.image_id for p in catalog.photos if p.image_id != image_id
                          and (not batches or p.batch in batches) and (image_ids is None or p.image_id in image_ids)]
        feature_store = self.feature_store()
        if feature_store is None:
            warnings.append("Chưa có đặc trưng người/màu/cụm; chỉ dùng các thành phần sẵn có.")
        scored = combine(photo, candidates, semantic, feature_store, catalog, weights,
                         features.similarity.people_scale, self.people_threshold(people_confidence),
                         features.location.gps_radius_m)
        order = sorted((i for i, item in enumerate(scored) if item["score"] is not None),
                       key=lambda i: (-scored[i]["score"], candidates[i]))
        results = []
        for i in order[:top_k]:
            item = {**catalog.by_id[candidates[i]].public(), "score": round(float(scored[i]["score"]), 6),
                    "components": scored[i]["components"], "weights_used": scored[i]["weights_used"]}
            if semantic is not None:
                item["semantic_score"] = semantic[candidates[i]]
            results.append(item)
        return {"results": self.enrich(results, people_confidence), "query": image_id, "total": len(order),
                "weights": weights, "warnings": warnings,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 1)}

    def close(self):
        self._stop.set()
        self._executor.shutdown(wait=True, cancel_futures=True)
