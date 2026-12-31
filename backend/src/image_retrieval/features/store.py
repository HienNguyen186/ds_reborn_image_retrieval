"""Read side of the feature metadata in ``<index_root>/features``.

``features.json`` holds per-image people/colour/location/cluster entries and
the parameters used to build them; ``vectors.npz`` holds comparable colour
histograms and layout descriptors. Both are optional: every caller must
cope with a missing store or a missing entry (status ``not_processed``).
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

from .people import count_people, kept_detections

NOT_PROCESSED = {"status": "not_processed"}


def feature_root(index_root: Path) -> Path:
    return Path(index_root) / "features"


MIN_COLOR_PROB = 0.4  # SigLIP colour probability needed to count a colour without pixel agreement


def _family_probs(person, family):
    """label -> probability for one attribute family.

    Actions use every label kept in ``action_multi`` plus the stored top-3.
    """
    probs = {item["label"]: item["prob"] for item in person.get(family) or []}
    if family == "action":
        for item in person.get("action_multi") or []:
            probs[item["label"]] = max(probs.get(item["label"], 0.0), item["prob"])
    return probs


def _color_value(person, wanted, siglip_value):
    """Colour score: SigLIP probability. The pixel estimate only counts when it
    is also among SigLIP's top-3 colours, so a grey/black pixel reading alone
    cannot add a match."""
    shortlist = {item.get("label") for item in person.get("color") or []}  # SigLIP top-3
    pixel = person.get("torso_color", {}).get("name")
    if pixel in wanted and pixel in shortlist:
        return max(siglip_value, MIN_COLOR_PROB)
    return siglip_value


def _colour_matches(person, wanted):
    """SigLIP's top colour is a wanted one, or the colour clears MIN_COLOR_PROB
    (with pixel agreement, see _color_value)."""
    top = (person.get("color") or [{}])[0].get("label")
    if top in wanted:
        return True
    probs = _family_probs(person, "color")
    return any(_color_value(person, [c], probs.get(c, 0.0)) >= MIN_COLOR_PROB for c in wanted)


class FeatureStore:
    def __init__(self, document, vectors=None, people_rules=None, persons=None):
        self.people_rules = people_rules
        # Person crop embeddings (SigLIP 2) grouped per image for text search.
        self.person_signature, self.person_vectors, self.person_slices = None, None, {}
        if persons is not None and len(persons["image_ids"]):
            self.person_signature = str(persons["siglip_signature"].item())
            self.person_vectors = np.asarray(persons["vectors"], dtype=np.float32)
            ids = [str(v) for v in persons["image_ids"]]
            start = 0
            for row in range(1, len(ids) + 1):
                if row == len(ids) or ids[row] != ids[start]:
                    self.person_slices[ids[start]] = (start, row)
                    start = row
        self.document = document
        self.images = document.get("images", {})
        self.params = document.get("params", {})
        self.clusters = {item["cluster_id"]: item for item in document.get("clusters", [])}
        self.vector_ids, self.histograms, self.layouts = [], None, None
        if vectors is not None:
            self.vector_ids = [str(v) for v in vectors["image_ids"]]
            self.histograms = np.asarray(vectors["color_hist"], dtype=np.float32)
            self.layouts = np.asarray(vectors["layout"], dtype=np.float32)
        self.vector_rows = {image_id: row for row, image_id in enumerate(self.vector_ids)}

    @classmethod
    def load(cls, index_root: Path, people_rules=None):
        root = feature_root(index_root)
        path = root / "features.json"
        if not path.is_file():
            return None
        document = json.loads(path.read_text(encoding="utf-8"))
        vectors = None
        vector_path = root / "vectors.npz"
        if vector_path.is_file():
            with np.load(vector_path, allow_pickle=False) as data:
                if str(data["build_id"].item()) == document.get("build_id"):
                    vectors = {key: data[key] for key in ("image_ids", "color_hist", "layout")}
        persons = None
        persons_path = root / "persons.npz"
        if persons_path.is_file():
            with np.load(persons_path, allow_pickle=False) as data:
                if str(data["build_id"].item()) == document.get("build_id"):
                    persons = {key: data[key] for key in ("image_ids", "vectors", "siglip_signature")}
        return cls(document, vectors, people_rules, persons)

    def entry(self, photo):
        """Feature entry for a catalog photo; stale entries count as not processed."""
        item = self.images.get(photo.image_id)
        if not item or item.get("fingerprint") != photo.fingerprint:
            return None
        return item

    def section(self, photo, name):
        item = self.entry(photo)
        return (item or {}).get(name) or dict(NOT_PROCESSED)

    def people_count(self, photo, threshold):
        return count_people(self.section(photo, "people"), threshold, self.people_rules)

    def people_detections(self, photo, threshold):
        return kept_detections(self.section(photo, "people"), threshold, self.people_rules)

    def histogram(self, image_id):
        row = self.vector_rows.get(image_id)
        return None if row is None or self.histograms is None else self.histograms[row]

    def persons(self, photo):
        section = self.section(photo, "persons")
        return section.get("persons") if section.get("status") == "ok" else None

    def person_scores(self, queries, image_ids, signature):
        """(clauses, images) max cosine over each image's person crops; NaN if none.

        Only used when the crops were embedded with the same SigLIP config.
        """
        if self.person_vectors is None or self.person_signature != signature:
            return None
        queries = np.asarray(queries, dtype=np.float32)
        if queries.shape[1] != self.person_vectors.shape[1]:
            return None
        sims = queries @ self.person_vectors.T
        result = np.full((len(queries), len(image_ids)), np.nan, dtype=np.float32)
        for column, image_id in enumerate(image_ids):
            span = self.person_slices.get(image_id)
            if span:
                result[:, column] = sims[:, span[0]:span[1]].max(axis=1)
        return result, sims

    def best_person(self, image_id, sims):
        span = self.person_slices.get(image_id)
        if not span:
            return None
        return int(np.asarray(sims)[:, span[0]:span[1]].mean(axis=0).argmax())

    def match_persons(self, photo, garments=(), patterns=(), actions=(), colors=(), min_prob=0.0):
        """True when ONE person satisfies every given attribute; None if unknown."""
        people = self.persons(photo)
        if people is None:
            return None

        def top(person, name, allowed):
            if not allowed:
                return True
            best = person[name][0]
            return best["label"] in allowed and best["prob"] >= min_prob

        for person in people:
            if (top(person, "garment", garments) and top(person, "pattern", patterns)
                    and top(person, "action", actions)
                    and (not colors or _colour_matches(person, colors))):
                return True
        return False

    def attribute_score(self, photo, garments=(), patterns=(), actions=(), colors=()):
        """(score in [0, 1], person index) of the person best matching the hints.

        Per family the person's probability for any requested label (OR) is
        taken from its stored top-3; families multiply (same person must fit
        all). Colour also accepts the pixel estimate. None when unknown.
        """
        people = self.persons(photo)
        if people is None:
            return None, None
        best, best_index = 0.0, None
        for index, person in enumerate(people):
            score = 1.0
            for family, wanted in (("garment", garments), ("pattern", patterns), ("action", actions),
                                   ("color", colors)):
                if not wanted:
                    continue
                probs = _family_probs(person, family)
                value = max((probs.get(key, 0.0) for key in wanted), default=0.0)
                if family == "color":
                    value = _color_value(person, wanted, value)
                score *= value
            if score > best:
                best, best_index = score, index
        return best, best_index

    # ---- per-person re-ranking (rows aligned with person_vectors) ---------
    def person_table(self):
        """Lazy per-crop arrays: boxes and label probabilities per crop row.

        Rows follow ``persons.npz``/``person_slices``; None when the crops
        and the stored person attributes do not line up.
        """
        if self.person_vectors is None:
            return None
        if hasattr(self, "_person_table"):
            return self._person_table
        rows = len(self.person_vectors)
        boxes = np.zeros((rows, 4), dtype=np.float32)
        sizes = np.tile(np.asarray([[1280, 720]], dtype=np.float32), (rows, 1))
        probs = {name: [dict() for _ in range(rows)] for name in ("garment", "pattern", "action", "color")}
        torso = [""] * rows
        table_color = [None] * rows
        for image_id, (start, end) in self.person_slices.items():
            entry = self.images.get(image_id, {}).get("persons", {})
            people = entry.get("persons") if entry.get("status") == "ok" else None
            if people is None or len(people) != end - start:
                self._person_table = None
                return None
            size = self.images.get(image_id, {}).get("people", {}).get("image_size")
            for offset, person in enumerate(people):
                row = start + offset
                boxes[row] = person["bbox"]
                if size:
                    sizes[row] = size
                for name in probs:
                    probs[name][row] = _family_probs(person, name)
                torso[row] = person.get("torso_color", {}).get("name", "")
                table_color[row] = person
        # Boxes rescaled to the 1280x720 frame the kitchen zones refer to.
        boxes = boxes * np.tile(np.asarray([1280, 720], dtype=np.float32) / sizes, (1, 2))
        self._person_table = {"boxes": boxes, "probs": probs, "torso": torso, "color": table_color}
        return self._person_table

    def person_attribute_scores(self, attributes):
        """(crops,) probability that each crop fits ALL given attribute families
        (labels inside a family are OR-ed). None if no attribute is given."""
        table = self.person_table()
        if table is None or not any(attributes.get(k) for k in ("garments", "patterns", "actions", "colors")):
            return None
        score = np.ones(len(self.person_vectors), dtype=np.float32)
        for family, key in (("garment", "garments"), ("pattern", "patterns"), ("action", "actions"),
                            ("color", "colors")):
            wanted = attributes.get(key) or []
            if not wanted:
                continue
            values = np.asarray([max(p.get(w, 0.0) for w in wanted) for p in table["probs"][family]],
                                dtype=np.float32)
            if family == "color":  # SigLIP probability; pixel only as agreement (see _color_value)
                values = np.asarray([_color_value(p or {}, wanted, v) for p, v in zip(table["color"], values)],
                                    dtype=np.float32)
            score *= values
        return score

    def assign_persons(self, units, image_ids, missing=-3.0):
        """Match each unit (row of ``units`` = one described person, scores
        over all crops) to a DIFFERENT person of every image, greedily.

        Returns (per-image mean over units, crop offset used by unit 0 or -1).
        A unit left without a person (fewer people than described) scores
        ``missing``; images without person data score ``missing`` too.
        """
        units = np.asarray(units, dtype=np.float32)
        scores = np.full(len(image_ids), missing, dtype=np.float32)
        first = np.full(len(image_ids), -1, dtype=np.int64)
        for column, image_id in enumerate(image_ids):
            span = self.person_slices.get(image_id)
            if not span:
                continue
            block = units[:, span[0]:span[1]].copy()
            used = min(block.shape)
            total = 0.0
            for _ in range(used):
                unit, person = np.unravel_index(int(block.argmax()), block.shape)
                total += float(block[unit, person])
                if unit == 0:
                    first[column] = person
                block[unit, :] = -np.inf
                block[:, person] = -np.inf
            scores[column] = (total + missing * (len(units) - used)) / len(units)
        return scores, first

    def summary(self, photo, threshold):
        """Compact per-result summary; values are None when unavailable."""
        people = self.section(photo, "people")
        colors = self.section(photo, "colors")
        location = self.section(photo, "location")
        return {"people_count": count_people(people, threshold, self.people_rules), "people_status": people.get("status"),
                "dominant_colors": [{k: c[k] for k in ("hex", "ratio", "name")} for c in colors.get("dominant", [])[:3]],
                "scene_cluster": location.get("cluster_id"),
                "location_source": location.get("source"),
                "persons": [{"bbox": p["bbox"], "garment": p["garment"][0]["vi"], "pattern": p["pattern"][0]["vi"],
                             "action": p["action"][0]["vi"], "action_prob": p["action"][0]["prob"],
                             "color": (p.get("color") or [{"label": p["torso_color"]["name"]}])[0]["label"],
                             "torso_color": p["torso_color"]["name"]}
                            for p in (self.persons(photo) or [])]}


class FeatureStoreCache:
    """Reload the store when features.json changes on disk (e.g. CLI rebuild)."""

    def __init__(self, index_root: Path, people_rules=None):
        self.people_rules = people_rules
        self.path = feature_root(index_root) / "features.json"
        self.index_root = index_root
        self.lock = threading.Lock()
        self.stamp = None
        self.store = None
        self.error = ""

    def get(self):
        with self.lock:
            try:
                stat = self.path.stat()
                stamp = (stat.st_mtime_ns, stat.st_size)
            except OSError:
                self.stamp, self.store = None, None
                return None
            if stamp != self.stamp:
                try:
                    self.store = FeatureStore.load(self.index_root, self.people_rules)
                    self.error = ""
                except (OSError, ValueError, KeyError) as exc:
                    self.store, self.error = None, f"Không đọc được features.json: {exc}"
                self.stamp = stamp
            return self.store
