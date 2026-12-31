"""Validated settings for the ``features`` section of images.json."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

PEOPLE_MODELS = {
    # torchvision COCO detectors: no extra pip package, CPU capable.
    "fasterrcnn_mobilenet_v3_large_fpn": "FasterRCNN_MobileNet_V3_Large_FPN_Weights",
    "fasterrcnn_mobilenet_v3_large_320_fpn": "FasterRCNN_MobileNet_V3_Large_320_FPN_Weights",
    "ssdlite320_mobilenet_v3_large": "SSDLite320_MobileNet_V3_Large_Weights",
    # More accurate in crowded scenes (COCO box mAP 46.7 vs 32.8), ~167 MB,
    # several times slower on CPU; GPU recommended but not required.
    "fasterrcnn_resnet50_fpn_v2": "FasterRCNN_ResNet50_FPN_V2_Weights",
}
COMPONENTS = ("semantic", "people", "color", "location")


def _build(cls, values, section):
    values = dict(values or {})
    unknown = set(values) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Khóa không hợp lệ trong features.{section}: {sorted(unknown)}")
    return cls(**values)


def _digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class PeopleConfig:
    enabled: bool = True
    model: str = "fasterrcnn_mobilenet_v3_large_fpn"
    device: str = "auto"
    batch_size: int = 4
    # Count threshold; may be changed without re-running the detector as long
    # as it stays >= store_min_confidence.
    confidence_threshold: float = 0.5
    store_min_confidence: float = 0.25
    max_detections: int = 100
    # Read-time cleanup (no detector re-run): duplicate suppression and
    # minimum box area as a fraction of the image.
    dedupe_containment: float = 0.85
    dedupe_iou: float = 0.35
    min_box_area_ratio: float = 0.0
    # Detector input size (shorter side). None = the model's default; larger
    # values help small/far people at extra CPU cost.
    min_size: int | None = None

    def __post_init__(self):
        if self.model not in PEOPLE_MODELS:
            raise ValueError(f"features.people.model phải là một trong {sorted(PEOPLE_MODELS)}")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("features.people.device phải là auto, cpu hoặc cuda")
        if not 1 <= self.batch_size <= 64:
            raise ValueError("features.people.batch_size phải trong khoảng 1..64")
        if not 0 < self.store_min_confidence <= self.confidence_threshold <= 1:
            raise ValueError("Cần 0 < store_min_confidence <= confidence_threshold <= 1")
        if not 1 <= self.max_detections <= 500:
            raise ValueError("features.people.max_detections phải trong khoảng 1..500")
        if not (0 < self.dedupe_containment <= 1 and 0 <= self.dedupe_iou <= 1 and 0 <= self.min_box_area_ratio < 0.5):
            raise ValueError("dedupe_containment ∈ (0,1], dedupe_iou ∈ [0,1], min_box_area_ratio ∈ [0,0.5)")
        if self.min_size is not None and not 256 <= self.min_size <= 2048:
            raise ValueError("features.people.min_size phải trong khoảng 256..2048 hoặc null")

    @property
    def signature(self):
        # The count threshold is applied at read time, so it is not part of it.
        payload = {"v": 1, "model": self.model, "floor": self.store_min_confidence,
                   "max": self.max_detections, "preprocess": "exif-rgb"}
        if self.min_size is not None:  # keep old caches valid when unset
            payload["min_size"] = self.min_size
        return _digest(payload)


@dataclass(frozen=True)
class ColorConfig:
    enabled: bool = True
    num_colors: int = 5
    sample_size: int = 96
    histogram_bins: tuple = (8, 3, 3)
    layout_size: tuple = (16, 12)
    kmeans_iterations: int = 12

    def __post_init__(self):
        object.__setattr__(self, "histogram_bins", tuple(int(v) for v in self.histogram_bins))
        object.__setattr__(self, "layout_size", tuple(int(v) for v in self.layout_size))
        if not 1 <= self.num_colors <= 16:
            raise ValueError("features.colors.num_colors phải trong khoảng 1..16")
        if not 16 <= self.sample_size <= 512:
            raise ValueError("features.colors.sample_size phải trong khoảng 16..512")
        if len(self.histogram_bins) != 3 or not all(1 <= v <= 32 for v in self.histogram_bins):
            raise ValueError("features.colors.histogram_bins cần 3 số (H, S, V) trong khoảng 1..32")
        if len(self.layout_size) != 2 or not all(4 <= v <= 64 for v in self.layout_size):
            raise ValueError("features.colors.layout_size cần 2 số trong khoảng 4..64")
        if not 1 <= self.kmeans_iterations <= 100:
            raise ValueError("features.colors.kmeans_iterations phải trong khoảng 1..100")

    @property
    def signature(self):
        return _digest({"v": 1, **asdict(self), "enabled": None})


@dataclass(frozen=True)
class LocationConfig:
    enabled: bool = True
    use_exif_gps: bool = True
    # Optional CSV/JSON mapping image_id or filename -> location label.
    labels_file: str | None = None
    # Batch* folders are capture batches, not places; enable only for datasets
    # whose folder names really are locations.
    folder_as_location: bool = False
    folder_depth: int = 1
    gps_radius_m: float = 150.0
    # All available visual signals must pass for two images to share a cluster.
    semantic_threshold: float = 0.92
    color_threshold: float = 0.70
    layout_threshold: float = 0.80
    refine_passes: int = 1

    def __post_init__(self):
        if self.folder_depth < 1:
            raise ValueError("features.location.folder_depth phải >= 1")
        if self.gps_radius_m <= 0:
            raise ValueError("features.location.gps_radius_m phải > 0")
        for name in ("semantic_threshold", "color_threshold", "layout_threshold"):
            if not -1 <= getattr(self, name) <= 1:
                raise ValueError(f"features.location.{name} phải trong khoảng -1..1")
        if not 0 <= self.refine_passes <= 10:
            raise ValueError("features.location.refine_passes phải trong khoảng 0..10")

    def labels_path(self, project_root: Path):
        if not self.labels_file:
            return None
        path = Path(self.labels_file)
        return path if path.is_absolute() else project_root / path

    def params(self):
        return {k: v for k, v in asdict(self).items() if k != "enabled"}


@dataclass(frozen=True)
class PersonsConfig:
    """Per-person garment/pattern/action via SigLIP 2 zero-shot on crops."""
    enabled: bool = True
    # null = built-in label sets in attributes.py; or {key: {"vi", "prompts"}}.
    garments: dict | None = None
    patterns: dict | None = None
    actions: dict | None = None
    context_scale: float = 1.6
    max_persons_per_image: int = 20
    # Person crops join the regional branch of text search (max over crops).
    use_in_search: bool = True
    # Filters match a person whose top-1 label has at least this probability.
    min_label_prob: float = 0.0
    # Read garment/colour/action words from the query itself ("áo sơ mi xanh
    # dương") and softly boost images where ONE person matches them.
    auto_query_attributes: bool = True
    attribute_boost: float = 0.03
    # Per-person re-ranking: every person described in the query ("một người
    # đàn ông áo xanh ..., một phụ nữ ở bồn rửa") is matched to a DIFFERENT
    # detected person (crop similarity + attributes + kitchen zone), and the
    # people count implied by the query is checked. Scores are z-normalised
    # per query and added with these weights; nothing is filtered out.
    person_rerank: bool = True
    rerank_weight: float = 1.0
    rerank_attribute_weight: float = 1.0
    rerank_zone_weight: float = 1.0
    rerank_count_weight: float = 1.0
    # Kitchen zones for the fixed camera: {name: [x1, x2, y1, y2]} on the
    # person's foot point (box centre x, box bottom y) in a 1280x720 frame.
    # null = built-in zones (sink, stove, sofa, bins) in query_people.py.
    zones: dict | None = None
    # Kitchen-zone prior for action labels (attributes.ACTION_ZONE_PRIORS),
    # applied when features are built; 0 disables. Rebuild: -Only persons
    # (re-uses the cached crops, takes seconds).
    action_zone_weight: float = 1.0
    # Keep every action label whose (zone-adjusted) probability reaches this
    # floor, as person["action_multi"]; matching uses them alongside the top-3.
    action_multi_min: float = 0.25

    def __post_init__(self):
        if not 0 < self.action_multi_min < 1:
            raise ValueError("features.persons.action_multi_min phải trong khoảng (0, 1)")
        for name in ("rerank_weight", "rerank_attribute_weight", "rerank_zone_weight", "rerank_count_weight",
                     "action_zone_weight"):
            if not 0 <= getattr(self, name) <= 10:
                raise ValueError(f"features.persons.{name} phải trong khoảng 0..10")
        if self.zones is not None and (not isinstance(self.zones, dict) or any(
                not isinstance(v, (list, tuple)) or len(v) != 4 for v in self.zones.values())):
            raise ValueError("features.persons.zones cần dạng {tên: [x1, x2, y1, y2]}")
        if not 1.0 <= self.context_scale <= 4.0:
            raise ValueError("features.persons.context_scale phải trong khoảng 1..4")
        if not 1 <= self.max_persons_per_image <= 100:
            raise ValueError("features.persons.max_persons_per_image phải trong khoảng 1..100")
        if not 0 <= self.min_label_prob < 1:
            raise ValueError("features.persons.min_label_prob phải trong khoảng [0, 1)")
        for name in ("garments", "patterns", "actions"):
            labels = getattr(self, name)
            if labels is not None and (not isinstance(labels, dict) or not labels or any(
                    not isinstance(v, dict) or not v.get("prompts") for v in labels.values())):
                raise ValueError(f"features.persons.{name} cần dạng {{key: {{vi, prompts: [...]}}}}")

    def label_sets(self):
        from .attributes import DEFAULT_ACTIONS, DEFAULT_COLORS, DEFAULT_GARMENTS, DEFAULT_PATTERNS
        return {"garment": self.garments or DEFAULT_GARMENTS, "pattern": self.patterns or DEFAULT_PATTERNS,
                "action": self.actions or DEFAULT_ACTIONS, "color": DEFAULT_COLORS}

    def signature(self, people, siglip_signature):
        from .attributes import LEGACY_ACTIONS
        # Crop cache key. Actions are re-scored from the cached context vectors
        # on every build, so their prompts are left out (the legacy set keeps
        # existing caches valid).
        labels = {**self.label_sets(), "action": LEGACY_ACTIONS}
        return _digest({"v": 2, "people": people.signature, "threshold": people.confidence_threshold,
                        "dedupe": [people.dedupe_containment, people.dedupe_iou, people.min_box_area_ratio],
                        "labels": labels, "context": self.context_scale,
                        "max": self.max_persons_per_image, "siglip": siglip_signature})


@dataclass(frozen=True)
class SimilarityConfig:
    weights: dict = field(default_factory=lambda: {"semantic": 1.0, "people": 0.2,
                                                   "color": 0.3, "location": 0.3})
    # |count difference| giving people similarity 1/(1+d/scale).
    people_scale: float = 1.0

    def __post_init__(self):
        object.__setattr__(self, "weights", validate_weights(self.weights))
        if self.people_scale <= 0:
            raise ValueError("features.similarity.people_scale phải > 0")


def validate_weights(weights):
    weights = dict(weights or {})
    unknown = set(weights) - set(COMPONENTS)
    if unknown:
        raise ValueError(f"Trọng số không hợp lệ: {sorted(unknown)}; dùng {list(COMPONENTS)}")
    clean = {}
    for key in COMPONENTS:
        value = float(weights.get(key, 0.0))
        if value < 0 or value != value:
            raise ValueError("Trọng số phải >= 0")
        clean[key] = value
    if sum(clean.values()) <= 0:
        raise ValueError("Cần ít nhất một trọng số > 0")
    return clean


@dataclass(frozen=True)
class CaptionsConfig:
    """Free-form person descriptions from a local VLM via Ollama (optional)."""
    model: str = "qwen2.5vl:3b"
    ollama_url: str = "http://127.0.0.1:11434"
    image_size: int = 640
    timeout_s: float = 600.0
    only_with_people: bool = True
    # Qwen2.5-VL 3B lists only 2-3 people in crowded frames and invents the
    # rest (checked 29/11/2026), so crowded images are skipped. null = all.
    max_people: int | None = 3
    # Ollama speed knobs (not part of the cache signature: same prompt/image).
    # num_ctx: smaller KV cache so more layers fit in 4 GB VRAM (image ~300
    # tokens + prompt + answer < 2048). num_gpu: layers to offload, null = Ollama decides.
    num_ctx: int | None = 2048
    num_gpu: int | None = None
    num_thread: int | None = None  # CPU threads for Ollama (null = Ollama decides)
    # Rebuild captions.json/npz every N new images (0 = only at the end; keeps
    # SigLIP/CUDA out of the GPU while the VLM runs).
    merge_every: int = 100
    # Search: weight of z(SigLIP text similarity query <-> VLM phrases); 0 disables.
    # 0.2: eval_kis 01/12/2026 (0 -> top5 26%, 0.1-0.2 -> 30%, 0.5 -> 22%).
    search_weight: float = 0.2

    def __post_init__(self):
        if not 224 <= self.image_size <= 2048:
            raise ValueError("features.captions.image_size phải trong khoảng 224..2048")
        if self.timeout_s <= 0:
            raise ValueError("features.captions.timeout_s phải > 0")
        if not 0 <= self.search_weight <= 10:
            raise ValueError("features.captions.search_weight phải trong khoảng 0..10")


@dataclass(frozen=True)
class FeatureConfig:
    people: PeopleConfig = field(default_factory=PeopleConfig)
    colors: ColorConfig = field(default_factory=ColorConfig)
    location: LocationConfig = field(default_factory=LocationConfig)
    similarity: SimilarityConfig = field(default_factory=SimilarityConfig)
    persons: PersonsConfig = field(default_factory=PersonsConfig)
    captions: CaptionsConfig = field(default_factory=CaptionsConfig)

    @classmethod
    def from_dict(cls, values):
        values = dict(values or {})
        unknown = set(values) - {"people", "colors", "location", "similarity", "persons", "captions"}
        if unknown:
            raise ValueError(f"Khóa không hợp lệ trong features: {sorted(unknown)}")
        return cls(people=_build(PeopleConfig, values.get("people"), "people"),
                   colors=_build(ColorConfig, values.get("colors"), "colors"),
                   location=_build(LocationConfig, values.get("location"), "location"),
                   similarity=_build(SimilarityConfig, values.get("similarity"), "similarity"),
                   persons=_build(PersonsConfig, values.get("persons"), "persons"),
                   captions=_build(CaptionsConfig, values.get("captions"), "captions"))
