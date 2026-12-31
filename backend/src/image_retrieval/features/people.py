"""Lazy, CPU-capable person detector built on torchvision COCO weights.

Weights are downloaded once into ``<cache_root>/torch/hub/checkpoints``
(about 74 MB for the default Faster R-CNN MobileNetV3, 13 MB for SSDLite).
The detector is created only when an image actually needs detection.
"""
from __future__ import annotations

import os
from pathlib import Path

from .config import PEOPLE_MODELS, PeopleConfig

PERSON_LABEL = "person"


class TorchvisionPersonDetector:
    def __init__(self, config: PeopleConfig, cache_root: Path, local_files_only: bool = False):
        import torch
        import torchvision.models.detection as detection

        self.torch = torch
        if config.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA không khả dụng cho detector. Đặt features.people.device='cpu'.")
        self.device = "cuda" if config.device != "cpu" and torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            torch.set_num_threads(min(8, os.cpu_count() or 1))
        weights = getattr(detection, PEOPLE_MODELS[config.model]).COCO_V1
        hub_dir = Path(cache_root) / "torch"
        hub_dir.mkdir(parents=True, exist_ok=True)
        torch.hub.set_dir(str(hub_dir))
        checkpoint = hub_dir / "hub" / "checkpoints" / Path(weights.url).name
        if local_files_only and not checkpoint.exists():
            raise RuntimeError(f"Thiếu weights detector {checkpoint}. Tắt local_files_only để tải "
                               f"({weights.meta.get('_file_size', '?')} MB) hoặc chép file vào đó.")
        builder = getattr(detection, config.model)
        if config.model.startswith("ssdlite"):
            limits = dict(score_thresh=config.store_min_confidence, detections_per_img=config.max_detections)
        else:
            limits = dict(box_score_thresh=config.store_min_confidence,
                          box_detections_per_img=config.max_detections)
            if config.min_size is not None:
                limits.update(min_size=config.min_size, max_size=max(1333, int(config.min_size * 1.8)))
        self.model = builder(weights=weights, weights_backbone=None, **limits).to(self.device).eval()
        self.person_index = weights.meta["categories"].index(PERSON_LABEL)
        self.floor = config.store_min_confidence
        self.batch_size = config.batch_size
        self.name = f"torchvision/{config.model}/COCO_V1"
        from torchvision.transforms.functional import pil_to_tensor
        self._to_tensor = pil_to_tensor

    def detect(self, images):
        """Return, per image, a list of {bbox: [x1,y1,x2,y2], confidence} in pixels."""
        results, offset = [], 0
        with self.torch.inference_mode():
            while offset < len(images):
                size = min(self.batch_size, len(images) - offset)
                try:
                    batch = [self._to_tensor(image).to(self.device, dtype=self.torch.float32) / 255
                             for image in images[offset:offset + size]]
                    outputs = self.model(batch)
                except self.torch.cuda.OutOfMemoryError:
                    if size == 1:
                        raise
                    self.batch_size = max(1, size // 2)
                    self.torch.cuda.empty_cache()
                    continue
                for output in outputs:
                    keep = (output["labels"] == self.person_index) & (output["scores"] >= self.floor)
                    boxes = output["boxes"][keep].cpu().tolist()
                    scores = output["scores"][keep].cpu().tolist()
                    results.append([{"bbox": [round(v, 1) for v in box], "confidence": round(score, 4)}
                                    for box, score in sorted(zip(boxes, scores), key=lambda x: -x[1])])
                offset += size
        return results


def _iou_and_containment(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter), inter / min(area_a, area_b)


def kept_detections(entry, threshold, rules=None):
    """Detections counted as distinct people, or None when not processed/failed.

    ``rules`` (PeopleConfig-like) adds read-time cleanup that needs no detector
    re-run: drop tiny boxes and suppress a box mostly inside a higher-scoring
    one (typical "head+torso" duplicate of the same person). A person standing
    behind another keeps its box because its IoU with the front box is low.
    """
    if not entry or entry.get("status") != "ok":
        return None
    floor = entry.get("store_min_confidence", 0)
    if threshold < floor:
        raise ValueError(f"Ngưỡng {threshold} thấp hơn ngưỡng đã lưu {floor}; chạy lại features với "
                         "store_min_confidence nhỏ hơn.")
    items = sorted((d for d in entry.get("detections", []) if d["confidence"] >= threshold),
                   key=lambda d: -d["confidence"])
    if rules is None:
        return items
    width, height = entry.get("image_size") or (0, 0)
    min_area = rules.min_box_area_ratio * width * height
    kept = []
    for item in items:
        box = item["bbox"]
        if min_area and (box[2] - box[0]) * (box[3] - box[1]) < min_area:
            continue
        duplicate = False
        for other in kept:
            iou, containment = _iou_and_containment(box, other["bbox"])
            if containment >= rules.dedupe_containment and iou >= rules.dedupe_iou:
                duplicate = True
                break
        if not duplicate:
            kept.append(item)
    return kept


def count_people(entry, threshold, rules=None):
    """Number of distinct people at ``threshold``; None when not processed/failed."""
    kept = kept_detections(entry, threshold, rules)
    return None if kept is None else len(kept)
