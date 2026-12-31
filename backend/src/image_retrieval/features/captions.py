"""Free-form person descriptions from a local VLM (Qwen2.5-VL via Ollama).

Optional, slow (~5-20 s per image on the dev GPU), so it is a separate task:

    python -m src.image_retrieval.cli captions [--limit N]

For every image that has people (``features.json``), the VLM lists each
visible person: where they are, what they wear, what they are doing, in short
English phrases. Results are cached per image under
``<index_root>/features/captions/<signature>/`` (stop/resume any time) and
merged into ``captions.json``; the phrases are then embedded with the SigLIP
2 text tower into ``captions.npz`` so search can compare them with the query.

The VLM only describes actions in free text. People count and colours keep
coming from the detector / SigLIP (see CLAUDE.md); nothing is filtered out by
captions, they only add a soft score.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from .store import feature_root

PROMPT = ("This is a frame from a fixed camera in a home kitchen. Look carefully and list ONLY the people "
          "you can actually see (it may be one person, or several). For each person give: where in the room "
          "they are, the colour and type of their top, and what they are doing, as a short English verb "
          "phrase. Do not guess people who are not visible. Describe each person once, at most 10 people. "
          "Answer only JSON.")
MAX_PEOPLE = 10
SCHEMA = {"type": "object", "properties": {"people": {"type": "array", "maxItems": MAX_PEOPLE, "items": {
    "type": "object", "properties": {"where": {"type": "string"}, "clothing": {"type": "string"},
                                     "action": {"type": "string"}},
    "required": ["where", "clothing", "action"]}}}, "required": ["people"]}


def captions_root(index_root: Path) -> Path:
    return feature_root(index_root) / "captions"


def signature(cfg) -> str:
    payload = {"v": 1, "model": cfg.model, "size": cfg.image_size, "prompt": PROMPT}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def phrases(entry):
    """One text per described person: 'a person <action>, <where>, wearing <clothing>'."""
    out = []
    for person in (entry or {}).get("people") or []:
        action = str(person.get("action", "")).strip()
        if not action:
            continue
        where = str(person.get("where", "")).strip()
        clothing = str(person.get("clothing", "")).strip()
        text = f"a person {action}"
        if where:
            text += f", {where}"
        if clothing:
            text += f", wearing {clothing}"
        out.append(text[:200])
    return out


def _atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _parse(text):
    """JSON from the VLM; if the answer was cut off, keep the complete people."""
    try:
        return json.loads(text)
    except ValueError:
        pass
    people, decoder = [], json.JSONDecoder()
    start = text.find("[")
    position = start + 1 if start >= 0 else len(text)
    while len(people) < MAX_PEOPLE:
        position = text.find("{", position)
        if position < 0:
            break
        try:
            item, end = decoder.raw_decode(text, position)
        except ValueError:
            break
        if isinstance(item, dict):
            people.append(item)
        position = end
    if not people:
        raise ValueError("VLM không trả JSON hợp lệ")
    return {"people": people}


def _ask(cfg, image):
    import requests

    image = image.convert("RGB")
    image.thumbnail((cfg.image_size, cfg.image_size))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=88)
    options = {"temperature": 0, "num_predict": 700, "repeat_penalty": 1.15}
    if cfg.num_ctx:
        options["num_ctx"] = cfg.num_ctx
    if cfg.num_gpu is not None:
        options["num_gpu"] = cfg.num_gpu
    if cfg.num_thread:
        options["num_thread"] = cfg.num_thread
    response = requests.post(cfg.ollama_url.rstrip("/") + "/api/chat", timeout=cfg.timeout_s, json={
        "model": cfg.model, "stream": False, "format": SCHEMA, "options": options,
        "messages": [{"role": "user", "content": PROMPT,
                      "images": [base64.b64encode(buffer.getvalue()).decode()]}]})
    if response.status_code != 200:
        raise RuntimeError(f"Ollama HTTP {response.status_code}: {response.text[:300]}")
    data = _parse(response.json()["message"]["content"])
    people, seen = [], set()
    for p in data.get("people") or []:
        if not isinstance(p, dict):
            continue
        key = tuple(str(p.get(k, "")).strip().lower() for k in ("where", "clothing", "action"))
        if key in seen:  # the model sometimes repeats the same person
            continue
        seen.add(key)
        people.append(p)
    people = people[:MAX_PEOPLE]
    return {"people": [{k: str(p.get(k, ""))[:120] for k in ("where", "clothing", "action")} for p in people]}


def build_captions(config, limit=None, progress=print, encoder_factory=None, stop=None, final_merge=True):
    """Caption images with people; resumable. Returns a summary dict."""
    from ..catalog import Catalog, load_image
    from .store import FeatureStore

    cfg = config.feature_config.captions
    root = captions_root(config.index_root)
    sig = signature(cfg)
    cache = root / sig
    catalog = Catalog(config.data_root)
    store = FeatureStore.load(config.index_root, config.feature_config.people)
    threshold = config.feature_config.people.confidence_threshold
    photos = []
    for photo in catalog.photos:
        if cfg.only_with_people and store is not None:
            count = store.people_count(photo, threshold)
            if not count or (cfg.max_people is not None and count > cfg.max_people):
                continue
        photos.append(photo)
    key = lambda p: hashlib.sha256(p.image_id.encode()).hexdigest()[:24]  # noqa: E731
    pending = [p for p in photos if not (cache / f"{key(p)}.json").exists()]
    if limit is not None:
        pending = pending[:limit]
    progress(f"Mô tả VLM ({cfg.model}): {len(photos)} ảnh có 1–{cfg.max_people or 'n'} người, "
             f"còn {len(pending)} ảnh chưa làm.")
    encoder_holder = []

    def shared_encoder(cfg_):
        if not encoder_holder:
            if encoder_factory is None:
                from ..encoder import SiglipEncoder
                encoder_holder.append(SiglipEncoder(cfg_))
            else:
                encoder_holder.append(encoder_factory(cfg_))
        return encoder_holder[0]

    started, done, errors = time.time(), 0, 0
    for number, photo in enumerate(pending, 1):
        if stop is not None and stop.is_set():
            break
        if not _claim(cache, key(photo)):  # done or being done by another worker
            continue
        try:
            image = load_image(photo)
            try:
                entry = {"status": "ok", **_ask(cfg, image)}
            finally:
                image.close()
        except Exception as exc:  # keep going; mark the image, do not cache it
            errors += 1
            (cache / f"{key(photo)}.claim").unlink(missing_ok=True)
            progress(f"Lỗi {photo.image_id}: {exc}")
            continue
        entry["image_id"] = photo.image_id
        _atomic_write(cache / f"{key(photo)}.json", json.dumps(entry, ensure_ascii=False).encode("utf-8"))
        (cache / f"{key(photo)}.claim").unlink(missing_ok=True)
        done += 1
        if number % 10 == 0 or number == len(pending):
            rate = (time.time() - started) / max(1, done)
            progress(f"Mô tả VLM: {number}/{len(pending)} ({rate:.1f} s/ảnh, còn ~{rate * (len(pending) - number) / 3600:.1f} giờ)")
        if cfg.merge_every and number % cfg.merge_every == 0:
            merge(config, shared_encoder, progress)
            # Free SigLIP before the next VLM call: on a 4 GB GPU it would push
            # half of the VLM onto the CPU (10x slower, read timeouts).
            encoder_holder.clear()
            _release_gpu()
    summary = merge(config, shared_encoder, progress) if final_merge else {}
    summary.update(new=done, errors=errors, elapsed_s=round(time.time() - started, 1))
    return summary


CLAIM_TTL_S = 900


def _claim(cache: Path, name: str) -> bool:
    """Let several workers (e.g. GPU + CPU Ollama) share one cache without
    doing the same image twice. A claim older than CLAIM_TTL_S is stale
    (crashed worker) and is taken over."""
    if (cache / f"{name}.json").exists():
        return False
    cache.mkdir(parents=True, exist_ok=True)
    claim = cache / f"{name}.claim"
    try:
        with open(claim, "x"):
            return True
    except FileExistsError:
        try:
            if time.time() - claim.stat().st_mtime > CLAIM_TTL_S:
                claim.touch()
                return True
        except OSError:
            pass
        return False


def _release_gpu():
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def merge(config, encoder_factory=None, progress=print):
    """captions.json (all cached entries) + captions.npz (SigLIP text vectors)."""
    cfg = config.feature_config.captions
    root = captions_root(config.index_root)
    cache = root / signature(cfg)
    entries = {}
    for path in sorted(cache.glob("*.json")) if cache.exists() else []:
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        entries[entry["image_id"]] = entry
    texts, owners = [], []
    for image_id, entry in sorted(entries.items()):
        for text in phrases(entry):
            texts.append(text)
            owners.append(image_id)
    vectors = np.zeros((0, 0), dtype=np.float16)
    if texts:
        if encoder_factory is None:
            from ..encoder import SiglipEncoder
            encoder_factory = SiglipEncoder
        encoder = encoder_factory(config)
        vectors = np.concatenate([np.asarray(encoder.encode_text(t), dtype=np.float32).reshape(1, -1)
                                  for t in texts])
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    build_id = uuid.uuid4().hex
    document = {"version": 1, "build_id": build_id, "model": cfg.model, "signature": signature(cfg),
                "siglip_signature": config.signature, "created_at": time.time(), "images": entries}
    buffer = io.BytesIO()
    np.savez(buffer, build_id=np.asarray(build_id), image_ids=np.asarray(owners), texts=np.asarray(texts),
             vectors=vectors.astype(np.float16))
    _atomic_write(root / "captions.npz", buffer.getvalue())
    _atomic_write(root / "captions.json", json.dumps(document, ensure_ascii=False).encode("utf-8"))
    progress(f"Đã gộp mô tả VLM: {len(entries)} ảnh, {len(texts)} người.")
    return {"images": len(entries), "phrases": len(texts)}


class CaptionStore:
    """Read side, reloaded when captions.json changes."""

    def __init__(self, index_root: Path):
        self.root = captions_root(index_root)
        self.lock = threading.Lock()
        self.stamp = None
        self.data = None

    def get(self):
        path = self.root / "captions.json"
        with self.lock:
            try:
                stat = path.stat()
            except OSError:
                self.stamp, self.data = None, None
                return None
            stamp = (stat.st_mtime_ns, stat.st_size)
            if stamp != self.stamp:
                self.stamp = stamp
                try:
                    document = json.loads(path.read_text(encoding="utf-8"))
                    with np.load(self.root / "captions.npz", allow_pickle=False) as data:
                        if str(data["build_id"].item()) != document["build_id"]:
                            raise ValueError("captions.npz không khớp captions.json")
                        owners = [str(v) for v in data["image_ids"]]
                        vectors = np.asarray(data["vectors"], dtype=np.float32)
                    self.data = {"document": document, "owners": owners, "vectors": vectors}
                except (OSError, ValueError, KeyError):
                    self.data = None
            return self.data

    def image_scores(self, query_vector, image_ids, siglip_signature):
        """(image score array aligned with image_ids, NaN where no caption) or None."""
        data = self.get()
        if data is None or not len(data["owners"]) or data["document"].get("siglip_signature") != siglip_signature:
            return None
        sims = data["vectors"] @ np.asarray(query_vector, dtype=np.float32).reshape(-1)
        best = {}
        for owner, value in zip(data["owners"], sims):
            if value > best.get(owner, -np.inf):
                best[owner] = float(value)
        return np.asarray([best.get(i, np.nan) for i in image_ids], dtype=np.float32)

    def entry(self, image_id):
        data = self.get()
        return None if data is None else data["document"]["images"].get(image_id)
