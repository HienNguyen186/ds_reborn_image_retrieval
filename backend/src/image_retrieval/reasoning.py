"""Optional LLM query reasoning: rewrite one query into visual sub-queries.

The LLM never sees images. It turns a (Vietnamese) query into a few
alternative visual descriptions that SigLIP 2 then scores, plus optional
hints (people count, garment, action) used as a small re-ranking boost.
Results are cached in memory and on disk, so repeating a query costs
nothing. Any failure (no key, no network, timeout, refusal) falls back to
the normal search with a warning; reasoning never blocks retrieval.

Providers:
* ``anthropic``: Claude via the official ``anthropic`` SDK. Credentials come
  from the environment (``ANTHROPIC_API_KEY`` or an ``ant auth login``
  profile); nothing is stored in config files.
* ``gemini``: Google Gemini via its REST API (``requests``, no extra
  package). Key from env ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``).
* ``ollama``: a local model served by Ollama (CPU capable, no key).
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass, fields
from pathlib import Path

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You rewrite search queries for an image retrieval system.
The collection is ~5,000 still frames from ONE fixed camera in a home kitchen
(island counter, sink, stove, fridge, sofa area visible in the back). Images
are scored with SigLIP 2, a CLIP-like image/text embedding model, so good
sub-queries are short, concrete, visual descriptions of the whole target
frame (people, clothing colours and types, actions, objects, positions),
not questions and not reasoning.

Return JSON only, following the schema:
- sub_queries: {max_n} different rewrites of the user's query. Mix English
  and Vietnamese. Each must describe the whole target image on its own, keep
  every constraint of the original query, and may add likely visual details
  implied by the query (e.g. "rửa tay" -> hands under the tap at the sink).
  Never invent constraints that contradict the query.
- people_min / people_max: only if the query states or clearly implies how
  many people are visible; otherwise null.
- garments, patterns, actions, colors: only keys from the allowed lists that
  the query explicitly mentions; otherwise empty lists.
"""


@dataclass(frozen=True)
class ReasoningConfig:
    enabled: bool = True
    provider: str = "anthropic"
    model: str = "claude-opus-5-5"
    effort: str = "low"
    max_sub_queries: int = 4
    timeout_s: float = 30.0
    # Weight of the rewrites vs. the original query in the final score.
    variant_weight: float = 0.5
    # Score boost per satisfied hint (people count / garment / action / colour).
    hint_boost: float = 0.02
    # "auto" = pick the newest available Gemini Flash model for this key
    # (ListModels), so retired model names do not break reasoning.
    gemini_model: str = "auto"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2:3b"
    cache_size: int = 512

    def __post_init__(self):
        if self.provider not in {"anthropic", "gemini", "ollama"}:
            raise ValueError("reasoning.provider phải là anthropic, gemini hoặc ollama")
        if self.effort not in {"low", "medium", "high", "xhigh", "max"}:
            raise ValueError("reasoning.effort phải là low/medium/high/xhigh/max")
        if not 1 <= self.max_sub_queries <= 8:
            raise ValueError("reasoning.max_sub_queries phải trong khoảng 1..8")
        if not 0 <= self.variant_weight <= 1 or not 0 <= self.hint_boost <= 1:
            raise ValueError("reasoning.variant_weight và hint_boost phải trong khoảng [0, 1]")
        if self.timeout_s <= 0:
            raise ValueError("reasoning.timeout_s phải > 0")

    @classmethod
    def from_dict(cls, values):
        values = dict(values or {})
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Khóa không hợp lệ trong reasoning: {sorted(unknown)}")
        return cls(**values)


def _schema(labels, max_n):
    def keys(name):
        return {"type": "array", "items": {"type": "string", "enum": list(labels.get(name, {})) or ["none"]}}
    nullable_int = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
    return {
        "type": "object",
        "properties": {
            "sub_queries": {"type": "array", "items": {"type": "string"}},
            "people_min": nullable_int, "people_max": nullable_int,
            "garments": keys("garment"), "patterns": keys("pattern"), "actions": keys("action"),
            "colors": keys("color"),
        },
        "required": ["sub_queries", "people_min", "people_max", "garments", "patterns", "actions", "colors"],
        "additionalProperties": False,
    }


def _user_prompt(query, labels):
    lines = [f"Query: {query}", "", "Allowed hint keys:"]
    for name, items in labels.items():
        lines.append(f"- {name}: " + ", ".join(f"{k} ({v})" for k, v in items.items()))
    return "\n".join(lines)


def _clean(data, labels, max_n, query):
    seen, subs = {query.strip().lower()}, []
    for text in data.get("sub_queries") or []:
        text = str(text).strip()
        if text and text.lower() not in seen and len(text) <= 400:
            seen.add(text.lower())
            subs.append(text)
    result = {"sub_queries": subs[:max_n]}
    for key in ("people_min", "people_max"):
        value = data.get(key)
        result[key] = int(value) if isinstance(value, (int, float)) and 0 <= value <= 50 else None
    if result["people_min"] is not None and result["people_max"] is not None \
            and result["people_min"] > result["people_max"]:
        result["people_min"] = result["people_max"] = None
    for key, name in (("garments", "garment"), ("patterns", "pattern"), ("actions", "action"), ("colors", "color")):
        allowed = set(labels.get(name, {}))
        result[key] = sorted({str(v) for v in data.get(key) or [] if str(v) in allowed})
    return result


GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"


def pick_gemini_model(names):
    """Newest text Gemini Flash model; stable before preview, flash before flash-lite."""
    import re
    skip = ("image", "tts", "audio", "live", "embedding", "vision", "thinking", "exp", "learnlm", "robotics")
    best, best_key = None, None
    for name in names:
        lower = name.lower()
        match = re.match(r"gemini-(\d+(?:\.\d+)?)-flash(-lite)?(.*)$", lower)
        if not match or any(word in lower for word in skip):
            continue
        version, lite, rest = float(match.group(1)), bool(match.group(2)), match.group(3)
        preview = "preview" in rest
        dated = bool(re.search(r"-\d{3}$|-\d{2}-\d{4}$", rest))
        key = (not preview, version, not lite, not dated, lower == f"gemini-{match.group(1)}-flash-latest")
        if best_key is None or key > best_key:
            best, best_key = name, key
    return best


class QueryReasoner:
    def __init__(self, config: ReasoningConfig, cache_dir: Path, client_factory=None):
        self.config = config
        self.cache_path = Path(cache_dir) / "reasoning_cache.json"
        self.client_factory = client_factory
        self._client = None
        self._lock = threading.Lock()
        self._memory = OrderedDict()
        self._disk = None

    def _load_disk(self):
        if self._disk is None:
            try:
                self._disk = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self._disk = {}
        return self._disk

    def _save_disk(self):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.cache_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._disk, ensure_ascii=False), encoding="utf-8")
        temporary.replace(self.cache_path)

    def _key(self, query, labels):
        payload = {"q": query.strip(), "labels": labels, "cfg": {k: v for k, v in asdict(self.config).items()
                                                                 if k in {"provider", "model", "effort", "gemini_model",
                                                                          "max_sub_queries", "ollama_model"}}}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def expand(self, query, labels):
        """Return (result dict, warning or None). Never raises for provider errors."""
        if not self.config.enabled:
            return None, "Reasoning đang tắt trong cấu hình (reasoning.enabled=false)."
        key = self._key(query, labels)
        with self._lock:
            if key in self._memory:
                self._memory.move_to_end(key)
                return {**self._memory[key], "cached": True}, None
            disk = self._load_disk()
            if key in disk:
                self._memory[key] = disk[key]
                return {**disk[key], "cached": True}, None
        try:
            raw = self._call(query, labels)
            result = _clean(raw, labels, self.config.max_sub_queries, query)
        except Exception as exc:  # reasoning is optional: degrade to normal search
            logger.warning("Query reasoning failed: %s: %s", type(exc).__name__, str(exc)[:300])
            return None, f"Không dùng được reasoning LLM ({type(exc).__name__}: {str(exc)[:160]}); đã tìm như bình thường."
        result.update(provider=self.config.provider,
                      model={"anthropic": self.config.model,
                             "gemini": getattr(self, "gemini_model_used", self.config.gemini_model),
                             "ollama": self.config.ollama_model}[self.config.provider])
        with self._lock:
            self._memory[key] = result
            while len(self._memory) > self.config.cache_size:
                self._memory.popitem(last=False)
            self._load_disk()[key] = result
            try:
                self._save_disk()
            except OSError:
                pass
        return {**result, "cached": False}, None

    # ---- providers ----------------------------------------------------------
    def _call(self, query, labels):
        system = SYSTEM_PROMPT.format(max_n=self.config.max_sub_queries)
        prompt = _user_prompt(query, labels)
        schema = _schema(labels, self.config.max_sub_queries)
        if self.config.provider == "ollama":
            return self._call_ollama(system, prompt, schema)
        if self.config.provider == "gemini":
            return self._call_gemini(system, prompt, schema)
        return self._call_anthropic(system, prompt, schema)

    def _anthropic(self):
        if self._client is None:
            if self.client_factory is not None:
                self._client = self.client_factory()
            else:
                try:
                    import anthropic
                except ImportError as exc:
                    raise RuntimeError("Chưa cài package anthropic: pip install anthropic") from exc
                self._client = anthropic.Anthropic(timeout=self.config.timeout_s, max_retries=1)
        return self._client

    def _call_anthropic(self, system, prompt, schema):
        response = self._anthropic().beta.messages.create(
            model=self.config.model,
            max_tokens=2000,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self.config.effort,
                           "format": {"type": "json_schema", "schema": schema}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("Model từ chối truy vấn này")
        text = next((block.text for block in response.content if block.type == "text"), "")
        return json.loads(text)

    def _call_gemini(self, system, prompt, schema):
        import os
        import requests
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("Chưa đặt biến môi trường GEMINI_API_KEY")
        # JSON mode; the schema is given in the prompt and the reply is
        # validated by _clean(), so no Gemini-specific schema dialect is needed.
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt + "\n\nJSON schema:\n"
                                                     + json.dumps(schema, ensure_ascii=False)}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0},
        }
        post = self.client_factory() if self.client_factory is not None else requests.post
        model = self.config.gemini_model
        if model == "auto":
            model = self._gemini_auto_model(key)

        def send(name):
            return post(f"{GEMINI_BASE}/models/{name}:generateContent",
                        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                        json=body, timeout=self.config.timeout_s)

        response = send(model)
        if response.status_code == 404 and self.config.gemini_model != "auto":
            # Configured model retired/unavailable for this key: fall back to auto.
            model = self._gemini_auto_model(key)
            response = send(model)
        self.gemini_model_used = model
        if response.status_code != 200:
            # Never echo the key; Gemini error bodies do not contain it.
            raise RuntimeError(f"Gemini HTTP {response.status_code}: {response.text[:200]}")
        data = response.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini không trả kết quả ({data.get('promptFeedback', {})})")
        text = "".join(part.get("text", "") for part in candidates[0].get("content", {}).get("parts", []))
        text = text.strip().removeprefix("```json").removesuffix("```").strip()
        return json.loads(text)

    def _gemini_auto_model(self, key):
        cached = getattr(self, "_gemini_auto", None)
        if cached:
            return cached
        import requests
        get = self.list_models_factory() if getattr(self, "list_models_factory", None) else requests.get
        names, token = [], None
        for _ in range(10):
            response = get(f"{GEMINI_BASE}/models", headers={"x-goog-api-key": key},
                           params={"pageSize": 100, **({"pageToken": token} if token else {})},
                           timeout=self.config.timeout_s)
            if response.status_code != 200:
                raise RuntimeError(f"Gemini ListModels HTTP {response.status_code}: {response.text[:200]}")
            data = response.json()
            names += [m["name"].removeprefix("models/") for m in data.get("models", [])
                      if "generateContent" in m.get("supportedGenerationMethods", [])]
            token = data.get("nextPageToken")
            if not token:
                break
        chosen = pick_gemini_model(names)
        if not chosen:
            raise RuntimeError("Không tìm thấy model Gemini Flash khả dụng cho key này; đặt reasoning.gemini_model.")
        self._gemini_auto = chosen
        return chosen

    def _call_ollama(self, system, prompt, schema):
        import requests
        response = requests.post(
            self.config.ollama_url.rstrip("/") + "/api/chat",
            json={"model": self.config.ollama_model, "stream": False, "format": schema,
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                  "options": {"temperature": 0}},
            timeout=self.config.timeout_s,
        )
        response.raise_for_status()
        return json.loads(response.json()["message"]["content"])
