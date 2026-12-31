"""Per-person attributes from SigLIP 2 zero-shot scoring (no extra model).

For every counted person box we embed, with the SAME SigLIP 2 checkpoint
used by the index:

* a torso crop  -> garment type (áo sơ mi, áo thun, ...) and pattern;
* a context crop (box enlarged) -> action (rửa tay ở bồn rửa, cắt rau, ...);
* the body crop -> a person embedding reused by text search.

Labels are prompts, so they are configurable (``features.persons``) and can
be extended without training. Zero-shot scores on single frames are
probabilities among the given labels, not verified facts.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from src.color_retrieval.palette import COLOR_NAMES, palette_indices

DEFAULT_GARMENTS = {
    "shirt": {"vi": "áo sơ mi", "prompts": ["a photo of a person wearing a button-up shirt with a collar",
                                            "a person in a long-sleeve dress shirt with buttons"]},
    "tshirt": {"vi": "áo thun", "prompts": ["a photo of a person wearing a t-shirt",
                                            "a person in a short-sleeve crew neck t-shirt"]},
    "polo": {"vi": "áo polo", "prompts": ["a photo of a person wearing a polo shirt"]},
    "sweater": {"vi": "áo len", "prompts": ["a photo of a person wearing a knitted sweater or jumper"]},
    "hoodie": {"vi": "áo hoodie", "prompts": ["a photo of a person wearing a hoodie with a hood"]},
    "jacket": {"vi": "áo khoác", "prompts": ["a photo of a person wearing a jacket or coat"]},
    "apron": {"vi": "tạp dề", "prompts": ["a photo of a person wearing a kitchen apron"]},
    "dress": {"vi": "váy liền", "prompts": ["a photo of a person wearing a dress"]},
    "tank_top": {"vi": "áo ba lỗ", "prompts": ["a photo of a person wearing a sleeveless tank top"]},
}
DEFAULT_PATTERNS = {
    "solid": {"vi": "trơn", "prompts": ["a plain solid-colored top with no pattern"]},
    "plaid": {"vi": "kẻ caro", "prompts": ["a plaid checkered shirt", "a tartan check pattern top"]},
    "striped": {"vi": "kẻ sọc", "prompts": ["a striped shirt with stripes"]},
    "printed": {"vi": "in hình/chữ", "prompts": ["a top with a printed graphic or logo"]},
}
_COLOR_VI = {"black": "đen", "blue": "xanh dương", "brown": "nâu", "grey": "xám", "green": "xanh lá",
             "orange": "cam", "pink": "hồng", "purple": "tím", "red": "đỏ", "white": "trắng", "yellow": "vàng"}
# Zero-shot top colour (same 11 names as the colour search); complements the
# pixel estimate, which confuses navy with black and is hurt by shadows.
DEFAULT_COLORS = {name: {"vi": vi, "prompts": [f"a person wearing a {name} top", f"a {name} shirt"]}
                  for name, vi in _COLOR_VI.items()}
# Prompts used before 29/11/2026. Kept verbatim because the persons crop
# cache signature hashes them: actions are re-scored from the stored
# context vectors on every build, so new prompts must not force the
# ~50 min crop re-encoding.
LEGACY_ACTIONS = {
    "washing_hands": {"vi": "rửa tay ở bồn rửa", "prompts": ["a person washing their hands at the kitchen sink",
                                                         "hands under running water from a faucet"]},
    "washing_dishes": {"vi": "rửa bát/chén", "prompts": ["a person washing dishes in the sink"]},
    "cutting_food": {"vi": "cắt/thái thức ăn", "prompts": ["a person cutting vegetables with a knife on a chopping board"]},
    "cooking_stove": {"vi": "nấu ăn ở bếp", "prompts": ["a person cooking with a pan on the stove"]},
    "stirring_mixing": {"vi": "khuấy/trộn", "prompts": ["a person stirring or mixing food in a bowl"]},
    "pouring": {"vi": "rót/đổ", "prompts": ["a person pouring a drink or liquid"]},
    "eating": {"vi": "ăn", "prompts": ["a person eating food"]},
    "drinking": {"vi": "uống", "prompts": ["a person drinking from a cup, glass or bottle"]},
    "using_phone": {"vi": "dùng điện thoại", "prompts": ["a person looking at a mobile phone"]},
    "opening_fridge": {"vi": "mở tủ lạnh/tủ", "prompts": ["a person opening a fridge or a cupboard"]},
    "throwing_trash": {"vi": "bỏ rác", "prompts": ["a person throwing rubbish into a bin"]},
    "wiping_cleaning": {"vi": "lau dọn", "prompts": ["a person wiping and cleaning the kitchen counter"]},
    "carrying": {"vi": "bưng/mang đồ", "prompts": ["a person carrying a plate, box or bag"]},
    "talking": {"vi": "nói chuyện", "prompts": ["people standing and talking to each other"]},
    "sitting": {"vi": "ngồi", "prompts": ["a person sitting on a chair or sofa"]},
    "standing": {"vi": "đứng", "prompts": ["a person standing still"]},
    "walking": {"vi": "đi lại", "prompts": ["a person walking across the room"]},
}
# Prompt ensembles (2-3 phrasings each). Measured 29/11/2026 on 134
# hand-labelled people from the real frames: top-1 action (coarse classes)
# 42% with LEGACY_ACTIONS -> 53% with these prompts, 59% with zone priors.
DEFAULT_ACTIONS = {
    "washing_hands": {"vi": "rửa tay ở bồn rửa", "prompts": [
        "a person washing their hands at the kitchen sink", "hands under running water from a faucet",
        "a person standing at a sink with hands under the tap"]},
    "washing_dishes": {"vi": "rửa bát/chén", "prompts": [
        "a person washing dishes in the sink", "a person scrubbing a pot under the tap",
        "a person rinsing plates at the kitchen sink"]},
    "cutting_food": {"vi": "cắt/thái thức ăn", "prompts": [
        "a person cutting vegetables with a knife on a chopping board", "a person slicing food on a cutting board",
        "a person chopping ingredients at the kitchen counter"]},
    "cooking_stove": {"vi": "nấu ăn ở bếp", "prompts": [
        "a person cooking with a pan on the stove", "a person standing at the stove and oven",
        "a person frying food in a pan on the cooker"]},
    "stirring_mixing": {"vi": "khuấy/trộn", "prompts": [
        "a person stirring or mixing food in a bowl", "a person mixing ingredients in a large bowl with a spoon"]},
    "pouring": {"vi": "rót/đổ", "prompts": [
        "a person pouring a drink or liquid", "a person pouring water from a kettle or bottle"]},
    "eating": {"vi": "ăn", "prompts": ["a person eating food", "a person putting food into their mouth"]},
    "drinking": {"vi": "uống", "prompts": [
        "a person drinking from a cup, glass or bottle", "a person raising a glass to their mouth"]},
    "using_phone": {"vi": "dùng điện thoại", "prompts": [
        "a person looking at a mobile phone", "a person holding a smartphone in their hands"]},
    "opening_fridge": {"vi": "mở tủ lạnh/tủ", "prompts": [
        "a person opening a fridge or a cupboard", "a person taking something out of the refrigerator"]},
    "throwing_trash": {"vi": "bỏ rác", "prompts": [
        "a person throwing rubbish into a bin", "a person bending over a trash can"]},
    "wiping_cleaning": {"vi": "lau dọn", "prompts": [
        "a person wiping and cleaning the kitchen counter", "a person drying their hands with a towel",
        "a person cleaning a surface with a cloth"]},
    "carrying": {"vi": "bưng/mang đồ", "prompts": [
        "a person carrying a plate, box or bag", "a person walking while holding a plate of food"]},
    "talking": {"vi": "nói chuyện", "prompts": [
        "people standing and talking to each other", "a person chatting with friends in a kitchen"]},
    "sitting": {"vi": "ngồi", "prompts": ["a person sitting on a chair or sofa", "a person seated at a table"]},
    "standing": {"vi": "đứng", "prompts": [
        "a person standing still", "a person standing in a kitchen with arms at their sides",
        "a person standing and looking around"]},
    "walking": {"vi": "đi lại", "prompts": [
        "a person walking across the room", "a person in mid-stride walking through a kitchen"]},
    # Added 29/11/2026: poses the list above could not express.
    "bending_over": {"vi": "cúi người", "prompts": [
        "a person bending over at the kitchen counter or stove", "a person leaning forward to reach something low"]},
    "looking_at_camera": {"vi": "nhìn vào camera", "prompts": [
        "a person looking straight at the camera", "a person facing the camera and staring at it"]},
}
# Extra labels kept only in person["action_multi"], never as the top action.
POSE_ACTIONS = {"bending_over", "looking_at_camera"}
# Where an action can happen in the Castle5000 kitchen (zones of
# query_people.DEFAULT_ZONES, on the person's foot point). Per label:
# [(zone, weight)], logit += weight * (2 * membership - 1), i.e. + inside,
# - outside. Applied after the dataset-prior correction; weight scale is
# features.persons.action_zone_weight (0 disables).
ACTION_ZONE_PRIORS = {
    "washing_hands": [("sink", 1.0)], "washing_dishes": [("sink", 1.0)],
    "cooking_stove": [("stove", 1.0)], "sitting": [("sofa", 1.0)], "opening_fridge": [("fridge", 1.0)],
    "cutting_food": [("island", 1.0)], "stirring_mixing": [("island", 1.0)], "pouring": [("island", 1.0)],
    # Handling food at the island looks like eating to SigLIP: lower these there.
    "eating": [("island", -.25)], "drinking": [("island", -.25)],
    "walking": [("island", -.25)], "carrying": [("island", -.25)],
}


def action_zone_logits(keys, boxes, image_sizes, zones=None, weight=1.0):
    """(n, len(keys)) logit offsets from ACTION_ZONE_PRIORS for person boxes."""
    from .query_people import zone_membership

    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    sizes = np.asarray(image_sizes, dtype=np.float32).reshape(-1, 2)
    scaled = boxes * np.tile(np.asarray([1280, 720], dtype=np.float32) / sizes, (1, 2))
    offsets = np.zeros((len(boxes), len(keys)), dtype=np.float32)
    cache = {}
    for column, key in enumerate(keys):
        for zone, strength in ACTION_ZONE_PRIORS.get(key, []):
            if zone not in cache:
                cache[zone] = zone_membership(zone, scaled, zones=zones)
            offsets[:, column] += weight * strength * (2 * cache[zone] - 1)
    return offsets


def body_box(bbox, size, pad=0.04):
    width, height = size
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    box = [x1 - pad * w, y1 - pad * h, x2 + pad * w, y2 + pad * h]
    return _clip(box, width, height)


def torso_box(bbox, size):
    """Upper body (shoulders to waist) where the top garment is visible."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    return _clip([x1 + .12 * w, y1 + .14 * h, x2 - .12 * w, y1 + .58 * h], *size)


def context_box(bbox, size, scale):
    x1, y1, x2, y2 = bbox
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * scale, (y2 - y1) * scale
    return _clip([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], *size)


def _clip(box, width, height):
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(width, int(round(box[2]))), min(height, int(round(box[3])))
    return [x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)]


def torso_color(crop: Image.Image):
    """Dominant palette colour of the central torso pixels (11-colour names)."""
    small = crop.convert("RGB").resize((24, 24), Image.Resampling.BOX)
    pixels = np.asarray(small, dtype=np.uint8)
    core = pixels[4:20, 4:20]
    labels = palette_indices(core).ravel()
    counts = np.bincount(labels, minlength=len(COLOR_NAMES))
    name = COLOR_NAMES[int(counts.argmax())]
    mask = labels == counts.argmax()
    mean = core.reshape(-1, 3)[mask].mean(axis=0)
    return {"name": name, "hex": "#{:02x}{:02x}{:02x}".format(*[int(v) for v in mean]),
            "ratio": round(float(counts.max() / counts.sum()), 3)}


class LabelSet:
    """Prompt-ensemble text embeddings for one label family."""

    def __init__(self, labels: dict, encode_text):
        self.keys = list(labels)
        self.vi = {key: labels[key].get("vi", key) for key in self.keys}
        vectors = []
        for key in self.keys:
            prompts = labels[key].get("prompts") or [key]
            embedded = np.concatenate([np.asarray(encode_text(text), dtype=np.float32).reshape(1, -1)
                                       for text in prompts])
            embedded /= np.linalg.norm(embedded, axis=1, keepdims=True)
            mean = embedded.mean(axis=0)
            vectors.append(mean / np.linalg.norm(mean))
        self.matrix = np.stack(vectors)

    def score(self, image_vectors, scale, top=3):
        logits = (np.asarray(image_vectors) @ self.matrix.T) * scale
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        results = []
        for row in probs:
            order = np.argsort(-row)[:top]
            results.append([{"label": self.keys[i], "vi": self.vi[self.keys[i]], "prob": round(float(row[i]), 4)}
                            for i in order])
        return results
