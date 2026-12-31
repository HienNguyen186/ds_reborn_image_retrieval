"""Rule-based parsing of *who* a query describes (Vietnamese/English).

Splits the query into clauses, finds person mentions ("một người đàn ông
...", "hai người ...", "một phụ nữ ..."), the expected number of people
("một mình", "năm người", "không có ai khác") and kitchen zones mentioned
for each person ("ở bồn rửa", "gần camera"). No LLM, no model.

Used by the per-person re-ranking in ``ImageSearchService``: each mention is
matched to a *different* detected person of the image. Only soft scores are
derived from this; nothing is filtered out.
"""
from __future__ import annotations

import re
import unicodedata

from .query_parse import parse_person_attributes

NUMBERS = {"một": 1, "hai": 2, "ba": 3, "bốn": 4, "năm": 5, "sáu": 6, "bảy": 7, "tám": 8,
           "mấy": 2, "vài": 2, "các": 2, "những": 2,
           "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "several": 2}
MANY = 4  # "nhiều người": at least this many; not matched person by person
_PERSON = (r"(?:người đàn ông|người phụ nữ|người đàn bà|đàn ông|phụ nữ|cô gái|chàng trai|thanh niên|"
           r"cậu bé|cô bé|đứa trẻ|em bé|người|man|men|woman|women|person|people|guy|girl|boy|lady)")
_MENTION = re.compile(r"(?<!\w)(?:(một|hai|ba|bốn|năm|sáu|bảy|tám|mấy|vài|các|những|nhiều|many|several|"
                      r"a|an|one|two|three|four|five|six)\s+)?" + _PERSON + r"(?!\w)")
_SPLIT = re.compile(r"\s*(?:,|;|\bvà\b|\bcòn\b|\btrong khi\b|\bwhile\b|\band\b)\s*")
_EXACT = re.compile(r"một mình|không có ai khác|không còn ai|chỉ có|duy nhất|alone|nobody else|no one else|only")
_EMPTY = re.compile(r"(?<!\w)(không có (ai|người)|vắng người|không người|bếp trống|bếp vắng|empty kitchen|"
                    r"no one|nobody|no people)(?!\w)")
# Zone words -> zone key of PersonsConfig.zones (fixed kitchen camera).
ZONE_WORDS = (
    ("sink", r"bồn rửa|chậu rửa|vòi nước|sink|faucet"),
    ("stove", r"bếp nấu|bếp ga|bếp từ|lò nướng|cái lò|stove|oven|cooker"),
    ("sofa", r"sofa|ghế sô ?pha|ghế salon|couch"),
    ("bins", r"thùng rác|trash|rubbish|bin"),
    ("fridge", r"tủ lạnh|fridge|refrigerator"),
    ("island", r"đảo bếp|kitchen island"),
    ("near", r"gần camera|gần máy quay|sát camera|gần ống kính|trước camera|cận cảnh|near the camera|close to the camera"),
    ("far", r"phía sau|ở xa|cuối phòng|in the background|far away"),
)


# Foot point (box centre x, box bottom y) rectangles [x1, x2, y1, y2] for the
# Castle5000 kitchen camera, 1280x720. Calibrated by eye on real frames.
DEFAULT_ZONES = {"sink": [560, 760, 240, 360], "stove": [720, 900, 280, 420],
                 "sofa": [100, 400, 140, 300], "bins": [560, 820, 420, 620],
                 # around the kitchen island (includes the sink side)
                 "island": [250, 760, 200, 470],
                 # the fridge door is at the right edge, close to the camera
                 "fridge": [850, 1280, 450, 720]}


def zone_membership(zone, boxes, image_size=(1280, 720), zones=None):
    """(n,) membership in [0, 1] of person boxes (x1, y1, x2, y2) in ``zone``.

    "near"/"far" use the box bottom and height; named zones decay by
    exp(-distance/40 px) outside the rectangle. Boxes are rescaled to 1280x720.
    """
    import numpy as np

    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    sx, sy = 1280.0 / max(1, image_size[0]), 720.0 / max(1, image_size[1])
    cx = (boxes[:, 0] + boxes[:, 2]) / 2 * sx
    bottom, height = boxes[:, 3] * sy, (boxes[:, 3] - boxes[:, 1]) * sy
    if zone == "near":
        return np.clip(np.maximum((bottom - 380) / 120, (height - 250) / 100), 0, 1)
    if zone == "far":
        return np.clip((330 - bottom) / 80, 0, 1)
    rect = (zones or DEFAULT_ZONES).get(zone)
    if rect is None:
        return np.full(len(boxes), 0.5, dtype=np.float32)
    x1, x2, y1, y2 = rect
    dx = np.maximum(0, np.maximum(x1 - cx, cx - x2))
    dy = np.maximum(0, np.maximum(y1 - bottom, bottom - y2))
    return np.exp(-(dx + dy) / 40)


def _norm(text):
    return unicodedata.normalize("NFC", text.lower())


def split_clauses(query):
    parts = [part.strip() for part in _SPLIT.split(_norm(query)) if part and len(part.strip()) > 3]
    return parts or [_norm(query)]


def zones_in(text):
    return [key for key, pattern in ZONE_WORDS if re.search(pattern, text)]


def parse_people_query(query, labels=None):
    """{"mentions": [{"count", "text", "zones", "attributes"}], "total", "exact"}.

    ``total``: expected number of people (None if the query says nothing),
    ``exact``: True when the query implies no one else is there.
    A generic "một người ..." right after "hai người ..." describes one of
    them, so it is not counted again.
    """
    text = _norm(query)
    mentions = []
    for clause in split_clauses(text):
        # "không có người", "không có ai khác": not a person to match.
        match = _MENTION.search(_EMPTY.sub(" ", re.sub(r"không có (ai|người) khác", " ", clause)))
        if not match:
            continue
        word = match.group(1)
        if word in ("nhiều", "many"):
            count = MANY
        else:
            count = NUMBERS.get(word, 1) if word else 1
        generic = match.group(0).strip() in ("một người", "người", "a person", "one person", "one of them")
        if generic and mentions and 2 <= mentions[-1]["count"] < MANY and "khác" not in clause \
                and "other" not in clause:
            mentions[-1]["count"] -= 1
            count = 1
        mentions.append({"count": count, "text": clause, "zones": zones_in(clause),
                         "attributes": parse_person_attributes(clause, labels)})
    if not mentions and _EMPTY.search(text):
        return {"mentions": [], "total": 0, "exact": True}
    mentions = [m for m in mentions if m["count"] > 0]
    total = sum(m["count"] for m in mentions) if mentions else None
    exact = bool(_EXACT.search(text))
    if len(mentions) == 1 and 1 < mentions[0]["count"] < MANY:
        exact = True  # "hai người đứng ở bồn rửa": that is the scene
    if len(mentions) == 1 and re.search(r"(?<!\w)(năm|sáu|bảy|tám|five|six|seven|eight) (người|people)", text):
        exact = True
        number = re.search(r"(?<!\w)(năm|sáu|bảy|tám|five|six|seven|eight) (người|people)", text).group(1)
        total = mentions[0]["count"] = NUMBERS.get(number, {"seven": 7, "eight": 8}.get(number, MANY))
    return {"mentions": mentions, "total": total, "exact": exact}
