"""Rule-based extraction of person attributes from a Vietnamese/English query.

No LLM needed: keywords such as "áo sơ mi", "xanh dương", "rửa tay" map to
the label keys of the ``persons`` task. The result is only used as a soft
re-ranking hint, never as a hard filter.
"""
from __future__ import annotations

import re
import unicodedata

GARMENT_WORDS = {
    "shirt": ["áo sơ mi", "sơ mi", "so mi", "button-up shirt", "button up shirt", "dress shirt", "collared shirt"],
    "tshirt": ["áo thun", "áo phông", "t-shirt", "tshirt", "tee"],
    "polo": ["áo polo", "polo"],
    "sweater": ["áo len", "sweater", "jumper"],
    "hoodie": ["hoodie", "áo hoodie", "áo có mũ"],
    "jacket": ["áo khoác", "jacket", "coat"],
    "apron": ["tạp dề", "apron"],
    "dress": ["váy", "đầm", "dress"],
    "tank_top": ["áo ba lỗ", "tank top", "áo sát nách"],
}
PATTERN_WORDS = {
    "plaid": ["caro", "ca rô", "kẻ ô", "kẻ caro", "plaid", "checkered", "tartan"],
    "striped": ["kẻ sọc", "sọc", "striped", "stripes"],
    "printed": ["in hình", "in chữ", "có hình", "logo", "printed"],
    "solid": ["trơn", "plain"],
}
# Longer phrases first so "xanh dương" wins over "xanh".
COLOR_WORDS = {
    "blue": ["xanh dương", "xanh da trời", "xanh nước biển", "xanh biển", "xanh navy", "xanh lam", "navy", "blue"],
    "green": ["xanh lá", "xanh lục", "xanh rêu", "green"],
    "red": ["đỏ", "red"], "white": ["trắng", "white"], "black": ["đen", "black"],
    "grey": ["xám", "ghi", "grey", "gray"], "yellow": ["vàng", "yellow"], "orange": ["cam", "orange"],
    "pink": ["hồng", "pink"], "purple": ["tím", "purple"], "brown": ["nâu", "be", "brown", "beige"],
}
ACTION_WORDS = {
    "washing_hands": ["rửa tay", "washing hands", "wash hands", "washing his hands", "washing her hands"],
    "washing_dishes": ["rửa bát", "rửa chén", "rửa đĩa", "rửa cốc", "washing dishes"],
    "cutting_food": ["cắt", "thái", "băm", "cutting", "chopping", "slicing"],
    "cooking_stove": ["nấu", "chiên", "xào", "rán", "cooking", "frying"],
    "stirring_mixing": ["khuấy", "trộn", "stirring", "mixing"],
    "pouring": ["rót", "pouring"],
    "eating": ["ăn", "eating"],
    "drinking": ["uống", "drinking"],
    "using_phone": ["điện thoại", "phone"],
    "opening_fridge": ["mở tủ lạnh", "tủ lạnh", "mở tủ", "fridge", "refrigerator"],
    "throwing_trash": ["bỏ rác", "vứt rác", "thùng rác", "trash", "rubbish", "bin"],
    "wiping_cleaning": ["lau", "dọn", "wiping", "cleaning"],
    "carrying": ["bưng", "bê", "mang", "cầm theo", "carrying"],
    "sitting": ["ngồi", "sitting"],
    "walking": ["đi bộ", "đi lại", "bước đi", "walking"],
}


def _norm(text):
    return unicodedata.normalize("NFC", text.lower())


def _find(text, table, allowed):
    found, taken = [], text
    phrases = sorted(((phrase, key) for key, items in table.items() for phrase in items),
                     key=lambda item: -len(item[0]))
    for phrase, key in phrases:
        if allowed is not None and key not in allowed:
            continue
        pattern = r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"
        if re.search(pattern, taken):
            if key not in found:
                found.append(key)
            taken = re.sub(pattern, " ", taken)  # a phrase counts once
    return found


def parse_person_attributes(query, labels=None):
    """Return {"garments", "patterns", "actions", "colors"} lists (may be empty).

    ``labels``: optional {family: {key: vi}} to restrict to configured keys.
    Colours are only taken when the query also talks about clothing
    ("áo", "mặc", a garment word), so "bát đỏ" does not become a red shirt.
    """
    text = _norm(query)
    allowed = (lambda name: set(labels[name]) if labels and name in labels else None)
    garments = _find(text, GARMENT_WORDS, allowed("garment"))
    patterns = _find(text, PATTERN_WORDS, allowed("pattern"))
    actions = _find(text, ACTION_WORDS, allowed("action"))
    wears = bool(garments) or bool(re.search(r"(?<!\w)(áo|mặc|wearing|shirt|top)(?!\w)", text))
    colors = _find(text, COLOR_WORDS, allowed("color")) if wears else []
    if wears and not colors and re.search(r"(?<!\w)xanh(?!\w)", text):
        colors = ["blue", "green"]  # bare "xanh" is ambiguous in Vietnamese
    return {"garments": garments, "patterns": patterns, "actions": actions, "colors": colors}
