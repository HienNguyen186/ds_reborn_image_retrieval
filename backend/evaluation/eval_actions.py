"""Độ chính xác nhãn hành động (top-1, nhóm thô) trên người đã gán nhãn tay.

Đọc features.json hiện tại; chạy từ thư mục backend:
    ..\env\Scripts\python.exe -X utf8 -m evaluation.eval_actions
Nhóm thô: sink (rửa tay/bát), prep (cắt/trộn/rót), stove, sit, walk, stand
(đứng/nói chuyện), carry, wipe, fridge, trash, eat (ăn/uống), phone.
Người được ghép theo bbox (người lệch thứ tự sau khi chạy lại detector vẫn khớp).
"""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    labels = json.loads(Path(__file__).with_name("action_labels.json").read_text(encoding="utf-8"))
    mapping = labels["classes_from_labels"]
    images = json.loads((ROOT / "artifacts/image_search/features/features.json").read_text(encoding="utf-8"))["images"]
    ok = total = 0
    errors = collections.Counter()
    for item in labels["people"]:
        people = (images.get(item["image_id"], {}).get("persons") or {}).get("persons") or []
        person = next((p for p in people if [round(v, 1) for v in p["bbox"]] == [round(v, 1) for v in item["bbox"]]), None)
        if person is None:
            continue
        predicted = mapping.get(person["action"][0]["label"], person["action"][0]["label"])
        total += 1
        ok += predicted == item["action"]
        if predicted != item["action"]:
            errors[(item["action"], predicted)] += 1
    print(f"Top-1 hành động: {ok}/{total} = {ok / max(1, total):.0%}")
    print("Nhầm nhiều nhất (đúng -> đoán):", errors.most_common(6))


if __name__ == "__main__":
    main()
