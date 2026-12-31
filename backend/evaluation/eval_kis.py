"""Đo độ chính xác tìm kiếm ảnh trên bộ câu mô tả cảnh cụ thể (known-item).

Mỗi câu trong kis_queries.json có ảnh đích ``t`` (HH_frame). Ảnh được coi là
đúng nếu cùng giờ và lệch tối đa ``--window`` khung (mặc định 20 ≈ 20 giây).
Chạy từ thư mục backend:

    ..\env\Scripts\python.exe -X utf8 -m evaluation.eval_kis
    ..\env\Scripts\python.exe -X utf8 -m evaluation.eval_kis --no-person-rerank
    ..\env\Scripts\python.exe -X utf8 -m evaluation.eval_kis --caption-weight 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.image_retrieval.config import load_config
from src.image_retrieval.service import ImageSearchService


def relevant(target, image_id, window):
    hour, frame = Path(image_id).stem.split("_")
    target_hour, target_frame = target.split("_")
    return hour == target_hour and abs(int(frame) - int(target_frame)) <= window


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", default=str(Path(__file__).with_name("kis_queries.json")))
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--no-person-rerank", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--caption-weight", type=float, help="ghi đè features.captions.search_weight (0 = tắt mô tả VLM)")
    parser.add_argument("--reasoning", action="store_true", help="bật LLM reasoning (cần GEMINI_API_KEY)")
    args = parser.parse_args()
    config = load_config()
    if args.no_person_rerank:
        object.__setattr__(config.feature_config.persons, "person_rerank", False)
    if args.caption_weight is not None:
        object.__setattr__(config.feature_config.captions, "search_weight", args.caption_weight)
    service = ImageSearchService(config)
    queries = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    ranks, by_category = [], {}
    for item in queries:
        ids = [r["image_id"] for r in service.search(item["q"], top_k=60, reasoning=args.reasoning)["results"]]
        rank = next((n + 1 for n, i in enumerate(ids) if relevant(item["t"], i, args.window)), None)
        ranks.append(rank)
        by_category.setdefault(item.get("cat", "-"), []).append(rank)
        if args.verbose:
            print(f"{item['id']:5s} rank={rank}  {item['q']}")
    hit = lambda k, values: sum(1 for r in values if r and r <= k)
    n = len(ranks)
    print(f"{n} câu | top1 {hit(1, ranks)/n:.0%} | top5 {hit(5, ranks)/n:.0%} | top10 {hit(10, ranks)/n:.0%}"
          f" | top60 {hit(60, ranks)/n:.0%} | MRR {sum(1/r for r in ranks if r)/n:.3f}")
    for name, values in sorted(by_category.items()):
        print(f"  {name}: top5 {hit(5, values)}/{len(values)}")


if __name__ == "__main__":
    main()
