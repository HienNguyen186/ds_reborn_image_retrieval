from __future__ import annotations

import argparse
import json
import sys
import time

from .catalog import Catalog
from .config import load_config
from .service import ImageSearchService


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Index/search the current still-image dataset.")
    parser.add_argument("--config", help="Config JSON path, relative to dsreborn or absolute")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Check files, Python and CUDA; no model download")
    build = commands.add_parser("index", help="Build/update embeddings; resumes cached images")
    build.add_argument("--rebuild", action="store_true", help="Ignore per-image embedding cache")
    search = commands.add_parser("search", help="Run a Vietnamese text query")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=20)
    search.add_argument("--batch", action="append", default=[])
    search.add_argument("--no-regions", action="store_true")
    search.add_argument("--people-min", type=int)
    search.add_argument("--people-max", type=int)
    search.add_argument("--people-confidence", type=float)
    search.add_argument("--garment", action="append", default=[], help="vd. shirt (xem /api/features/labels)")
    search.add_argument("--pattern", action="append", default=[])
    search.add_argument("--action", action="append", default=[], help="vd. washing_hands")
    search.add_argument("--garment-color", action="append", default=[])
    search.add_argument("--reasoning", action="store_true", help="LLM rewrites the query into sub-queries")
    features = commands.add_parser("features", help="People count, colours and scene/location clusters")
    features.add_argument("--only", default="people,persons,colors,clusters",
                          help="Comma list of tasks to compute: people,persons,colors,clusters (others read from cache)")
    evaluate = commands.add_parser("people-eval", help="Compare people counts with a ground-truth CSV")
    evaluate.add_argument("csv", help="CSV with columns image_id (or filename) and count")
    evaluate.add_argument("--thresholds", default="0.3,0.4,0.5,0.6,0.7")
    features.add_argument("--rebuild", action="store_true", help="Ignore cache of the selected tasks")
    captions = commands.add_parser("captions", help="Free-form person descriptions with a local VLM (Ollama)")
    captions.add_argument("--limit", type=int, help="Only this many new images (test run)")
    captions.add_argument("--merge-only", action="store_true", help="Rebuild captions.json/npz from the cache")
    captions.add_argument("--ollama-url", help="Override features.captions.ollama_url (e.g. a 2nd CPU-only Ollama)")
    captions.add_argument("--num-gpu", type=int, help="Override features.captions.num_gpu (layers on GPU)")
    captions.add_argument("--num-thread", type=int, help="Override features.captions.num_thread")
    captions.add_argument("--merge-every", type=int, help="Override features.captions.merge_every (0 = only at the end)")
    captions.add_argument("--no-merge", action="store_true", help="Do not merge at the end (parallel workers)")
    info = commands.add_parser("feature-info", help="Show stored features of one image_id")
    info.add_argument("image_id")
    info.add_argument("--people-confidence", type=float)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == "people-eval":
        from .features.evaluate import evaluate_people
        thresholds = [float(v) for v in args.thresholds.split(",") if v.strip()]
        print(json.dumps(evaluate_people(config, args.csv, thresholds), ensure_ascii=False, indent=2))
        return 0
    if args.command == "features":
        from .features.pipeline import FeatureBuilder
        tasks = [task.strip() for task in args.only.split(",") if task.strip()]
        try:
            summary = FeatureBuilder(config, progress=lambda message: print(message, flush=True)).run(tasks, args.rebuild)
        except KeyboardInterrupt:
            print("Đã dừng; cache đặc trưng đã tạo được giữ để chạy tiếp.", flush=True)
            return 130
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if args.command == "captions":
        from .features.captions import build_captions, merge
        import dataclasses
        log = lambda message: print(message, flush=True)  # noqa: E731
        overrides = {k: v for k, v in (("ollama_url", args.ollama_url), ("num_gpu", args.num_gpu), ("num_thread", args.num_thread),
                                         ("merge_every", args.merge_every)) if v is not None}
        if args.no_merge:
            overrides["merge_every"] = 0
        if overrides:
            object.__setattr__(config.feature_config, "captions",
                               dataclasses.replace(config.feature_config.captions, **overrides))
        try:
            summary = (merge(config, progress=log) if args.merge_only
                       else build_captions(config, args.limit, log, final_merge=not args.no_merge))
        except KeyboardInterrupt:
            print("Đã dừng; mô tả đã tạo được giữ trong cache. Chạy lại để làm tiếp, "
                  "hoặc dùng --merge-only để đưa phần đã có vào tìm kiếm.", flush=True)
            return 130
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if args.command == "doctor":
        import torch
        catalog = Catalog(config.data_root)
        print(json.dumps({
            "data_root": str(config.data_root), "image_count": len(catalog.photos), "batches": catalog.batches,
            "damaged_images": [p.image_id for p in catalog.photos if p.error],
            "model_id": config.model_id, "model_cache": str(config.cache_root),
            "region_mode": config.region_mode,
            "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "note": "CUDA chưa khả dụng; chương trình sẽ dùng CPU." if not torch.cuda.is_available() else "CUDA sẵn sàng.",
        }, ensure_ascii=False, indent=2))
        return 0
    service = ImageSearchService(config)
    try:
        if args.command == "feature-info":
            print(json.dumps(service.image_features(args.image_id, args.people_confidence), ensure_ascii=False, indent=2))
            return 0
        if args.command == "search":
            if not 1 <= args.top_k <= 500:
                parser.error("--top-k must be between 1 and 500")
            allowed, warnings = service.feature_filter(args.people_min, args.people_max, args.people_confidence,
                                                       None, args.garment, args.pattern, args.action,
                                                       args.garment_color)
            response = service.search(args.query, args.top_k, args.batch, not args.no_regions, image_ids=allowed,
                                      reasoning=args.reasoning, people_confidence=args.people_confidence)
            response["warnings"] = response.get("warnings", []) + warnings
            print(json.dumps(response, ensure_ascii=False, indent=2))
            return 0
        service.start_build(args.rebuild)
        previous = None
        while True:
            status = service.status()
            progress = status["build"]
            key = (progress["state"], progress["processed"], progress["message"])
            if key != previous:
                print(progress["message"], flush=True)
                previous = key
            if progress["state"] != "running":
                return 0 if progress["state"] == "complete" else 1
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping; cached embeddings will be reused on the next run.", flush=True)
        return 130
    finally:
        service.close()


if __name__ == "__main__":
    raise SystemExit(main())
