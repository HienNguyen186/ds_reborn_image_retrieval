"""Offline tests for people / colour / location features (no model download).

A fake detector stands in for torchvision; it records how often it is
created so lazy loading and caching are testable.
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from src.image_retrieval.api import create_app
from src.image_retrieval.config import Config
from src.image_retrieval.features.config import FeatureConfig
from src.image_retrieval.features.location import read_exif_gps
from src.image_retrieval.features.pipeline import FeatureBuilder
from test_image_retrieval import ColorEncoder

RED_DETECTIONS = [{"bbox": [1, 1, 20, 40], "confidence": 0.9},
                  {"bbox": [30, 1, 50, 40], "confidence": 0.6},
                  {"bbox": [60, 1, 80, 40], "confidence": 0.3}]


class FakeDetector:
    created = 0
    calls = 0
    name = "fake/detector"

    def __init__(self, people_config):
        FakeDetector.created += 1
        self.floor = people_config.store_min_confidence

    def detect(self, images):
        FakeDetector.calls += len(images)
        output = []
        for image in images:
            r, g, b = np.asarray(image, dtype=np.float32).mean(axis=(0, 1))
            output.append([d for d in RED_DETECTIONS if d["confidence"] >= self.floor] if r > 150 and g < 100 else [])
        return output


class AttributeEncoder(ColorEncoder):
    """Fake SigLIP: image vector = mean RGB; text 'red'/'washing' -> red axis."""
    logit_scale = 50.0
    created = 0

    def __init__(self, config):
        super().__init__(config)
        AttributeEncoder.created += 1

    def encode_text(self, text):
        # whole word: "ingredients" must not count as red
        if "button-up" in text or "washing their hands" in text or re.search(r"red", text) or "đỏ" in text:
            return np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32)
        return np.asarray([[0.0, 1.0, 0.2]], dtype=np.float32)


def failing_factory(_):
    raise AssertionError("Detector must not be loaded for this task")


def gps_exif(lat, lon):
    exif = Image.Exif()
    exif[0x8825] = {1: "N", 2: (float(int(lat)), float(int(round(lat % 1 * 60))), 0.0),
                    3: "E", 4: (float(int(lon)), float(int(round(lon % 1 * 60))), 0.0)}
    return exif


class FeatureTests(unittest.TestCase):
    def setUp(self):
        FakeDetector.created = FakeDetector.calls = 0
        self.temp = tempfile.TemporaryDirectory(prefix="image-features-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.write("Batch1/08_1.jpg", (230, 20, 20))
        self.write("Batch1/08_2.jpg", (20, 160, 40))
        self.write("Batch2/10_1.jpg", (20, 160, 40))
        self.config = self.make_config()

    def make_config(self, **features):
        return Config(data_root=self.data, index_root=self.root / "index", cache_root=self.root / "models",
                      features=features)

    def write(self, image_id, color, exif=None, size=(96, 64)):
        path = self.data / image_id
        path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", size, color)
        image.save(path, quality=100, subsampling=0, **({"exif": exif} if exif is not None else {}))
        return path

    def builder(self, config=None, factory=FakeDetector, encoder=None):
        return FeatureBuilder(config or self.config, detector_factory=factory,
                              encoder_factory=encoder or AttributeEncoder)

    def document(self):
        return json.loads((self.root / "index" / "features" / "features.json").read_text(encoding="utf-8"))

    def client(self, config=None):
        return TestClient(create_app(config or self.config, encoder_factory=ColorEncoder))

    def build_index(self, client):
        self.assertEqual(client.post("/api/index/build", json={}).status_code, 202)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            state = client.get("/api/status").json()["build"]["state"]
            if state != "running":
                self.assertEqual(state, "complete")
                return
            time.sleep(.025)
        self.fail("index build timed out")

    # ---- config ------------------------------------------------------------
    def test_config_validation_and_defaults(self):
        self.assertEqual(FeatureConfig.from_dict({}).people.confidence_threshold, 0.5)
        with self.assertRaises(ValueError):
            FeatureConfig.from_dict({"people": {"confidence_threshold": 0.1, "store_min_confidence": 0.25}})
        with self.assertRaises(ValueError):
            FeatureConfig.from_dict({"colors": {"num_colors": 0}})
        with self.assertRaises(ValueError):
            FeatureConfig.from_dict({"similarity": {"weights": {"semantic": 1, "bogus": 1}}})
        with self.assertRaises(ValueError):
            FeatureConfig.from_dict({"unknown": {}})
        # Feature settings never change the SigLIP cache signature.
        self.assertEqual(self.make_config().signature,
                         self.make_config(colors={"num_colors": 3}).signature)

    # ---- people ------------------------------------------------------------
    def test_people_counts_threshold_and_cache(self):
        summary = self.builder().run()
        self.assertEqual(summary["status_counts"]["people"], {"ok": 3})
        self.assertEqual(FakeDetector.created, 1)
        with self.client() as client:
            red = client.get("/api/features/image/Batch1/08_1.jpg").json()
            self.assertEqual(red["people"]["count"], 2)
            self.assertEqual([d["confidence"] for d in red["people"]["detections"]], [0.9, 0.6])
            self.assertEqual(red["people"]["detections"][0]["bbox"], [1, 1, 20, 40])
            lower = client.get("/api/features/image/Batch1/08_1.jpg", params={"people_confidence": 0.3}).json()
            self.assertEqual(lower["people"]["count"], 3)
            below_floor = client.get("/api/features/image/Batch1/08_1.jpg", params={"people_confidence": 0.1})
            self.assertEqual(below_floor.status_code, 422)
            green = client.get("/api/features/image/Batch1/08_2.jpg").json()
            self.assertEqual(green["people"]["status"], "ok")
            self.assertEqual(green["people"]["count"], 0)  # processed, genuinely zero
        FakeDetector.created = FakeDetector.calls = 0
        self.builder().run()
        self.assertEqual((FakeDetector.created, FakeDetector.calls), (0, 0), "cache must be reused")

    def test_unprocessed_and_damaged_images_are_not_zero(self):
        (self.data / "Batch2" / "broken.jpg").write_bytes(b"not an image")
        self.builder(factory=failing_factory).run(["colors", "clusters"])
        document = self.document()
        self.assertEqual(document["images"]["Batch1/08_1.jpg"]["people"]["status"], "not_processed")
        self.assertEqual(document["images"]["Batch2/broken.jpg"]["colors"]["status"], "error")
        self.assertEqual(document["images"]["Batch2/broken.jpg"]["location"]["status"], "not_processed")
        self.builder().run(["people"])
        document = self.document()
        self.assertEqual(document["images"]["Batch2/broken.jpg"]["people"]["status"], "error")
        self.assertEqual(document["images"]["Batch1/08_1.jpg"]["people"]["status"], "ok")
        # Clusters from the previous run are kept when only people is refreshed.
        self.assertTrue(document["images"]["Batch1/08_1.jpg"]["location"]["cluster_id"])

    def test_detector_failure_is_isolated_per_image(self):
        class Flaky(FakeDetector):
            def detect(self, images):
                if len(images) > 1:
                    raise RuntimeError("batch failed")
                r = np.asarray(images[0], dtype=np.float32)[..., 0].mean()
                if r > 150:
                    raise RuntimeError("bad image")
                return [[]]

        self.builder(factory=Flaky).run(["people"])
        people = {k: v["people"] for k, v in self.document()["images"].items()}
        self.assertEqual(people["Batch1/08_1.jpg"]["status"], "error")
        self.assertEqual(people["Batch1/08_2.jpg"]["status"], "ok")

    # ---- colours -----------------------------------------------------------
    def test_dominant_colors_and_histogram(self):
        path = self.data / "Batch1" / "08_3.jpg"
        image = Image.new("RGB", (100, 100), (245, 245, 245))
        image.paste((35, 90, 200), (0, 0, 100, 30))
        image.save(path, format="PNG")  # lossless; .jpg suffix is fine for PIL
        config = self.make_config(colors={"num_colors": 2})
        self.builder(config, failing_factory).run(["colors"])
        colors = self.document()["images"]["Batch1/08_3.jpg"]["colors"]
        self.assertEqual(colors["status"], "ok")
        self.assertEqual(len(colors["dominant"]), 2)
        self.assertEqual([c["name"] for c in colors["dominant"]], ["white", "blue"])
        self.assertAlmostEqual(colors["dominant"][0]["ratio"], 0.7, delta=0.02)
        self.assertRegex(colors["dominant"][0]["hex"], r"^#[0-9a-f]{6}$")
        with self.client(config) as client:
            data = client.get("/api/features/image/Batch1/08_3.jpg").json()
            self.assertAlmostEqual(sum(data["colors"]["histogram"]), 1.0, places=3)
            self.assertEqual(len(data["colors"]["histogram"]), 8 * 3 * 3)

    # ---- location / clusters ----------------------------------------------
    def test_gps_separates_visually_identical_images(self):
        self.write("Batch3/a.jpg", (120, 120, 120), gps_exif(10.75, 106.66))
        self.write("Batch3/b.jpg", (120, 120, 120), gps_exif(21.0, 105.83))
        self.write("Batch3/c.jpg", (120, 120, 120))
        self.assertIsNotNone(read_exif_gps(self.data / "Batch3" / "a.jpg"))
        self.builder(factory=failing_factory).run(["colors", "clusters"])
        location = {k: v["location"] for k, v in self.document()["images"].items()}
        self.assertEqual(location["Batch3/a.jpg"]["source"], "exif_gps")
        self.assertNotEqual(location["Batch3/a.jpg"]["cluster_id"], location["Batch3/b.jpg"]["cluster_id"])
        self.assertTrue(location["Batch3/a.jpg"]["is_geographic"])
        self.assertEqual(location["Batch3/c.jpg"]["source"], "none")
        self.assertFalse(location["Batch3/c.jpg"]["is_geographic"])
        self.assertEqual(location["Batch3/c.jpg"]["cluster_kind"], "visual_scene_estimate")
        self.assertNotIn("gps", location["Batch3/c.jpg"])  # never invented
        self.assertTrue(location["Batch3/c.jpg"]["cluster_id"].startswith("vis-"))

    def test_visual_clusters_need_all_signals(self):
        # Same mean colour family, different layout: must not merge.
        left = Image.new("RGB", (96, 64), (200, 200, 200))
        left.paste((20, 20, 20), (0, 0, 48, 64))
        right = Image.new("RGB", (96, 64), (200, 200, 200))
        right.paste((20, 20, 20), (48, 0, 96, 64))
        for name, image in (("Batch3/left.png", left), ("Batch3/right.png", right)):
            (self.data / name).parent.mkdir(parents=True, exist_ok=True)
            image.save(self.data / name)
        self.builder(factory=failing_factory).run(["colors", "clusters"])
        location = {k: v["location"] for k, v in self.document()["images"].items()}
        self.assertNotEqual(location["Batch3/left.png"]["cluster_id"], location["Batch3/right.png"]["cluster_id"])
        self.assertEqual(location["Batch1/08_2.jpg"]["cluster_id"], location["Batch2/10_1.jpg"]["cluster_id"])

    def test_labels_file_and_folder_location(self):
        labels = self.root / "labels.csv"
        labels.write_text("image_id,location\nBatch1/08_2.jpg,Kitchen A\nBatch2/10_1.jpg,Kitchen B\n", encoding="utf-8")
        config = self.make_config(location={"labels_file": str(labels)})
        self.builder(config, failing_factory).run(["colors", "clusters"])
        document = self.document()
        location = {k: v["location"] for k, v in document["images"].items()}
        # Identical pixels, different real labels -> different clusters.
        self.assertNotEqual(location["Batch1/08_2.jpg"]["cluster_id"], location["Batch2/10_1.jpg"]["cluster_id"])
        self.assertEqual(location["Batch1/08_2.jpg"]["cluster_kind"], "labelled_location")
        self.assertIn("labels_file", document["params"]["location"]["geographic_evidence"])

    # ---- API integration --------------------------------------------------
    def test_api_works_without_features_and_with_filters(self):
        with self.client() as client:
            self.assertFalse(client.get("/api/status").json()["features"]["available"])
            self.build_index(client)
            old = client.post("/api/search", json={"query": "đỏ", "top_k": 3}).json()
            self.assertEqual(len(old["results"]), 3)
            self.assertNotIn("features", old["results"][0])
            response = client.post("/api/search", json={"query": "đỏ", "people_min": 1})
            self.assertEqual(response.status_code, 422)  # no features yet: explicit, not silent
            self.builder().run()
            filtered = client.post("/api/search", json={"query": "xanh", "people_min": 1, "top_k": 5}).json()
            self.assertEqual([r["image_id"] for r in filtered["results"]], ["Batch1/08_1.jpg"])
            self.assertEqual(filtered["results"][0]["features"]["people_count"], 2)
            none = client.post("/api/search", json={"query": "xanh", "people_max": 0, "top_k": 5}).json()
            self.assertEqual({r["image_id"] for r in none["results"]}, {"Batch1/08_2.jpg", "Batch2/10_1.jpg"})
            clusters = client.get("/api/features/clusters").json()
            self.assertTrue(clusters["available"])
            self.assertTrue(all(not c["is_geographic"] for c in clusters["clusters"]))
            by_cluster = client.post("/api/search", json={"query": "xanh", "cluster_ids": ["vis-9999"]})
            self.assertEqual(by_cluster.status_code, 422)

    def test_combined_similarity_components(self):
        with self.client() as client:
            self.build_index(client)
            plain = client.post("/api/similar", json={"image_id": "Batch1/08_2.jpg", "top_k": 2}).json()
            self.assertNotIn("components", plain["results"][0])
            semantic_only = client.post("/api/similar", json={"image_id": "Batch1/08_2.jpg", "combined": True}).json()
            self.assertTrue(semantic_only["warnings"])  # no feature metadata yet
            self.builder().run()
            response = client.post("/api/similar", json={
                "image_id": "Batch1/08_2.jpg", "top_k": 2,
                "weights": {"semantic": 1, "people": 1, "color": 1, "location": 1}})
            self.assertEqual(response.status_code, 200, response.text)
            top = response.json()["results"][0]
            self.assertEqual(top["image_id"], "Batch2/10_1.jpg")
            self.assertEqual(set(top["components"]), {"semantic", "people", "color", "location"})
            self.assertTrue(all(0 <= v <= 1 for v in top["components"].values()))
            self.assertAlmostEqual(sum(top["weights_used"].values()), 1.0, places=5)
            bad = client.post("/api/similar", json={"image_id": "Batch1/08_2.jpg", "weights": {"semantic": -1}})
            self.assertEqual(bad.status_code, 422)

    def test_dedupe_suppresses_nested_duplicate_but_keeps_person_behind(self):
        from src.image_retrieval.features.config import PeopleConfig
        from src.image_retrieval.features.people import count_people
        entry = {"status": "ok", "store_min_confidence": 0.25, "image_size": [1280, 720], "detections": [
            {"bbox": [628, 74, 700, 266], "confidence": 0.95},   # full body
            {"bbox": [638, 74, 700, 171], "confidence": 0.90},   # head+torso of the same person
            {"bbox": [519, 67, 684, 267], "confidence": 0.99},   # big person in front
            {"bbox": [530, 118, 575, 237], "confidence": 0.85},  # small person behind, inside the big box
        ]}
        self.assertEqual(count_people(entry, 0.5), 4)
        self.assertEqual(count_people(entry, 0.5, PeopleConfig()), 3)
        self.assertIsNone(count_people({"status": "not_processed"}, 0.5, PeopleConfig()))

    def test_person_attributes_filters_and_search_branch(self):
        AttributeEncoder.created = 0
        # Toy 96x64 frames: the kitchen-zone action prior does not apply.
        self.builder(self.make_config(persons={"action_zone_weight": 0.0})).run()
        self.assertEqual(AttributeEncoder.created, 1)
        document = self.document()
        red = document["images"]["Batch1/08_1.jpg"]["persons"]
        self.assertEqual(red["status"], "ok")
        self.assertEqual(len(red["persons"]), 2)
        person = red["persons"][0]
        self.assertEqual(person["garment"][0]["label"], "shirt")
        self.assertEqual(person["garment"][0]["vi"], "áo sơ mi")
        self.assertEqual(person["action"][0]["label"], "washing_hands")
        self.assertEqual(person["torso_color"]["name"], "red")
        self.assertEqual(document["images"]["Batch1/08_2.jpg"]["persons"], {"status": "ok", "persons": []})
        # Cached: no SigLIP load on a re-run.
        AttributeEncoder.created = 0
        self.builder().run()
        self.assertEqual(AttributeEncoder.created, 0)
        with self.client() as client:
            self.build_index(client)
            labels = client.get("/api/features/labels").json()["labels"]
            self.assertIn("washing_hands", labels["action"])
            # Pixel says red, but SigLIP's colour shortlist (flat in this fake) does not
            # include red, so a pixel-only reading must not match any more.
            pixel_only = client.post("/api/search", json={"query": "xanh", "actions": ["washing_hands"],
                                                          "garments": ["shirt"], "garment_colors": ["red"]}).json()
            self.assertEqual(pixel_only["results"], [])
            hit = client.post("/api/search", json={"query": "xanh", "actions": ["washing_hands"],
                                                   "garments": ["shirt"], "garment_colors": ["black"]}).json()
            self.assertEqual([r["image_id"] for r in hit["results"]], ["Batch1/08_1.jpg"])
            self.assertEqual(hit["results"][0]["features"]["persons"][0]["garment"], "áo sơ mi")
            miss = client.post("/api/search", json={"query": "xanh", "actions": ["washing_hands"],
                                                    "garment_colors": ["blue"]}).json()
            self.assertEqual(miss["results"], [])
            bad = client.post("/api/search", json={"query": "xanh", "actions": ["dancing"]})
            self.assertEqual(bad.status_code, 422)
            red_search = client.post("/api/search", json={"query": "đỏ", "top_k": 1}).json()
            self.assertTrue(red_search["results"][0]["matched_region"]["label"].startswith(("person_", "full", "top", "bottom")))

    def test_reasoning_expands_boosts_and_falls_back(self):
        from types import SimpleNamespace

        calls = []

        class FakeMessages:
            def create(self, **kwargs):
                calls.append(kwargs)
                payload = {"sub_queries": ["a red room", "căn phòng màu đỏ", "a red room"],
                           "people_min": 2, "people_max": 2, "garments": [], "patterns": [],
                           "actions": ["washing_hands"], "colors": ["red", "bogus"]}
                return SimpleNamespace(stop_reason="end_turn",
                                       content=[SimpleNamespace(type="text", text=json.dumps(payload))])

        fake = SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages()))
        self.builder().run()
        with self.client() as client:
            self.build_index(client)
            service = client.app.state.service
            service._reasoning_client_factory = lambda: fake
            response = client.post("/api/search", json={"query": "xanh", "reasoning": True, "top_k": 3}).json()
            self.assertEqual(response["reasoning"]["sub_queries"], ["a red room", "căn phòng màu đỏ"])
            self.assertEqual(response["reasoning"]["colors"], ["red"])
            self.assertEqual(response["results"][0]["image_id"], "Batch1/08_1.jpg")
            self.assertIn("people", response["results"][0]["reasoning_hints"])
            self.assertEqual(calls[0]["output_config"]["format"]["type"], "json_schema")
            again = client.post("/api/search", json={"query": "xanh", "reasoning": True}).json()
            self.assertTrue(again["reasoning"]["cached"])
            self.assertEqual(len(calls), 1)
            plain = client.post("/api/search", json={"query": "xanh"}).json()
            self.assertNotIn("reasoning", plain)

            class Broken:
                def create(self, **kwargs):
                    raise RuntimeError("no network")

            service._reasoner = None
            service._reasoning_client_factory = lambda: SimpleNamespace(beta=SimpleNamespace(messages=Broken()))
            failed = client.post("/api/search", json={"query": "khác hẳn", "reasoning": True, "top_k": 2})
            self.assertEqual(failed.status_code, 200)
            self.assertIsNone(failed.json()["reasoning"])
            self.assertTrue(any("reasoning" in w for w in failed.json()["warnings"]))
            self.assertEqual(len(failed.json()["results"]), 2)

    def test_gemini_provider_reads_key_from_env(self):
        import os
        from types import SimpleNamespace
        from unittest.mock import patch
        from src.image_retrieval.reasoning import QueryReasoner, ReasoningConfig

        sent = {}

        def fake_post(url, headers, json, timeout):
            sent.update(url=url, headers=headers, body=json)
            text = '{"sub_queries": ["a person washing hands at the sink"], "people_min": null, ' \
                   '"people_max": null, "garments": [], "patterns": [], "actions": ["washing_hands"], "colors": []}'
            return SimpleNamespace(status_code=200, text="", json=lambda: {
                "candidates": [{"content": {"parts": [{"text": text}]}}]})

        reasoner = QueryReasoner(ReasoningConfig(provider="gemini", gemini_model="gemini-x-flash"), self.root,
                                 client_factory=lambda: fake_post)
        labels = {"action": {"washing_hands": "rửa tay"}}
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=False):
            result, warning = reasoner.expand("người rửa tay", labels)
        self.assertIsNone(warning)
        self.assertEqual(result["actions"], ["washing_hands"])
        self.assertEqual(result["model"], "gemini-x-flash")
        self.assertEqual(sent["headers"]["x-goog-api-key"], "test-key")
        self.assertNotIn("test-key", sent["url"])
        from src.image_retrieval.reasoning import pick_gemini_model
        self.assertEqual(pick_gemini_model(["gemini-2.5-flash", "gemini-3.0-flash-lite", "gemini-3.0-flash",
                                            "gemini-3.5-flash-preview-09-2026", "gemini-3.0-flash-image",
                                            "gemini-3.0-pro", "text-embedding-004"]), "gemini-3.0-flash")
        # 404 on a retired model -> ListModels -> retry with the auto pick.
        calls = []

        def retired_then_ok(url, headers, json, timeout):
            calls.append(url)
            if "old-flash" in url:
                return SimpleNamespace(status_code=404, text="no longer available", json=lambda: {})
            return fake_post(url, headers, json, timeout)

        retry = QueryReasoner(ReasoningConfig(provider="gemini", gemini_model="old-flash"), self.root / "r",
                              client_factory=lambda: retired_then_ok)
        retry.list_models_factory = lambda: (lambda url, headers, params, timeout: SimpleNamespace(
            status_code=200, text="", json=lambda: {"models": [
                {"name": "models/gemini-3.0-flash", "supportedGenerationMethods": ["generateContent"]}]}))
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=False):
            result, warning = retry.expand("người rửa tay", labels)
        self.assertIsNone(warning)
        self.assertEqual(result["model"], "gemini-3.0-flash")
        self.assertEqual(len(calls), 2)
        with patch.dict(os.environ, {}, clear=True):
            result, warning = QueryReasoner(ReasoningConfig(provider="gemini"), self.root / "x").expand("khác", labels)
        self.assertIsNone(result)
        self.assertIn("GEMINI_API_KEY", warning)

    def test_query_attribute_parser(self):
        from src.image_retrieval.features.query_parse import parse_person_attributes as parse
        self.assertEqual(parse("một người đàn ông mặc áo sơ mi xanh dương"),
                         {"garments": ["shirt"], "patterns": [], "actions": [], "colors": ["blue"]})
        self.assertEqual(parse("người đang rửa tay ở bồn rửa")["actions"], ["washing_hands"])
        self.assertEqual(parse("cái bát đỏ trên bàn")["colors"], [])  # colour without clothing
        self.assertEqual(parse("người mặc áo xanh")["colors"], ["blue", "green"])
        self.assertEqual(parse("áo thun kẻ caro")["patterns"], ["plaid"])


if __name__ == "__main__":
    unittest.main()
