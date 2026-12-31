"""Per-person query parsing and matching (no model, no data needed)."""
import unittest

import numpy as np

from src.image_retrieval.features.query_people import parse_people_query, zone_membership
from src.image_retrieval.features.store import FeatureStore


class PeopleQueryTests(unittest.TestCase):
    def test_mentions_and_count(self):
        plan = parse_people_query("một người đàn ông mặc áo sơ mi xanh dương đứng ở bếp nấu "
                                  "và một phụ nữ đứng cạnh bồn rửa")
        self.assertEqual([m["count"] for m in plan["mentions"]], [1, 1])
        self.assertEqual(plan["mentions"][0]["zones"], ["stove"])
        self.assertEqual(plan["mentions"][1]["zones"], ["sink"])
        self.assertEqual(plan["mentions"][0]["attributes"]["garments"], ["shirt"])
        self.assertEqual(plan["mentions"][0]["attributes"]["colors"], ["blue"])
        self.assertEqual((plan["total"], plan["exact"]), (2, False))

    def test_sub_description_is_not_counted_twice(self):
        plan = parse_people_query("hai người đàn ông đứng cạnh bếp nấu, một người mặc áo trắng")
        self.assertEqual([m["count"] for m in plan["mentions"]], [1, 1])
        self.assertEqual(plan["total"], 2)
        others = parse_people_query("người đàn ông đeo kính, hai người khác đang nói chuyện")
        self.assertEqual(others["total"], 3)

    def test_exact_counts(self):
        self.assertEqual(parse_people_query("một người đứng một mình ở bồn rửa")["exact"], True)
        five = parse_people_query("năm người đứng quanh đảo bếp")
        self.assertEqual((five["total"], five["exact"]), (5, True))
        empty = parse_people_query("căn bếp không có người")
        self.assertEqual((empty["total"], empty["mentions"]), (0, []))
        self.assertIsNone(parse_people_query("bát đồ ăn màu cam trên sàn")["total"])

    def test_zone_membership(self):
        boxes = [[620, 150, 740, 330],   # standing at the island sink
                 [740, 100, 860, 380],   # at the stove
                 [300, 300, 500, 700]]   # close to the camera
        self.assertGreater(zone_membership("sink", boxes)[0], .99)
        self.assertLess(zone_membership("sink", boxes)[2], .01)
        self.assertGreater(zone_membership("stove", boxes)[1], .99)
        self.assertEqual(zone_membership("near", boxes)[2], 1)
        self.assertEqual(zone_membership("near", boxes)[0], 0)

    def test_action_zone_prior(self):
        from src.image_retrieval.features.attributes import action_zone_logits
        keys = ["washing_hands", "cooking_stove", "standing"]
        boxes = [[620, 150, 740, 330], [740, 100, 860, 380]]  # at the sink, at the stove
        offsets = action_zone_logits(keys, boxes, [(1280, 720)] * 2)
        self.assertGreater(offsets[0, 0], offsets[0, 1])
        self.assertGreater(offsets[1, 1], offsets[1, 0])
        self.assertTrue(np.all(offsets[:, 2] == 0))
        half = action_zone_logits(keys, np.asarray(boxes) / 2, [(640, 360)] * 2)
        self.assertTrue(np.allclose(half, offsets, atol=1e-4))

    def test_assign_distinct_persons(self):
        store = FeatureStore({"images": {}})
        store.person_slices = {"a": (0, 2), "b": (2, 3)}
        # unit 0 likes crop 0 and 2; unit 1 likes crop 0 too, so it must take crop 1.
        units = np.array([[3., 0., 3.], [2., 1., 0.]])
        scores, first = store.assign_persons(units, ["a", "b", "c"], missing=-3)
        self.assertAlmostEqual(scores[0], (3 + 1) / 2)
        self.assertEqual(first[0], 0)
        self.assertAlmostEqual(scores[1], (3 - 3) / 2)  # one person for two described
        self.assertEqual(scores[2], -3)                    # no person data


if __name__ == "__main__":
    unittest.main()


class CaptionTests(unittest.TestCase):
    def test_phrases_and_scores(self):
        import json
        import tempfile
        from pathlib import Path

        from src.image_retrieval.features.captions import CaptionStore, phrases

        entry = {"people": [{"where": "at the sink", "clothing": "blue shirt", "action": "washing hands"},
                            {"where": "", "clothing": "", "action": ""}]}
        self.assertEqual(phrases(entry), ["a person washing hands, at the sink, wearing blue shirt"])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "features" / "captions"
            root.mkdir(parents=True)
            (root / "captions.json").write_text(json.dumps({"build_id": "b1", "siglip_signature": "sig",
                                                            "images": {"a": entry}}), encoding="utf-8")
            np.savez(root / "captions.npz", build_id=np.asarray("b1"), image_ids=np.asarray(["a", "a"]),
                     texts=np.asarray(["x", "y"]), vectors=np.asarray([[1, 0], [0, 1]], dtype=np.float16))
            store = CaptionStore(Path(folder))
            scores = store.image_scores([0.0, 1.0], ["a", "b"], "sig")
            self.assertEqual(scores[0], 1.0)
            self.assertTrue(np.isnan(scores[1]))
            self.assertIsNone(store.image_scores([0.0, 1.0], ["a"], "other-model"))
            self.assertEqual(store.entry("a")["people"][0]["action"], "washing hands")
