"""Run from the project root with python -B -X utf8 research_agent/test_agent.py."""
import sys
import unittest
from unittest.mock import patch

import agent
import europepmc
sys.path.insert(0, str(agent.HERE.parent / "experiments"))
from unet_snapshot import is_course_snapshot


class TestResearchAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards = agent.read_json(agent.CARD_FILE)
        cls.bundle = agent.read_json(agent.CACHE)
        cls.data = agent.load_points(agent.POINTS)

    def test_provenance(self):
        self.assertEqual(len({d["id"] for d in self.cards}), len(self.cards))
        for d in self.cards:
            self.assertTrue(d["url"].startswith("https://") and d["locator"])
            self.assertFalse(set(d["tags"]) - set(agent.TERMS))
        self.assertEqual(set(self.bundle["queries"]), set(europepmc.QUERIES))
        for k, entry in self.bundle["queries"].items():
            self.assertEqual(entry["query"], europepmc.QUERIES[k])
            self.assertLessEqual(len(entry["hits"]), min(entry["count"], 8))

    def test_no_cross_document_conflation(self):
        docs = [{"id": "one", "tags": ["segmentation"]},
                {"id": "two", "tags": ["threshold"]}]
        flags = agent.inspect_claim(["segmentation", "threshold"], docs)
        self.assertEqual(flags, {"matching_ids": [], "not_indexed": []})

    def test_challenge(self):
        result = agent.challenge("V1 峰谷 时差 候选", self.cards)
        self.assertIn("CN1", result["matching_ids"])
        self.assertEqual(result["closest_evidence"][0]["id"], "CN1")
        self.assertTrue(agent.challenge("原点回退 持续偏移", self.cards)["next_queries"])
        self.assertFalse(agent.challenge("未知词", self.cards)["features"])

    def test_conditional_decisions(self):
        scores = agent.audit(self.data, 20)
        self.assertEqual(scores["base38"]["hits"], 722)
        self.assertEqual(scores["prior"]["hits"], 721)
        for field in ("gains", "losses"):
            for veto in ("support", "prior"):
                self.assertLessEqual(scores["both"][field], scores[veto][field])
                self.assertLessEqual(scores[veto][field], scores["base38"][field])
        for cost in (1, 1.7, 2):
            def objective(m):
                return (scores[m]["gains"] - cost * scores[m]["losses"], -scores[m]["losses"])
            self.assertEqual(agent.select(scores, cost), max(scores, key=objective))
        if is_course_snapshot():
            self.assertEqual(scores["support"]["hits"], 727)
            self.assertEqual(scores["both"]["losses"], 20)
            self.assertEqual(agent.select(scores, 1), "support")
            self.assertEqual(agent.select(scores, 2), "both")
            self.assertEqual(agent.select(scores, 1.7), "both")
        with self.assertRaises(ValueError):
            agent.select(scores, -1)

    def test_scoring_edges(self):
        beat = {"expert_peak": 400, "onset": 375, "offset": 410}
        for pos, ok in [(390, True), (410, True), (389, False), (-1, False)]:
            beat["x"] = pos
            self.assertEqual(agent.hit(beat, "x", 20), ok)
        beat.update(onset=395, x=390)
        self.assertFalse(agent.hit(beat, "x", 20))

    def test_adaptive_path(self):
        trial = dict(self.data[0])
        for name in agent.METHODS:
            trial[name] = trial["expert_peak"]
        trace, review, _ = agent.analyze(self.cards, self.bundle, [trial], 1)
        self.assertEqual([r[0] for r in review], ["A", "B"])
        self.assertFalse(any(r["tool"] == "expand" for r in trace))

    def test_cache_not_clobbered(self):
        old = agent.CACHE.read_bytes()
        with patch.object(europepmc, "search", side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                europepmc.refresh(agent.CACHE)
        self.assertEqual(agent.CACHE.read_bytes(), old)

    def test_doi_merge(self):
        sample = {"queries": {"x": {"hits": [
            {"id": "A", "doi": "10.123/XYZ"}, {"id": "B", "doi": "10.123/xyz"},
            {"id": "C", "doi": ""}]}}}
        self.assertEqual(len(agent.title_index(sample)), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
