"""Regression checks for P-peak decisions and U-Net event matching, without PyTorch."""
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import fusion
import v1_gate as gate
from unet_snapshot import is_course_snapshot


def proposal(original, guide, valley):
    # The frozen pool stores negative prominence to make sorting ascending.
    return gate.propose(original, guide, [("peak", -0.12, original), ("trough", -0.09, valley)])


class GateTests(unittest.TestCase):
    def test_40_ms_radius_and_10_ms_improvement_are_inclusive(self):
        # The two distances to II are 25 and 20 samples, i.e. 50 and 40 ms.
        p, q, features = proposal(525, 500, 520)
        self.assertEqual((p, q), (525, 520))
        self.assertEqual(features[-2:], [40, 50])
        self.assertEqual(proposal(524, 500, 520), (524, 524, None))  # improvement 8 ms
        self.assertEqual(proposal(530, 500, 521), (530, 530, None))  # distance 42 ms

    def test_missing_guide_or_empty_pool_keeps_original(self):
        self.assertEqual(gate.propose(519, -1, [("trough", -0.2, 501)]), (519, 519, None))
        self.assertEqual(gate.propose(519, 500, []), (519, 519, None))
        self.assertEqual(gate.propose(-1, 500, []), (-1, -1, None))

    def test_missing_original_can_only_be_filled_inside_radius(self):
        for sample, expected in [(480, 480), (479, -1)]:
            item = gate.propose(-1, 500, [("trough", -0.2, sample)])
            self.assertEqual(gate.threshold_choice(item, math.inf), expected)

    def test_candidate_budget_keeps_three_peaks_and_one_valley(self):
        candidates = [("peak", -0.1, 500), ("peak", -0.4, 540), ("peak", -0.3, 539),
                      ("peak", -0.2, 536), ("trough", -0.4, 507), ("trough", -0.1, 501)]
        self.assertEqual(gate.propose(540, 500, candidates)[1], 507)

    def test_threshold_uses_absolute_original_lag(self):
        for p, expected in [(481, 500), (482, 482), (518, 518), (519, 500)]:
            self.assertEqual(gate.threshold_choice(proposal(p, 500, 500), 38), expected)

    def test_threshold_ties_prefer_conservative_option(self):
        ref = dict(reference_peak_lo=500, reference_peak_hi=500, reference_on=460, reference_off=540)
        # Every finite threshold up through 38 ms succeeds. Keep the largest.
        self.assertEqual(gate.fit_threshold([0], {0: proposal(519, 500, 500)}, {0: ref}), 38)
        # If all choices, including no replacement, tie, keep no replacement.
        self.assertEqual(gate.fit_threshold([0], {0: (500, 500, None)}, {0: ref}), math.inf)

    def test_peak_hit_is_clipped_to_reference_interval_and_scoring_domain(self):
        ref = dict(reference_peak_lo=380, reference_peak_hi=380, reference_on=350, reference_off=390)
        self.assertTrue(gate.hit(ref, 375, 20))
        self.assertFalse(gate.hit(ref, 374, 20))
        self.assertTrue(gate.hit(ref, 390, 20))
        self.assertFalse(gate.hit(ref, 391, 40))
        self.assertFalse(gate.hit(ref, -1, 20))


class FusionTests(unittest.TestCase):
    def test_same_interval_start_inclusive_end_exclusive_and_units(self):
        key = (gate.CHECK, "10", "0")
        proposals = {key: proposal(525, 500, 505)}
        # II time 1000 ms and candidate time 1010 ms must share one P segment.
        for intervals, expected in [([(1000, 1011)], 505), ([(1000, 1010)], 525),
                                    ([(1001, 1011)], 525), ([(500, 506)], 525),
                                    ([(990, 1002), (1008, 1020)], 525), ([], 525)]:
            with self.subTest(intervals=intervals):
                choice = fusion.predict(proposals, {key: 500}, {"10": intervals}, 38)[key]
                self.assertEqual(choice, (525, 505, expected, 505, expected))

    def test_history_uses_raw_lags_and_never_crosses_records(self):
        # Four beats in numeric time order. A 10 ms deviation remains stable.
        ks = [(gate.CHECK, "23", str(i)) for i in (7, 8, 9, 10, 11)]
        other = (gate.CHECK, "24", "1")
        ps = {k: proposal(p, 500, 500) for k, p in zip(ks, (520, 520, 520, 525, 526))}
        ps[other] = proposal(520, 500, 500)
        out = fusion.predict(dict(reversed(list(ps.items()))), dict.fromkeys(ps, 500),
                             {"23": [(900, 1100)], "24": [(900, 1100)]}, 38)
        self.assertEqual([out[k][3] for k in ks], [500, 500, 500, 525, 500])
        self.assertEqual(out[ks[3]][4], 525)
        self.assertEqual(out[other][3:], (500, 500))

    def test_missing_guide_or_original_resets_history(self):
        ks = [(gate.CHECK, "27", str(i)) for i in range(5)]
        for missing in ("guide", "original"):
            ps = dict.fromkeys(ks, proposal(520, 500, 500))
            gs = dict.fromkeys(ks, 500)
            if missing == "guide":
                gs[ks[3]] = -1
                ps[ks[3]] = (520, 520, None)
            else:
                ps[ks[3]] = (-1, 500, None)
            out = fusion.predict(ps, gs, {"27": [(900, 1100)]}, 38)
            self.assertEqual(out[ks[4]][3:], (500, 500))


class BoundaryTests(unittest.TestCase):
    def test_149_ms_matches_and_150_ms_does_not(self):
        refs = [[(kind, 500, 700) for kind in range(3)]]
        predictions = [[(kind, 649, 850) for kind in range(3)]]
        self.assertEqual(fusion.boundary_metrics(predictions, refs, 150), [1., 0.] * 3)

    def test_each_reference_matches_only_once(self):
        refs = [[(kind, 500, 700) for kind in range(3)]]
        predictions = [refs[0] + [(0, 501, 701)]]
        self.assertEqual(fusion.boundary_metrics(predictions, refs, 150), [2/3, 2/3, 1, 1, 1, 1])

    def test_zero_prediction_time_is_not_a_match(self):
        refs = [[(kind, 5, 80) for kind in range(3)]]
        predictions = [[(kind, 0, 80) for kind in range(3)]]
        self.assertEqual(fusion.boundary_metrics(predictions, refs, 150), [0., 1.] * 3)


class ResultChecks(unittest.TestCase):
    def test_recount_scored_beats_and_paired_changes(self):
        with (ROOT / "results" / "fusion_points.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
        self.assertEqual(len(rows), 995)
        self.assertEqual(len({(r["record"], r["context"]) for r in rows}), 995)
        self.assertEqual(len({r["record"] for r in rows}), 125)
        # Independently check the interval veto in the current model's own time base.
        batch = json.loads((ROOT / "results" / "unet_segments.json").read_text(encoding="utf-8"))
        intervals = {int(rid): [(a, b) for kind, a, b in segs if kind == 0]
                     for rid, segs in zip(batch["records"], batch["whole"], strict=True)}
        for r in rows:
            p, q, g = r["V1_original"], r["base38"], r["II_sample"]
            supported = any(a <= 2 * g < b and a <= 2 * q < b for a, b in intervals[r["record"]])
            self.assertEqual(r["support"], q if supported else p)
            self.assertIn(r["prior"], (p, q))
            self.assertEqual(r["both"], r["prior"] if supported else p)
        reference_run = is_course_snapshot()
        for ms, expected in [(20, [538, 722, 727, 721, 720]), (40, [626, 827, 827, 824, 819])]:
            # Use the exported coordinates directly, independently of v1_gate.hit().
            successes = [{i for i, r in enumerate(rows) if 375 <= r[field] <= 4625
                          and r["onset"] <= r[field] <= r["offset"]
                          and abs(r[field] - r["expert_peak"]) * 2 <= ms}
                         for field in ("V1_original", "base38", "support", "prior", "both")]
            for i in (0, 1, 3):
                self.assertEqual(len(successes[i]), expected[i])
            if reference_run:
                self.assertEqual([len(group) for group in successes], expected)
            if ms == 20:
                original, simple, protected = successes[:3]
                self.assertEqual((len(simple - original), len(original - simple)), (231, 47))
                if reference_run:
                    self.assertEqual((len(protected - simple), len(simple - protected)), (17, 12))

    def test_recompute_two_six_boundary_means(self):
        batch = json.loads((ROOT / "results" / "unet_segments.json").read_text(encoding="utf-8"))
        self.assertEqual(len(set(batch["records"])), 140)
        for mode, expected in [("masked", "96.89%"), ("whole", "83.74%")]:
            self.assertEqual(len(batch[mode]), len(batch["targets"]))
            self.assertEqual(len(batch[mode]), 140)
            scores = fusion.boundary_metrics(batch[mode], batch["targets"], 150)
            self.assertEqual(len(scores), 6)
            self.assertTrue(all(0 <= value <= 1 for value in scores))
            if is_course_snapshot():
                self.assertEqual(f"{mean(scores):.2%}", expected)


if __name__ == "__main__":
    unittest.main()
