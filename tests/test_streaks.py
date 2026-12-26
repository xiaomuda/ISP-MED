"""Ensure an unscored beat, a correct decision or a new record breaks an error run."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from streaks import spans


class StreakChecks(unittest.TestCase):
    def test_missing_index_is_not_a_continuation(self):
        self.assertEqual(spans({(9, 5), (9, 2), (9, 4), (9, 1)}), [[9, 1, 2], [9, 4, 5]])
        self.assertEqual(spans(set()), [])

    def test_no_continuation_across_records(self):
        self.assertEqual(spans({(2, 0), (3, 1), (3, 2)}), [[2, 0, 0], [3, 1, 2]])


if __name__ == "__main__":
    unittest.main()
