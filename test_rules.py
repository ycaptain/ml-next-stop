"""Small synthetic checks. No downloads or fitting."""

import unittest
import duckdb
from history import rules
from june import correct, leave_out
from retune import select
import numpy as np
from train import baselines, split, features
from followup import lookup


class Rules(unittest.TestCase):
    def test_fallback(self):
        a = dict(
            orig=[1, 1, 1, 3],
            dest=[2, 2, 2, 4],
            duration=[70, 70, 90, 70],
            y=np.array([2.0, 4.0, 12.0, 20.0]),
        )
        b = dict(
            orig=[1, 1, 2], dest=[2, 2, 1], duration=[70, 80, 70], delay=np.zeros(3)
        )
        baseline = baselines(a, b)
        est, count = lookup(a, b, baseline["pair_median"])
        np.testing.assert_array_equal(count, [2, 0, 0])
        np.testing.assert_allclose(est, [3, 4, 8])
        np.testing.assert_array_equal(
            np.where(count == 0, [9, 10, 11], est), [3, 10, 11]
        )

    def test_runtime_fallback_and_unseen_pair(self):
        with duckdb.connect() as db:
            db.execute("create table history(orig int,dest int,duration int,y double)")
            db.execute("insert into history values(1,2,70,10),(1,2,90,-20),(3,4,65,1)")
            q = rules(
                db,
                dict(
                    row_id=np.arange(3),
                    orig=np.array([1, 1, 2]),
                    dest=np.array([2, 2, 1]),
                    duration=np.array([70, 85, 70]),
                ),
            )
            np.testing.assert_array_equal(q["original"], [10, -5, 1])
            np.testing.assert_array_equal(q["runtime_fallback"], [10, -10, 1])
            np.testing.assert_array_equal(q["new_pair"], [False, False, True])

    def test_bounded_correction(self):
        d = np.array([3.0, 34.0, -29.0, 5.0])
        r = np.array([107.0, -47.0, -31.0, 5.0])
        np.testing.assert_array_equal(correct(d, r, 60), [63.0, -26.0, -31.0, 5.0])
        np.testing.assert_array_equal(correct(d, r, 0), d)
        np.testing.assert_array_equal(correct(d, r, None), r)

    def test_delete_whole_direction(self):
        b = {"orig": [1, 1, 2, 3], "dest": [2, 2, 1, 4]}
        v = leave_out(b, np.array([5.0, 7.0, -1.0, 3.0]))
        self.assertEqual(v["pairs"], 3)
        self.assertEqual(v["minimum"], 1.0)
        self.assertEqual(v["maximum"], 5.0)

    def test_common_epoch(self):
        # Fold minima disagree. The middle epoch has the best mean.
        r = select([[[0, 2, 6]], [[6, 2, 0]]])
        self.assertEqual(r["epochs"], 2)
        self.assertEqual(r["validation"], 2.0)

    def test_strict_cutoff(self):
        a = dict(
            day=np.array([1, 1, 1]), od=np.array([1, 2, 3]), oa=np.array([6, 7, 8])
        )
        b = dict(day=np.array([2]), od=np.array([7]), oa=np.array([9]))
        kept, n = split([a], b)
        self.assertEqual(n, 2)
        np.testing.assert_array_equal(kept["oa"], [6])

    def test_features_ignore_future_and_unknown_stations(self):
        a = dict(
            pd=np.array(["2025-01-01", "2025-01-02"], dtype="datetime64[s]"),
            delay=[1, 2],
            duration=[90, 100],
            orig=[1, 2],
            dest=[2, 3],
            y=[20, 30],
        )
        b = dict(a, orig=[9, 10], dest=[11, 12])
        x, z = features(a, b)
        _, changed = features(a, dict(b, y=[9999, -9999]))
        np.testing.assert_array_equal(z.toarray(), changed.toarray())
        self.assertEqual(z[:, 6:].nnz, 0)
        self.assertEqual(x.shape[1], 10)


if __name__ == "__main__":
    unittest.main()
