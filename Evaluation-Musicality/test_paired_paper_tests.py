"""Independent checks of the statistical calculations used in the paper."""
import itertools
import unittest

import numpy as np
from scipy.stats import permutation_test

from paired_paper_tests import bootstrap_ratio_ci, exact_signflip_p, holm


class PairedPaperTests(unittest.TestCase):
    def test_known_exact_probabilities_and_ties(self):
        self.assertEqual(exact_signflip_p([1., 2., 3.], 'greater'), 1 / 8)
        self.assertEqual(exact_signflip_p([1., 2., 3.]), 2 / 8)
        self.assertEqual(exact_signflip_p([0., 0., 0.]), 1.)
        self.assertEqual(exact_signflip_p([1., -1., 0.]), 1.)

    def test_against_scipy_exact_paired_permutation(self):
        values = np.array([0.2, -1.1, 0.4, 2., 0.])
        for alternative in ('greater', 'two-sided'):
            reference = permutation_test((values,), np.mean, permutation_type='samples',
                                         n_resamples=np.inf, alternative=alternative)
            self.assertAlmostEqual(exact_signflip_p(values, alternative), reference.pvalue)

    def test_song_cluster_flip_keeps_all_clips_together(self):
        # Each pair belongs to one song: only 2^3, not 2^6, label assignments.
        clips = [[2., -1.], [-3., 2.], [1., 2.]]
        observed = abs(sum(map(sum, clips)))
        totals = [sum(sign * sum(song) for sign, song in zip(signs, clips))
                  for signs in itertools.product((-1, 1), repeat=len(clips))]
        expected = sum(abs(t) >= observed for t in totals) / len(totals)
        self.assertEqual(exact_signflip_p(list(map(sum, clips))), expected)

    def test_bootstrap_preserves_clip_weighted_estimand(self):
        # Song sizes differ, so equal-song means would produce a different CI.
        indices = np.array([[0, 0], [0, 1], [1, 1]])
        expected = np.quantile([2., 3.5, 4.], [.025, .975])
        np.testing.assert_allclose(bootstrap_ratio_ci([2., 12.], [1., 3.], indices), expected)

    def test_holm_known_family(self):
        np.testing.assert_allclose(holm([.01, .04, .03, .2]), [.04, .09, .09, .2])

    def test_invalid_signflip_inputs_fail(self):
        for values in ([], [np.nan], [[1., 2.]]):
            with self.assertRaises(ValueError):
                exact_signflip_p(values)


if __name__ == '__main__':
    unittest.main()
