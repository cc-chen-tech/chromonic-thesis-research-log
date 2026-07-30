from __future__ import annotations

import unittest

from chromonic.chapter5_wlc_multihigh_cauchy_no_go import (
    evaluate_chapter5_wlc_multihigh_cauchy_no_go,
)


class Chapter5WLCMultiHighCauchyNoGoTests(unittest.TestCase):
    def test_excludes_two_and_three_high_but_fails_closed_for_four_high(self):
        targets = {
            2: 57082.44717319766,
            3: 126443.7113865781,
            4: 457379.03338496597,
        }
        results = tuple(
            evaluate_chapter5_wlc_multihigh_cauchy_no_go(
                high_multiplicity=multiplicity,
                activity_prefactor=1.0,
                molecular_density=2.365513476625477,
                reduced_multiplier_lower=0.3700150329317,
                full_interaction_embedding=1.927625579144212,
                uniform_spectral_gap_lower=1.126748413242548,
                maximum_normalized_response_constant=target,
                partition_count=256,
                analytic_fraction_cover_upper=0.216,
            )
            for multiplicity, target in targets.items()
        )

        self.assertTrue(results[0].closed)
        self.assertTrue(results[1].closed)
        self.assertFalse(results[2].closed)
        self.assertTrue(results[0].proof_route_excluded)
        self.assertTrue(results[1].proof_route_excluded)
        self.assertFalse(results[2].proof_route_excluded)
        self.assertTrue(
            all(result.positive_decay_domain_covered for result in results)
        )
        self.assertGreater(results[0].minimum_target_ratio, 5.0)
        self.assertGreater(results[1].minimum_target_ratio, 1.3)
        self.assertLess(results[2].minimum_target_ratio, 1.0)
        self.assertGreater(
            results[0].normalized_fourth_uniform_lower,
            results[1].normalized_fourth_uniform_lower,
        )
        self.assertGreater(
            results[1].normalized_fourth_uniform_lower,
            results[2].normalized_fourth_uniform_lower,
        )
        self.assertTrue(
            all(not result.multihigh_sector_certified for result in results)
        )

    def test_fails_closed_when_the_target_is_deliberately_large(self):
        result = evaluate_chapter5_wlc_multihigh_cauchy_no_go(
            high_multiplicity=4,
            activity_prefactor=1.0,
            molecular_density=2.365513476625477,
            reduced_multiplier_lower=0.3700150329317,
            full_interaction_embedding=1.927625579144212,
            uniform_spectral_gap_lower=1.126748413242548,
            maximum_normalized_response_constant=1.0e6,
            partition_count=256,
            analytic_fraction_cover_upper=0.216,
        )

        self.assertFalse(result.proof_route_excluded)
        self.assertFalse(result.closed)
        self.assertLess(result.minimum_target_ratio, 1.0)

    def test_rejects_an_invalid_high_multiplicity(self):
        with self.assertRaisesRegex(ValueError, "two through four"):
            evaluate_chapter5_wlc_multihigh_cauchy_no_go(
                high_multiplicity=1,
                activity_prefactor=1.0,
                molecular_density=2.0,
                reduced_multiplier_lower=0.3,
                full_interaction_embedding=1.5,
                uniform_spectral_gap_lower=1.0,
                maximum_normalized_response_constant=100.0,
            )


if __name__ == "__main__":
    unittest.main()
