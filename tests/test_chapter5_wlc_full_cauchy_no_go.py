from __future__ import annotations

import unittest

from chromonic.chapter5_wlc_full_cauchy_no_go import (
    evaluate_chapter5_wlc_full_cauchy_no_go,
)


class Chapter5WLCFullCauchyNoGoTests(unittest.TestCase):
    def test_certifies_the_complete_p18_cauchy_route_is_over_budget(self):
        result = evaluate_chapter5_wlc_full_cauchy_no_go(
            activity_prefactor=1.0,
            molecular_density=2.365513476625477,
            reduced_multiplier_lower=0.3700150329317,
            reduced_multiplier_derivative_bounds=(
                0.6011916217398241,
                3.811897983345646,
                13.974523114321753,
            ),
            high_interaction_embedding=0.5202653107688694,
            full_interaction_embedding=1.927625579144212,
            uniform_spectral_gap_lower=1.126748413242548,
            fourth_response_budget=42744.4924770529,
            partition_count=256,
            analytic_fraction_cover_upper=0.216,
        )

        self.assertTrue(result.closed)
        self.assertTrue(result.positive_decay_domain_covered)
        self.assertTrue(result.interval_monotonicity_closed)
        self.assertGreater(result.transverse_fourth_uniform_lower, 350000.0)
        self.assertGreater(result.minimum_budget_excess, 300000.0)
        self.assertGreater(result.minimizing_interval_lower, 0.18)
        self.assertLess(result.minimizing_interval_upper, 0.19)
        self.assertFalse(result.high_sector_certified)
        self.assertFalse(result.continuum_source_enclosed)
        self.assertFalse(result.continuum_coercivity)

    def test_does_not_claim_exclusion_when_the_budget_is_not_exceeded(
        self,
    ):
        result = evaluate_chapter5_wlc_full_cauchy_no_go(
            activity_prefactor=1.0,
            molecular_density=2.365513476625477,
            reduced_multiplier_lower=0.3700150329317,
            reduced_multiplier_derivative_bounds=(0.0, 0.0, 0.0),
            high_interaction_embedding=0.5202653107688694,
            full_interaction_embedding=1.927625579144212,
            uniform_spectral_gap_lower=1.126748413242548,
            fourth_response_budget=1.0e6,
            partition_count=256,
            analytic_fraction_cover_upper=0.216,
        )

        self.assertFalse(result.proof_route_excluded)
        self.assertFalse(result.closed)
        self.assertLess(result.minimum_budget_excess, 0.0)

    def test_rejects_a_cover_that_stops_inside_the_positive_decay_domain(self):
        with self.assertRaisesRegex(ValueError, "positive-decay domain"):
            evaluate_chapter5_wlc_full_cauchy_no_go(
                activity_prefactor=1.0,
                molecular_density=2.0,
                reduced_multiplier_lower=0.3,
                reduced_multiplier_derivative_bounds=(1.0, 1.0, 1.0),
                high_interaction_embedding=0.5,
                full_interaction_embedding=1.5,
                uniform_spectral_gap_lower=1.0,
                fourth_response_budget=100.0,
                partition_count=32,
                analytic_fraction_cover_upper=0.2,
            )

    def test_refining_the_partition_does_not_weaken_the_lower_bound(self):
        common = dict(
            activity_prefactor=1.0,
            molecular_density=2.365513476625477,
            reduced_multiplier_lower=0.3700150329317,
            reduced_multiplier_derivative_bounds=(0.0, 0.0, 0.0),
            high_interaction_embedding=0.5202653107688694,
            full_interaction_embedding=1.927625579144212,
            uniform_spectral_gap_lower=1.126748413242548,
            fourth_response_budget=42744.4924770529,
            analytic_fraction_cover_upper=0.216,
        )

        coarse = evaluate_chapter5_wlc_full_cauchy_no_go(
            **common,
            partition_count=64,
        )
        fine = evaluate_chapter5_wlc_full_cauchy_no_go(
            **common,
            partition_count=256,
        )

        self.assertGreaterEqual(
            fine.transverse_fourth_uniform_lower,
            coarse.transverse_fourth_uniform_lower,
        )

    def test_validates_partition_count(self):
        with self.assertRaisesRegex(TypeError, "partition_count"):
            evaluate_chapter5_wlc_full_cauchy_no_go(
                activity_prefactor=1.0,
                molecular_density=2.0,
                reduced_multiplier_lower=0.3,
                reduced_multiplier_derivative_bounds=(1.0, 1.0, 1.0),
                high_interaction_embedding=0.5,
                full_interaction_embedding=1.5,
                uniform_spectral_gap_lower=1.0,
                fourth_response_budget=100.0,
                partition_count=True,
                analytic_fraction_cover_upper=0.216,
            )


if __name__ == "__main__":
    unittest.main()
