from __future__ import annotations

from fractions import Fraction
import math
import unittest

from chromonic import chapter6_wlc_arb_p2_segment as segment_module
from chromonic.chapter6_wlc_arb_block_jet import chapter6_arb_backend_available
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_p2_jet,
)
from chromonic.chapter6_wlc_arb_p2_segment import (
    Chapter6ArbP2SegmentCell,
    evaluate_chapter6_arb_p2_segment_cell,
    evaluate_chapter6_arb_p2_segment_tube,
)


@unittest.skipUnless(
    chapter6_arb_backend_available(),
    "python-flint is not installed",
)
class Chapter6ArbP2SegmentCellTests(unittest.TestCase):
    def test_outward_float_upper_contains_exact_arb_upper(self) -> None:
        from flint import arb

        helper = getattr(segment_module, "_outward_float_upper", None)
        self.assertIsNotNone(helper)
        exact_upper = (arb(1) / 3).upper()
        outward = helper(exact_upper)
        midpoint, radius, exponent = exact_upper.mid_rad_10exp()
        decimal_upper = int(midpoint) + int(radius)
        exponent = int(exponent)
        rational_upper = (
            Fraction(decimal_upper * 10**exponent)
            if exponent >= 0
            else Fraction(decimal_upper, 10 ** (-exponent))
        )

        self.assertGreaterEqual(Fraction.from_float(outward), rational_upper)

    def test_scalar_parameter_family_closes_interval_newton_cell(self) -> None:
        activity = 0.7
        lambda_center = 0.8
        ratio = math.exp(-lambda_center)
        target = activity * ratio / (1.0 - ratio) ** 2
        result = evaluate_chapter6_arb_p2_segment_cell(
            generator=((0.0,),),
            p2_gaunt_matrix=((1.0,),),
            interaction_weight=0.04,
            activity_prefactor=activity,
            target_molecular_density=target,
            coordinate_lower=-0.01,
            coordinate_upper=0.01,
            lambda_predictor=lambda_center,
            lambda_domain_radius=0.01,
            spectral_gap_lower=0.79,
            length_cutoff=80,
            precision_bits=128,
        )

        self.assertIsInstance(result, Chapter6ArbP2SegmentCell)
        self.assertTrue(result.lambda_interval_newton_enclosed)
        self.assertGreater(float(result.susceptibility_ball.lower()), 0.0)
        self.assertTrue(all(result.mass_residuals_enclosed))
        self.assertTrue(result.p2_segment_cell_certified)
        self.assertTrue(result.closed)
        self.assertFalse(result.finite_low_tensor_certified)
        self.assertFalse(result.continuum_source_enclosed)

    def test_segment_cell_rejects_invalid_coordinate_order(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive width"):
            evaluate_chapter6_arb_p2_segment_cell(
                generator=((0.0,),),
                p2_gaunt_matrix=((1.0,),),
                interaction_weight=0.04,
                activity_prefactor=0.7,
                target_molecular_density=1.0,
                coordinate_lower=0.01,
                coordinate_upper=-0.01,
                lambda_predictor=0.8,
                lambda_domain_radius=0.01,
                spectral_gap_lower=0.79,
            )

    def test_scalar_full_tube_closes_adjacent_cover_only(self) -> None:
        activity = 0.7
        lambda_center = 0.8
        ratio = math.exp(-lambda_center)
        target = activity * ratio / (1.0 - ratio) ** 2
        center = evaluate_chapter6_arb_fixed_mass_p2_jet(
            generator=((0.0,),),
            p2_gaunt_matrix=((1.0,),),
            interaction_weight=0.04,
            lambda_effective=lambda_center,
            activity_prefactor=activity,
            target_molecular_density=target,
            spectral_gap_lower=0.79,
            length_cutoff=80,
            precision_bits=128,
        )

        result = evaluate_chapter6_arb_p2_segment_tube(
            center_jet=center,
            generator=((0.0,),),
            p2_gaunt_matrix=((1.0,),),
            interaction_weight=0.04,
            activity_prefactor=activity,
            working_energy_radius=0.01,
            working_spectral_gap_lower=0.77,
            outward_tensor_variation_allowance=1.0,
            cell_count=4,
            length_cutoff=80,
            precision_bits=128,
        )

        self.assertTrue(result.segment_cover_closed)
        self.assertTrue(result.every_cell_certified)
        self.assertTrue(result.p2_segment_tube_enclosed)
        self.assertTrue(result.closed)
        self.assertEqual(result.cells[0].coordinate_lower, -0.01)
        self.assertEqual(result.cells[-1].coordinate_upper, 0.01)
        for left, right in zip(result.cells[:-1], result.cells[1:]):
            self.assertEqual(left.coordinate_upper, right.coordinate_lower)
        self.assertFalse(result.source_specific_p2_segment_certified)
        self.assertFalse(result.source_specific_p2_certified)
        self.assertFalse(result.finite_low_tensor_certified)
        self.assertFalse(result.continuum_source_enclosed)


if __name__ == "__main__":
    unittest.main()
