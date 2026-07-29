from __future__ import annotations

import math
import unittest

from chromonic.chapter6_wlc_fixed_mass_reduction import (
    chapter6_one_high_fixed_mass_signed_projector_response,
    chapter6_transport_reduced_multiplier_bounds,
    evaluate_chapter6_wlc_one_high_fixed_mass_reduction,
)
from chromonic.chapter6_wlc_outward_length_tail import (
    chapter6_geometric_moment_tail,
)


class Chapter6WLCFixedMassReductionTests(unittest.TestCase):
    def test_signed_projector_response_matches_repeated_direction_identity(self):
        activity = 0.7
        density = 2.5
        reduced = 0.3
        multiplier = (0.1, -0.2, 0.4)
        endpoint = (1.0, -2.0, 3.0, -4.0)
        principal_fourth = 5.0

        response = chapter6_one_high_fixed_mass_signed_projector_response(
            activity_prefactor=activity,
            molecular_density=density,
            reduced_multiplier=reduced,
            reduced_multiplier_derivatives=multiplier,
            projector_endpoint_derivatives=endpoint,
            principal_fourth_derivative=principal_fourth,
        )

        ratio = math.exp(-reduced)
        moments = tuple(
            chapter6_geometric_moment_tail(ratio, 1, order)
            for order in range(4)
        )
        mu1, mu2, mu3 = multiplier
        p1, p2, p3, p4 = endpoint
        bracket = (
            p4 * moments[0]
            - 3.0 * mu1 * p3 * moments[1]
            + p2
            * (
                3.0 * mu1**2 * moments[2]
                - 3.0 * mu2 * moments[1]
            )
            + p1
            * (
                -mu3 * moments[1]
                + 3.0 * mu1 * mu2 * moments[2]
                - mu1**3 * moments[3]
            )
        )
        expected = principal_fourth - activity * bracket / density

        self.assertAlmostEqual(response, expected)

    def test_transports_source_cancellation_with_higher_derivative_bounds(self):
        transported = chapter6_transport_reduced_multiplier_bounds(
            source_reduced_multiplier_bounds=(0.1, 0.2, 0.3),
            energy_radius=0.05,
            multiplier_higher_derivative_bounds=(1.0, 2.0, 3.0),
            principal_higher_derivative_bounds=(4.0, 5.0, 6.0),
        )

        self.assertEqual(transported, (0.35, 0.55, 0.75))

    def test_matches_the_exact_one_high_third_derivative_product_rule(self):
        activity = 0.7
        density = 2.5
        reduced_gap = 0.3
        multiplier = (0.1, 0.2, 0.4)
        projector = (1.0, 2.0, 3.0, 4.0)
        transient = (0.5, 0.75, 1.0, 1.25)
        transient_decay = 0.6
        principal = 5.0
        target = 1.0e6

        result = evaluate_chapter6_wlc_one_high_fixed_mass_reduction(
            activity_prefactor=activity,
            molecular_density=density,
            reduced_multiplier_lower=reduced_gap,
            reduced_multiplier_derivative_bounds=multiplier,
            principal_fourth_derivative_bound=principal,
            projector_mixed_derivative_bounds=projector,
            transverse_mixed_derivative_prefactors=transient,
            transverse_decay_rate=transient_decay,
            mixed_fourth_response_target=target,
        )

        q = math.exp(-reduced_gap)
        qt = math.exp(-(reduced_gap + transient_decay))
        moments = tuple(
            chapter6_geometric_moment_tail(q, 1, order)
            for order in range(4)
        )
        transient_moments = tuple(
            chapter6_geometric_moment_tail(qt, 1, order)
            for order in range(4)
        )
        mu1, mu2, mu3 = multiplier
        expected_projector = activity / density * (
            projector[3] * moments[0]
            + 3.0 * mu1 * projector[2] * moments[1]
            + projector[1]
            * (
                3.0 * mu1**2 * moments[2]
                + 3.0 * mu2 * moments[1]
            )
            + projector[0]
            * (
                mu3 * moments[1]
                + 3.0 * mu1 * mu2 * moments[2]
                + mu1**3 * moments[3]
            )
        )
        expected_transient = activity / density * (
            transient[3] * transient_moments[0]
            + 3.0 * mu1 * transient[2] * transient_moments[1]
            + transient[1]
            * (
                3.0 * mu1**2 * transient_moments[2]
                + 3.0 * mu2 * transient_moments[1]
            )
            + transient[0]
            * (
                mu3 * transient_moments[1]
                + 3.0 * mu1 * mu2 * transient_moments[2]
                + mu1**3 * transient_moments[3]
            )
        )

        self.assertTrue(result.closed)
        self.assertAlmostEqual(
            result.projector_shape_fourth_bound,
            expected_projector,
        )
        self.assertAlmostEqual(
            result.transverse_shape_fourth_bound,
            expected_transient,
        )
        self.assertAlmostEqual(
            result.total_fourth_bound,
            principal + expected_projector + expected_transient,
        )
        self.assertFalse(result.fixed_mass_tensor_certified)

    def test_zero_transient_prefactors_leave_a_conditional_positive_budget(self):
        result = evaluate_chapter6_wlc_one_high_fixed_mass_reduction(
            activity_prefactor=math.exp(-0.3),
            molecular_density=2.745984325468291,
            reduced_multiplier_lower=0.1747148367922813,
            reduced_multiplier_derivative_bounds=(
                0.0652786782606,
                0.068840731012,
                0.1289329849,
            ),
            principal_fourth_derivative_bound=898.320411591799,
            projector_mixed_derivative_bounds=(
                1.049423774084733,
                6.222073987836482,
                55.33637458882103,
                656.1829937778383,
            ),
            transverse_mixed_derivative_prefactors=(0.0, 0.0, 0.0, 0.0),
            transverse_decay_rate=0.5476035923576162,
            mixed_fourth_response_target=2701.73608171408,
        )

        self.assertTrue(result.conditional_budget_positive)
        self.assertGreater(result.remaining_transverse_allowance, 758.0)
        self.assertLess(result.remaining_transverse_allowance, 759.0)
        self.assertFalse(result.transverse_semigroup_certified)
        self.assertFalse(result.fixed_mass_tensor_certified)

    def test_rejects_a_nondecaying_length_sum(self):
        with self.assertRaisesRegex(ValueError, "reduced_multiplier_lower"):
            evaluate_chapter6_wlc_one_high_fixed_mass_reduction(
                activity_prefactor=1.0,
                molecular_density=1.0,
                reduced_multiplier_lower=0.0,
                reduced_multiplier_derivative_bounds=(1.0, 1.0, 1.0),
                principal_fourth_derivative_bound=1.0,
                projector_mixed_derivative_bounds=(1.0, 1.0, 1.0, 1.0),
                transverse_mixed_derivative_prefactors=(1.0, 1.0, 1.0, 1.0),
                transverse_decay_rate=1.0,
                mixed_fourth_response_target=1.0,
            )
