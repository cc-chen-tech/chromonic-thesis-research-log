from __future__ import annotations

import math
import unittest

from chromonic import chapter6_wlc_arb_fixed_mass_p2 as fixed_mass_module
from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_arb_backend_available,
    chapter6_enclose_binary64,
    evaluate_chapter6_arb_matrix_exponential_jet,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    Chapter6ArbFiniteLengthMassJet,
    Chapter6ArbFixedMassP2Jet,
    Chapter6ArbMassJetTail,
    Chapter6ArbP2CenterFourthResponse,
    _arb_row_sum_norm_bound,
    evaluate_chapter6_arb_finite_length_mass_jet,
    evaluate_chapter6_arb_fixed_mass_p2_jet,
    evaluate_chapter6_arb_mass_jet_tail,
    evaluate_chapter6_arb_p2_center_fourth_response,
)


@unittest.skipUnless(
    chapter6_arb_backend_available(),
    "python-flint is not installed",
)
class Chapter6ArbFiniteLengthMassJetTests(unittest.TestCase):
    def test_scalar_mass_jet_matches_direct_finite_sum(self) -> None:
        base = -0.3
        direction = 0.2
        activity = 0.7
        maximum_length = 12
        unit = evaluate_chapter6_arb_matrix_exponential_jet(
            (
                ((base,),),
                ((direction,),),
                ((0.0,),),
                ((0.0,),),
                ((0.0,),),
            ),
            contour_length=1.0,
            precision_bits=128,
        )

        result = evaluate_chapter6_arb_finite_length_mass_jet(
            unit.coefficient_blocks,
            activity_ball=chapter6_enclose_binary64(activity),
            maximum_length=maximum_length,
        )

        self.assertIsInstance(result, Chapter6ArbFiniteLengthMassJet)
        for order, coefficient in enumerate(result.mass_coefficient_balls):
            expected = sum(
                activity
                * n
                * math.exp(n * base)
                * (n * direction) ** order
                / math.factorial(order)
                for n in range(1, maximum_length + 1)
            )
            self.assertTrue(coefficient.contains(expected))
            expected_aggregate = sum(
                activity
                * math.exp(n * base)
                * (n * direction) ** order
                / math.factorial(order)
                for n in range(1, maximum_length + 1)
            )
            self.assertTrue(
                result.aggregate_coefficient_balls[order].contains(expected_aggregate)
            )
        expected_susceptibility = sum(
            activity * n**2 * math.exp(n * base) for n in range(1, maximum_length + 1)
        )
        self.assertTrue(result.susceptibility_ball.contains(expected_susceptibility))
        self.assertGreater(float(result.susceptibility_ball.lower()), 0.0)
        self.assertTrue(result.recurrence_closed)
        self.assertTrue(result.susceptibility_positive)
        self.assertTrue(result.closed)
        self.assertFalse(result.p2_fixed_mass_multiplier_jet_enclosed)
        self.assertFalse(result.finite_length_interval_certified)

    def test_matrix_recurrence_matches_direct_length_exponentials(self) -> None:
        base = ((-0.2, 0.1), (0.1, -0.4))
        direction = ((0.05, -0.03), (-0.03, 0.02))
        activity = 0.6
        maximum_length = 3
        zero = ((0.0, 0.0), (0.0, 0.0))
        unit = evaluate_chapter6_arb_matrix_exponential_jet(
            (base, direction, zero),
            contour_length=1.0,
            precision_bits=128,
        )
        result = evaluate_chapter6_arb_finite_length_mass_jet(
            unit.coefficient_blocks,
            activity_ball=chapter6_enclose_binary64(activity),
            maximum_length=maximum_length,
        )

        direct = [0.0, 0.0, 0.0]
        for n in range(1, maximum_length + 1):
            length_jet = evaluate_chapter6_arb_matrix_exponential_jet(
                (base, direction, zero),
                contour_length=float(n),
                precision_bits=128,
            )
            for order in range(3):
                direct[order] += (
                    activity
                    * n
                    * float(length_jet.coefficient_blocks[order][0, 0].mid())
                )
        for order in range(3):
            self.assertTrue(
                result.mass_coefficient_balls[order].contains(direct[order])
            )

    def test_finite_mass_jet_rejects_invalid_controls(self) -> None:
        from flint import arb, arb_mat

        block = arb_mat([[arb(1)]])
        activity = arb(1)
        invalid_controls = (
            (0, ValueError),
            (True, TypeError),
            (2.5, TypeError),
        )
        for maximum_length, error in invalid_controls:
            with self.subTest(maximum_length=maximum_length):
                with self.assertRaises(error):
                    evaluate_chapter6_arb_finite_length_mass_jet(
                        (block,),
                        activity_ball=activity,
                        maximum_length=maximum_length,
                    )

    def test_binary_finite_sum_matches_scalar_closed_form(self) -> None:
        base = -0.3
        direction = 0.2
        activity = 0.7
        maximum_length = 200
        unit = evaluate_chapter6_arb_matrix_exponential_jet(
            (
                ((base,),),
                ((direction,),),
                ((0.0,),),
                ((0.0,),),
                ((0.0,),),
            ),
            contour_length=1.0,
            precision_bits=128,
        )
        result = fixed_mass_module.evaluate_chapter6_arb_finite_length_mass_jet_binary(
            unit.coefficient_blocks,
            activity_ball=chapter6_enclose_binary64(activity),
            maximum_length=maximum_length,
            base_transfer_positive_definite=True,
        )

        for order, coefficient in enumerate(result.mass_coefficient_balls):
            expected = sum(
                activity
                * n
                * math.exp(n * base)
                * (n * direction) ** order
                / math.factorial(order)
                for n in range(1, maximum_length + 1)
            )
            self.assertTrue(coefficient.contains(expected))
        self.assertTrue(result.closed)

    def test_binary_finite_sum_overlaps_direct_matrix_recurrence(self) -> None:
        from flint import arb

        base = ((-0.2, 0.1), (0.1, -0.4))
        direction = ((0.05, -0.03), (-0.03, 0.02))
        zero = ((0.0, 0.0), (0.0, 0.0))
        unit = evaluate_chapter6_arb_matrix_exponential_jet(
            (base, direction, zero),
            contour_length=1.0,
            precision_bits=128,
        )
        activity = arb(0.6)
        direct = evaluate_chapter6_arb_finite_length_mass_jet(
            unit.coefficient_blocks,
            activity_ball=activity,
            maximum_length=40,
        )
        binary = fixed_mass_module.evaluate_chapter6_arb_finite_length_mass_jet_binary(
            unit.coefficient_blocks,
            activity_ball=activity,
            maximum_length=40,
            base_transfer_positive_definite=True,
        )

        for left, right in zip(
            binary.aggregate_coefficient_balls,
            direct.aggregate_coefficient_balls,
        ):
            self.assertTrue(left.overlaps(right))
        for left, right in zip(
            binary.mass_coefficient_balls,
            direct.mass_coefficient_balls,
        ):
            self.assertTrue(left.overlaps(right))
        self.assertTrue(binary.susceptibility_ball.overlaps(direct.susceptibility_ball))


@unittest.skipUnless(
    chapter6_arb_backend_available(),
    "python-flint is not installed",
)
class Chapter6ArbInfiniteLengthMassJetTests(unittest.TestCase):
    def test_scalar_infinite_jet_matches_closed_geometric_derivatives(self) -> None:
        from flint import arb, arb_mat

        ratio = 0.7
        direction = 0.05
        activity = 0.6
        base = arb_mat([[arb(ratio)]])
        first = arb_mat([[arb(direction)]])
        result = fixed_mass_module.evaluate_chapter6_arb_infinite_length_mass_jet(
            (base, first),
            activity_ball=arb(activity),
            spectral_gap_lower=-math.log(ratio),
        )

        expected_aggregate = (
            activity * ratio / (1.0 - ratio),
            activity * direction / (1.0 - ratio) ** 2,
        )
        expected_mass = (
            activity * ratio / (1.0 - ratio) ** 2,
            activity * direction * (1.0 + ratio) / (1.0 - ratio) ** 3,
        )
        for ball, expected in zip(
            result.aggregate_coefficient_balls,
            expected_aggregate,
        ):
            self.assertTrue(ball.contains(expected))
        for ball, expected in zip(result.mass_coefficient_balls, expected_mass):
            self.assertTrue(ball.contains(expected))
        expected_susceptibility = activity * ratio * (1.0 + ratio) / (1.0 - ratio) ** 3
        self.assertTrue(result.susceptibility_ball.contains(expected_susceptibility))
        self.assertTrue(result.closed)
        self.assertTrue(result.infinite_length_sum_certified)
        self.assertFalse(result.fixed_mass_multiplier_jet_enclosed)

    def test_split_resolvent_tail_is_the_same_exact_infinite_sum(self) -> None:
        from flint import arb, arb_mat

        ratio = 0.7
        direction = 0.05
        activity = 0.6
        result = fixed_mass_module.evaluate_chapter6_arb_infinite_length_mass_jet(
            (
                arb_mat([[arb(ratio)]]),
                arb_mat([[arb(direction)]]),
            ),
            activity_ball=arb(activity),
            spectral_gap_lower=-math.log(ratio),
            geometric_split_length=8,
        )

        self.assertTrue(result.closed)
        self.assertEqual(result.geometric_split_length, 8)
        self.assertTrue(
            result.aggregate_coefficient_balls[0].contains(
                activity * ratio / (1.0 - ratio)
            )
        )
        self.assertTrue(
            result.mass_coefficient_balls[1].contains(
                activity * direction * (1.0 + ratio) / (1.0 - ratio) ** 3
            )
        )

    def test_infinite_jet_contains_long_finite_recurrence(self) -> None:
        from flint import arb, arb_mat

        ratio = 0.65
        direction = 0.03
        activity = arb(0.7)
        blocks = (
            arb_mat([[arb(ratio)]]),
            arb_mat([[arb(direction)]]),
        )
        infinite = fixed_mass_module.evaluate_chapter6_arb_infinite_length_mass_jet(
            blocks,
            activity_ball=activity,
            spectral_gap_lower=-math.log(ratio),
        )
        finite = evaluate_chapter6_arb_finite_length_mass_jet(
            blocks,
            activity_ball=activity,
            maximum_length=200,
        )

        for infinite_ball, finite_ball in zip(
            infinite.aggregate_coefficient_balls,
            finite.aggregate_coefficient_balls,
        ):
            self.assertTrue(infinite_ball.overlaps(finite_ball))
            self.assertLess(float(infinite_ball.rad()), float(finite_ball.rad()))
        for infinite_ball, finite_ball in zip(
            infinite.mass_coefficient_balls,
            finite.mass_coefficient_balls,
        ):
            self.assertTrue(infinite_ball.overlaps(finite_ball))
            self.assertLess(float(infinite_ball.rad()), float(finite_ball.rad()))

    def test_infinite_jet_requires_positive_convergence_gap(self) -> None:
        from flint import arb, arb_mat

        with self.assertRaisesRegex(ValueError, "spectral_gap_lower"):
            fixed_mass_module.evaluate_chapter6_arb_infinite_length_mass_jet(
                (arb_mat([[arb(0.7)]]),),
                activity_ball=arb(0.6),
                spectral_gap_lower=0.0,
            )


@unittest.skipUnless(
    chapter6_arb_backend_available(),
    "python-flint is not installed",
)
class Chapter6ArbMassJetTailTests(unittest.TestCase):
    def test_row_sum_norm_is_explicitly_nonnegative_when_entries_contain_zero(
        self,
    ) -> None:
        from flint import arb, arb_mat

        matrix = arb_mat(
            [
                [arb(0, "1e-30"), arb(0, "1e-30")],
                [arb(0), arb(0, "2e-30")],
            ]
        )

        bound = _arb_row_sum_norm_bound(matrix, arb)

        self.assertGreaterEqual(float(bound.lower()), 0.0)
        self.assertGreaterEqual(float(bound.upper()), 2e-30)

    def test_p2_direction_norm_upper_uses_live_gaunt_and_weight(self) -> None:
        helper = getattr(
            fixed_mass_module,
            "evaluate_chapter6_arb_p2_direction_norm_upper",
            None,
        )
        self.assertIsNotNone(helper)

        bound = helper(
            p2_gaunt_matrix=((1.0,),),
            interaction_weight=0.04,
            precision_bits=128,
        )

        self.assertGreaterEqual(bound, 0.2)
        self.assertLess(bound, math.nextafter(0.2, math.inf) * 1.000001)

    def test_row_sum_norm_uses_exact_arb_upper_order(self) -> None:
        from flint import arb, arb_mat

        matrix = arb_mat(2, 1)
        matrix[0, 0] = arb("1.00000000000000000001")
        matrix[1, 0] = arb("1.00000000000000000002")

        bound = _arb_row_sum_norm_bound(matrix, arb)

        self.assertEqual(float(matrix[0, 0].upper()), float(matrix[1, 0].upper()))
        self.assertGreaterEqual(float((bound - matrix[0, 0]).lower()), 0.0)
        self.assertGreaterEqual(float((bound - matrix[1, 0]).lower()), 0.0)

    def test_order_four_tail_majorant_contains_direct_long_sum(self) -> None:
        from flint import arb

        activity = 0.7
        gap = -math.log(0.73)
        cutoff = 20
        norms = (0.2, 0.1, 0.05, 0.02)
        result = evaluate_chapter6_arb_mass_jet_tail(
            activity_ball=arb(activity),
            spectral_gap_lower=gap,
            generator_coefficient_norm_bounds=tuple(arb(value) for value in norms),
            length_cutoff=cutoff,
        )

        self.assertIsInstance(result, Chapter6ArbMassJetTail)
        direct = [0.0 for _ in range(5)]
        direct_aggregate = [0.0 for _ in range(5)]
        susceptibility = 0.0
        for n in range(cutoff + 1, 10000):
            qn = math.exp(-gap * n)
            b1, b2, b3, b4 = norms
            coefficients = (
                1.0,
                n * b1,
                n * b2 + 0.5 * n**2 * b1**2,
                n * b3 + n**2 * b1 * b2 + n**3 * b1**3 / 6.0,
                n * b4
                + n**2 * (b1 * b3 + 0.5 * b2**2)
                + 0.5 * n**3 * b1**2 * b2
                + n**4 * b1**4 / 24.0,
            )
            for order in range(5):
                direct[order] += activity * n * qn * coefficients[order]
                direct_aggregate[order] += activity * qn * coefficients[order]
            susceptibility += activity * n**2 * qn

        for order, bound in enumerate(result.mass_coefficient_tail_bounds):
            self.assertGreaterEqual(float(bound.lower()), 0.0)
            self.assertGreaterEqual(float(bound.upper()), direct[order])
            aggregate_bound = result.aggregate_coefficient_tail_bounds[order]
            self.assertGreaterEqual(float(aggregate_bound.lower()), 0.0)
            self.assertGreaterEqual(
                float(aggregate_bound.upper()),
                direct_aggregate[order],
            )
        self.assertGreaterEqual(
            float(result.susceptibility_tail_bound.upper()),
            susceptibility,
        )
        self.assertTrue(result.geometric_tail_closed)
        self.assertTrue(result.closed)
        self.assertFalse(result.finite_length_interval_certified)

    def test_mass_tail_decreases_with_length_cutoff(self) -> None:
        from flint import arb

        values = []
        for cutoff in (20, 30, 40):
            result = evaluate_chapter6_arb_mass_jet_tail(
                activity_ball=arb(0.7),
                spectral_gap_lower=0.25,
                generator_coefficient_norm_bounds=(
                    arb(0.2),
                    arb(0.1),
                    arb(0.05),
                    arb(0.02),
                ),
                length_cutoff=cutoff,
            )
            values.append(float(result.mass_coefficient_tail_bounds[4].upper()))
        self.assertGreater(values[0], values[1])
        self.assertGreater(values[1], values[2])


@unittest.skipUnless(
    chapter6_arb_backend_available(),
    "python-flint is not installed",
)
class Chapter6ArbFixedMassP2JetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from scripts import check_chapter6_wlc_source_contraction as source_checker
        from chromonic.chapter6_wlc_continuum_occupation import (
            evaluate_chapter6_continuum_occupation_bound,
        )
        from chromonic.chapter6_wlc_source_contraction import (
            evaluate_chapter6_fixed_density_susceptibility_block,
        )

        cls.root = source_checker._authoritative_l60_root()
        cls.occupation = evaluate_chapter6_continuum_occupation_bound(
            cls.root,
            field_error_bound=0.0,
            angular_excluded_scale=0.7,
            barta_grid_points=5001,
        )
        cls.block = evaluate_chapter6_fixed_density_susceptibility_block(
            cls.root,
            beta_stacking_energy=0.3,
            angular_excluded_scale=0.7,
            maier_saupe_strength=0.4,
        )
        state = cls.root.result.state
        cls.result = evaluate_chapter6_arb_fixed_mass_p2_jet(
            generator=state.propagator.generator,
            p2_gaunt_matrix=state.basis.gaunt_tensors[1],
            interaction_weight=cls.block.interaction_weights[0],
            lambda_effective=cls.root.result.lambda_effective,
            activity_prefactor=math.exp(-0.3),
            target_molecular_density=state.target_molecular_density,
            spectral_gap_lower=cls.occupation.spectral_decay_rate,
            length_cutoff=200,
            precision_bits=128,
        )
        cls.response = evaluate_chapter6_arb_p2_center_fourth_response(
            cls.result,
            working_energy_radius=0.012319963762320953,
            outward_tensor_variation_allowance=28.3361150295,
        )

    def test_scalar_exact_infinite_length_fixed_mass_gauge_closes(self) -> None:
        activity = 0.7
        source_lambda = 0.8
        ratio = math.exp(-source_lambda)
        target = activity * ratio / (1.0 - ratio) ** 2
        result = fixed_mass_module.evaluate_chapter6_arb_fixed_mass_direction_jet(
            generator=((0.0,),),
            gaunt_matrices=(((1.0,),),),
            interaction_weights=(0.04,),
            direction_coordinates=(1.0,),
            lambda_effective=source_lambda,
            activity_prefactor=activity,
            target_molecular_density=target,
            spectral_gap_lower=source_lambda,
            length_cutoff=1,
            precision_bits=128,
            exact_infinite_length=True,
        )

        self.assertTrue(result.closed)
        self.assertTrue(result.infinite_length_sum_certified)
        self.assertTrue(result.length_cutoff_removed)
        self.assertTrue(result.multiplier_derivative_balls[1].contains(-0.2))
        for derivative in result.multiplier_derivative_balls[2:]:
            self.assertTrue(derivative.contains(0.0))
        self.assertTrue(result.normalized_fourth_derivative_ball.contains(0.0))
        self.assertTrue(
            all(
                float(bound.upper()) == 0.0
                for bound in result.aggregate_coefficient_tail_bounds
            )
        )

    def test_scalar_exact_infinite_length_order_three_exposes_cubic_response(
        self,
    ) -> None:
        activity = 0.7
        source_lambda = 0.8
        ratio = math.exp(-source_lambda)
        target = activity * ratio / (1.0 - ratio) ** 2

        result = fixed_mass_module.evaluate_chapter6_arb_fixed_mass_direction_jet(
            generator=((0.0,),),
            gaunt_matrices=(((1.0,),),),
            interaction_weights=(0.04,),
            direction_coordinates=(1.0,),
            lambda_effective=source_lambda,
            activity_prefactor=activity,
            target_molecular_density=target,
            spectral_gap_lower=source_lambda,
            length_cutoff=1,
            precision_bits=128,
            exact_infinite_length=True,
            maximum_order=3,
        )

        self.assertTrue(result.closed)
        self.assertEqual(result.order, 3)
        self.assertIsNotNone(result.normalized_third_derivative_ball)
        self.assertTrue(result.normalized_third_derivative_ball.contains(0.0))
        self.assertIsNone(result.normalized_fourth_derivative_ball)

    def test_scalar_second_order_path_avoids_fourth_order_promotion(self) -> None:
        activity = 0.7
        source_lambda = 0.8
        ratio = math.exp(-source_lambda)
        target = activity * ratio / (1.0 - ratio) ** 2
        result = fixed_mass_module.evaluate_chapter6_arb_fixed_mass_direction_jet(
            generator=((0.0,),),
            gaunt_matrices=(((1.0,),),),
            interaction_weights=(0.04,),
            direction_coordinates=(1.0,),
            lambda_effective=source_lambda,
            activity_prefactor=activity,
            target_molecular_density=target,
            spectral_gap_lower=source_lambda,
            length_cutoff=1,
            precision_bits=128,
            exact_infinite_length=True,
            maximum_order=2,
        )

        self.assertTrue(result.closed)
        self.assertEqual(result.order, 2)
        self.assertEqual(len(result.multiplier_coefficient_balls), 3)
        self.assertTrue(result.normalized_second_derivative_ball.contains(0.0))
        self.assertIsNone(result.normalized_fourth_derivative_ball)

    def test_authoritative_multiplier_coefficients_are_enclosed(self) -> None:
        result = self.result
        self.assertIsInstance(result, Chapter6ArbFixedMassP2Jet)
        # Regression midpoints use the pinned NumPy 2.0.2/python-flint 0.6.0
        # environment; the upstream stationary source is not yet intervalized.
        expected = (
            -1.3945950181677838,
            0.07432328002234928,
            0.03440027232552962,
            0.019892018201726345,
        )
        for coefficient, midpoint in zip(
            result.multiplier_coefficient_balls[1:],
            expected,
        ):
            self.assertTrue(coefficient.contains(midpoint))
        self.assertGreater(
            float(result.all_length_susceptibility_ball.lower()),
            0.0,
        )

    def test_tail_uses_live_certified_spectral_gap(self) -> None:
        self.assertTrue(self.occupation.reference_transfer_enclosed)
        self.assertLessEqual(
            self.result.spectral_gap_lower,
            self.occupation.spectral_decay_rate,
        )

    def test_every_fixed_mass_residual_contains_zero(self) -> None:
        result = self.result
        self.assertTrue(result.lambda0_interval_newton_enclosed)
        self.assertLess(
            float(result.lambda0_domain_ball.lower()),
            float(result.lambda0_newton_image_ball.lower()),
        )
        self.assertLess(
            float(result.lambda0_newton_image_ball.upper()),
            float(result.lambda0_domain_ball.upper()),
        )
        self.assertTrue(result.base_mass_enclosed)
        self.assertEqual(len(result.substituted_mass_residual_balls), 4)
        self.assertTrue(
            all(
                residual.contains(0)
                for residual in result.substituted_mass_residual_balls
            )
        )
        self.assertTrue(all(result.mass_residuals_enclosed))
        self.assertTrue(result.p2_fixed_mass_multiplier_jet_enclosed)
        self.assertTrue(result.closed)

    def test_fixed_mass_p2_claim_boundary_remains_local(self) -> None:
        from dataclasses import replace

        result = self.result
        self.assertFalse(result.finite_length_interval_certified)
        self.assertFalse(result.finite_angular_interval_certified)
        self.assertFalse(result.finite_low_tensor_certified)
        self.assertFalse(result.continuum_source_enclosed)
        self.assertFalse(result.continuum_coercivity)
        self.assertFalse(replace(result, finite_low_tensor_certified=True).closed)

    def test_center_p2_fourth_response_fits_outward_budget(self) -> None:
        response = self.response
        self.assertIsInstance(response, Chapter6ArbP2CenterFourthResponse)
        self.assertTrue(response.normalized_fourth_derivative_ball.is_finite())
        self.assertGreater(
            response.diagonal_fourth_derivative_upper_bound,
            0.0,
        )
        self.assertGreater(response.p2_tensor_variation_charge, 0.0)
        self.assertLess(
            response.p2_tensor_variation_charge,
            response.outward_tensor_variation_allowance,
        )
        self.assertTrue(response.p2_center_fourth_response_enclosed)
        self.assertTrue(response.p2_outward_budget_positive)
        self.assertTrue(response.closed)
        self.assertFalse(response.source_specific_p2_certified)
        self.assertFalse(response.finite_low_tensor_certified)

    def test_nonsymmetric_transfer_inputs_are_rejected(self) -> None:
        state = self.root.result.state
        nonsymmetric = state.propagator.generator.copy()
        nonsymmetric[0, 1] += 1e-8
        with self.assertRaisesRegex(ValueError, "symmetric"):
            evaluate_chapter6_arb_fixed_mass_p2_jet(
                generator=nonsymmetric,
                p2_gaunt_matrix=state.basis.gaunt_tensors[1],
                interaction_weight=self.block.interaction_weights[0],
                lambda_effective=self.root.result.lambda_effective,
                activity_prefactor=math.exp(-0.3),
                target_molecular_density=state.target_molecular_density,
                spectral_gap_lower=self.occupation.spectral_decay_rate,
                length_cutoff=200,
                precision_bits=128,
            )


if __name__ == "__main__":
    unittest.main()
