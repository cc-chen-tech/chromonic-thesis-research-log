from __future__ import annotations

import math
import unittest

import numpy as np

from chromonic.chapter6_wlc_arb_block_jet import chapter6_arb_backend_available
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    Chapter6ArbFixedMassDirectionJet,
    evaluate_chapter6_arb_fixed_mass_direction_jet,
    evaluate_chapter6_arb_fixed_mass_p2_jet,
)


@unittest.skipUnless(
    chapter6_arb_backend_available(),
    "python-flint is not installed",
)
class Chapter6ArbFixedMassDirectionalJetTests(unittest.TestCase):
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

    def _source_arguments(self) -> dict[str, object]:
        state = self.root.result.state
        return {
            "generator": state.propagator.generator,
            "lambda_effective": self.root.result.lambda_effective,
            "activity_prefactor": math.exp(-0.3),
            "target_molecular_density": state.target_molecular_density,
            "spectral_gap_lower": self.occupation.spectral_decay_rate,
            "length_cutoff": 200,
            "precision_bits": 128,
        }

    def test_generic_p2_reduction_encloses_legacy_result(self):
        state = self.root.result.state
        generic = evaluate_chapter6_arb_fixed_mass_direction_jet(
            gaunt_matrices=(state.basis.gaunt_tensors[1],),
            interaction_weights=(self.block.interaction_weights[0],),
            direction_coordinates=(1.0,),
            **self._source_arguments(),
        )
        legacy = evaluate_chapter6_arb_fixed_mass_p2_jet(
            p2_gaunt_matrix=state.basis.gaunt_tensors[1],
            interaction_weight=self.block.interaction_weights[0],
            **self._source_arguments(),
        )

        self.assertIsInstance(generic, Chapter6ArbFixedMassDirectionJet)
        self.assertTrue(generic.closed)
        self.assertEqual(generic.direction_coordinates, (1.0,))
        expected_coefficients = (
            -1.3945950181678,
            0.07432328002234928,
            0.03440027232552962,
            0.019892018201726345,
        )
        for generic_ball, legacy_ball in zip(
            generic.multiplier_coefficient_balls,
            legacy.multiplier_coefficient_balls,
        ):
            self.assertTrue(generic_ball.overlaps(legacy_ball))
        for generic_ball, expected in zip(
            generic.multiplier_coefficient_balls[1:],
            expected_coefficients,
        ):
            # The authoritative binary64 source is reconstructed at test
            # time, so its last few digits can vary with the LAPACK backend.
            # Rigorous agreement is checked above by Arb overlap with the
            # legacy evaluator; these decimal values are only a coarse
            # regression on the physical coefficients.
            self.assertAlmostEqual(
                float(generic_ball.mid()),
                expected,
                places=11,
            )
        self.assertTrue(
            generic.normalized_second_derivative_ball.overlaps(
                _normalized_second_response(generic)
            )
        )
        self.assertTrue(
            generic.normalized_third_derivative_ball.overlaps(
                _normalized_third_response(generic)
            )
        )
        self.assertTrue(
            generic.normalized_fourth_derivative_ball.overlaps(
                _normalized_fourth_response(legacy)
            )
        )
        self.assertTrue(
            generic.normalized_fourth_derivative_ball.contains(
                0.6857599961978424
            )
        )
        self.assertFalse(generic.source_specific_direction_certified)
        self.assertFalse(generic.finite_low_tensor_certified)

    def test_scalar_two_mode_direction_has_exact_fixed_mass_solution(self):
        generator = np.array([[-1.0]])
        ratio = math.exp(-1.0)
        activity = 0.2
        target = activity * ratio / (1.0 - ratio) ** 2
        result = evaluate_chapter6_arb_fixed_mass_direction_jet(
            generator=generator,
            gaunt_matrices=(np.array([[1.0]]), np.array([[2.0]])),
            interaction_weights=(1.0, 4.0),
            direction_coordinates=(3, 4),
            lambda_effective=0.0,
            activity_prefactor=activity,
            target_molecular_density=target,
            spectral_gap_lower=0.9,
            length_cutoff=200,
            precision_bits=128,
            normalize_direction_coordinates=True,
        )

        self.assertTrue(result.closed)
        self.assertEqual(result.direction_coordinates, (0.6, 0.8))
        self.assertTrue(result.multiplier_derivative_balls[1].contains(-3.8))
        for derivative in result.multiplier_derivative_balls[2:]:
            self.assertTrue(derivative.contains(0.0))
        self.assertTrue(result.normalized_second_derivative_ball.contains(0.0))
        self.assertTrue(result.normalized_third_derivative_ball.contains(0.0))
        self.assertTrue(result.normalized_fourth_derivative_ball.contains(0.0))

    def test_generator_absolute_error_is_propagated_through_mass_elimination(self):
        generator = np.array([[-1.0]])
        ratio = math.exp(-1.0)
        activity = 0.2
        target = activity * ratio / (1.0 - ratio) ** 2
        common = {
            "generator": generator,
            "gaunt_matrices": (np.array([[1.0]]),),
            "interaction_weights": (0.04,),
            "direction_coordinates": (1.0,),
            "lambda_effective": 0.0,
            "activity_prefactor": activity,
            "target_molecular_density": target,
            "spectral_gap_lower": 0.9,
            "length_cutoff": 1,
            "precision_bits": 128,
            "exact_infinite_length": True,
            "maximum_order": 2,
        }
        point = evaluate_chapter6_arb_fixed_mass_direction_jet(**common)
        interval = evaluate_chapter6_arb_fixed_mass_direction_jet(
            **common,
            generator_absolute_error_bounds=np.array([[1e-4]]),
        )

        self.assertTrue(point.closed)
        self.assertTrue(interval.closed)
        self.assertTrue(interval.lambda0_domain_ball.contains(-1e-4))
        self.assertTrue(interval.lambda0_domain_ball.contains(1e-4))
        self.assertGreater(
            float(interval.lambda0_newton_image_ball.rad()),
            float(point.lambda0_newton_image_ball.rad()),
        )
        self.assertTrue(
            interval.normalized_second_derivative_ball.contains(0.0)
        )

    def test_target_density_interval_is_propagated_through_mass_elimination(self):
        generator = np.array([[-1.0]])
        ratio = math.exp(-1.0)
        activity = 0.2
        target = activity * ratio / (1.0 - ratio) ** 2
        common = {
            "generator": generator,
            "gaunt_matrices": (np.array([[1.0]]),),
            "interaction_weights": (0.04,),
            "direction_coordinates": (1.0,),
            "lambda_effective": 0.0,
            "activity_prefactor": activity,
            "target_molecular_density": target,
            "spectral_gap_lower": 0.9,
            "length_cutoff": 1,
            "precision_bits": 128,
            "exact_infinite_length": True,
            "maximum_order": 2,
        }
        point = evaluate_chapter6_arb_fixed_mass_direction_jet(**common)
        interval = evaluate_chapter6_arb_fixed_mass_direction_jet(
            **common,
            target_molecular_density_radius=1e-6,
        )

        self.assertTrue(point.closed)
        self.assertTrue(interval.closed)
        self.assertGreater(
            float(interval.target_molecular_density_ball.rad()),
            float(point.target_molecular_density_ball.rad()),
        )
        self.assertGreater(
            float(interval.lambda0_newton_image_ball.rad()),
            float(point.lambda0_newton_image_ball.rad()),
        )
        self.assertTrue(
            interval.normalized_second_derivative_ball.contains(
                point.normalized_second_derivative_ball
            )
        )

    def test_rejects_invalid_generator_absolute_error_bounds(self):
        arguments = self._source_arguments()
        state = self.root.result.state
        g2 = state.basis.gaunt_tensors[1]
        base = {
            "gaunt_matrices": (g2,),
            "interaction_weights": (self.block.interaction_weights[0],),
            "direction_coordinates": (1.0,),
            **arguments,
        }
        invalid = (
            (np.zeros((2, 2)), "match"),
            (-np.ones_like(state.propagator.generator), "nonnegative"),
        )
        for errors, message in invalid:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    evaluate_chapter6_arb_fixed_mass_direction_jet(
                        **base,
                        generator_absolute_error_bounds=errors,
                    )
        asymmetric = np.zeros_like(state.propagator.generator)
        asymmetric[0, 1] = 1e-4
        with self.assertRaisesRegex(ValueError, "symmetric"):
            evaluate_chapter6_arb_fixed_mass_direction_jet(
                **base,
                generator_absolute_error_bounds=asymmetric,
            )

    def test_rejects_mismatched_or_nonunit_direction_data(self):
        arguments = self._source_arguments()
        state = self.root.result.state
        g2 = state.basis.gaunt_tensors[1]
        with self.assertRaisesRegex(ValueError, "same nonzero length"):
            evaluate_chapter6_arb_fixed_mass_direction_jet(
                gaunt_matrices=(g2,),
                interaction_weights=(self.block.interaction_weights[0], 1.0),
                direction_coordinates=(1.0,),
                **arguments,
            )
        with self.assertRaisesRegex(ValueError, "unit Euclidean norm"):
            evaluate_chapter6_arb_fixed_mass_direction_jet(
                gaunt_matrices=(g2,),
                interaction_weights=(self.block.interaction_weights[0],),
                direction_coordinates=(0.5,),
                **arguments,
            )

    def test_rejects_nonpositive_weights_and_nonsymmetric_gaunt_matrix(self):
        arguments = self._source_arguments()
        state = self.root.result.state
        g2 = state.basis.gaunt_tensors[1]
        with self.assertRaisesRegex(ValueError, "finite positive real"):
            evaluate_chapter6_arb_fixed_mass_direction_jet(
                gaunt_matrices=(g2,),
                interaction_weights=(0.0,),
                direction_coordinates=(1.0,),
                **arguments,
            )
        nonsymmetric = g2.copy()
        nonsymmetric[0, 1] += 1e-8
        with self.assertRaisesRegex(ValueError, "symmetric"):
            evaluate_chapter6_arb_fixed_mass_direction_jet(
                gaunt_matrices=(nonsymmetric,),
                interaction_weights=(self.block.interaction_weights[0],),
                direction_coordinates=(1.0,),
                **arguments,
            )


def _normalized_fourth_response(result):
    from chromonic.chapter6_wlc_arb_fixed_mass_p2 import _symmetric_tail_interval
    from chromonic.chapter6_wlc_arb_block_jet import _load_flint

    arb, _, _ = _load_flint()
    aggregate_fourth = (
        result.finite_aggregate_coefficient_balls[4]
        + _symmetric_tail_interval(
            result.aggregate_coefficient_tail_bounds[4],
            arb,
        )
    )
    transformed = (
        aggregate_fourth
        + result.target_molecular_density_ball
        * result.multiplier_coefficient_balls[4]
    )
    return math.factorial(4) * transformed / result.target_molecular_density_ball


def _normalized_third_response(result):
    from chromonic.chapter6_wlc_arb_fixed_mass_p2 import _symmetric_tail_interval
    from chromonic.chapter6_wlc_arb_block_jet import _load_flint

    arb, _, _ = _load_flint()
    aggregate_third = (
        result.finite_aggregate_coefficient_balls[3]
        + _symmetric_tail_interval(
            result.aggregate_coefficient_tail_bounds[3],
            arb,
        )
    )
    transformed = (
        aggregate_third
        + result.target_molecular_density_ball
        * result.multiplier_coefficient_balls[3]
    )
    return (
        math.factorial(3)
        * transformed
        / result.target_molecular_density_ball
    )


def _normalized_second_response(result):
    from chromonic.chapter6_wlc_arb_fixed_mass_p2 import _symmetric_tail_interval
    from chromonic.chapter6_wlc_arb_block_jet import _load_flint

    arb, _, _ = _load_flint()
    aggregate_second = (
        result.finite_aggregate_coefficient_balls[2]
        + _symmetric_tail_interval(
            result.aggregate_coefficient_tail_bounds[2],
            arb,
        )
    )
    transformed = (
        aggregate_second
        + result.target_molecular_density_ball
        * result.multiplier_coefficient_balls[2]
    )
    return (
        math.factorial(2)
        * transformed
        / result.target_molecular_density_ball
    )


if __name__ == "__main__":
    unittest.main()
