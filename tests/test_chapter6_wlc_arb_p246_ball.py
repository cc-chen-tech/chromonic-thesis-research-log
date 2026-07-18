from __future__ import annotations

from dataclasses import replace
import math
import unittest

import numpy as np

from chromonic.chapter6_wlc_arb_block_jet import chapter6_arb_backend_available
from chromonic.chapter6_wlc_arb_p246_ball import (
    Chapter6ArbP246BoxCell,
    evaluate_chapter6_arb_p246_box_cell,
)


@unittest.skipUnless(
    chapter6_arb_backend_available(),
    "python-flint is not installed",
)
class Chapter6ArbP246BoxCellTests(unittest.TestCase):
    def _evaluate_scalar_cell(self) -> Chapter6ArbP246BoxCell:
        activity = 0.7
        source_lambda = 0.8
        ratio = math.exp(-source_lambda)
        target = activity * ratio / (1.0 - ratio) ** 2
        return evaluate_chapter6_arb_p246_box_cell(
            generator=np.array([[0.0]]),
            gaunt_matrices=(
                np.array([[1.0]]),
                np.array([[0.5]]),
                np.array([[-0.25]]),
            ),
            interaction_weights=(0.04, 0.01, 0.0025),
            activity_prefactor=activity,
            target_molecular_density=target,
            coordinate_bounds=(
                (-0.001, 0.001),
                (-0.002, 0.002),
                (-0.004, 0.004),
            ),
            lambda_predictor=source_lambda,
            lambda_domain_radius=0.01,
            reference_spectral_gap=0.79,
            source_lambda=source_lambda,
            length_cutoff=40,
            precision_bits=128,
        )

    def test_scalar_three_coordinate_cell_closes(self):
        result = self._evaluate_scalar_cell()

        self.assertIsInstance(result, Chapter6ArbP246BoxCell)
        self.assertEqual(len(result.coordinate_balls), 3)
        self.assertGreater(result.spectral_gap_lower, 0.0)
        self.assertGreater(float(result.susceptibility_ball.lower()), 0.0)
        self.assertTrue(result.lambda_interval_newton_enclosed)
        self.assertLess(
            float(result.lambda_domain_ball.lower()),
            float(result.lambda_newton_image_ball.lower()),
        )
        self.assertLess(
            float(result.lambda_newton_image_ball.upper()),
            float(result.lambda_domain_ball.upper()),
        )
        self.assertEqual(len(result.directional_jets), 15)
        self.assertTrue(all(jet.closed for jet in result.directional_jets))
        self.assertTrue(
            all(
                residual.contains(0.0)
                for jet in result.directional_jets
                for residual in (
                    jet.base_mass_residual_ball,
                    *jet.substituted_mass_residual_balls,
                )
            )
        )
        self.assertTrue(
            all(ball.contains(0.0) for ball in result.tensor.component_balls.values())
        )
        self.assertTrue(result.p246_box_cell_enclosed)
        self.assertTrue(result.closed)
        self.assertFalse(result.p246_ball_tensor_tube_enclosed)
        self.assertFalse(result.finite_low_tensor_certified)
        self.assertFalse(result.continuum_source_enclosed)

    def test_closed_rejects_promoted_broader_claim(self):
        result = self._evaluate_scalar_cell()
        self.assertFalse(
            replace(result, finite_low_tensor_certified=True).closed
        )

    def test_rejects_invalid_coordinate_box(self):
        with self.assertRaisesRegex(ValueError, "three positive-width"):
            evaluate_chapter6_arb_p246_box_cell(
                generator=np.array([[0.0]]),
                gaunt_matrices=(
                    np.array([[1.0]]),
                    np.array([[0.5]]),
                    np.array([[-0.25]]),
                ),
                interaction_weights=(0.04, 0.01, 0.0025),
                activity_prefactor=0.7,
                target_molecular_density=1.0,
                coordinate_bounds=((0.0, 0.0), (-0.1, 0.1), (-0.1, 0.1)),
                lambda_predictor=0.8,
                lambda_domain_radius=0.01,
                reference_spectral_gap=0.79,
                source_lambda=0.8,
            )

    def test_rejects_box_that_exhausts_reference_gap(self):
        with self.assertRaisesRegex(RuntimeError, "exhausts the reference gap"):
            evaluate_chapter6_arb_p246_box_cell(
                generator=np.array([[0.0]]),
                gaunt_matrices=(
                    np.array([[1.0]]),
                    np.array([[0.5]]),
                    np.array([[-0.25]]),
                ),
                interaction_weights=(1.0, 1.0, 1.0),
                activity_prefactor=0.7,
                target_molecular_density=1.0,
                coordinate_bounds=((-1.0, 1.0),) * 3,
                lambda_predictor=0.8,
                lambda_domain_radius=1.0,
                reference_spectral_gap=0.79,
                source_lambda=0.8,
            )


if __name__ == "__main__":
    unittest.main()
