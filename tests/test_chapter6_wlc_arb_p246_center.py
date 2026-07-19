from __future__ import annotations

import math
import unittest

import numpy as np

from chromonic.chapter6_wlc_arb_block_jet import chapter6_arb_backend_available
from chromonic.chapter6_wlc_arb_p246_center import (
    Chapter6ArbP246CenterTensor,
    evaluate_chapter6_arb_p246_center_tensor,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    CHAPTER6_P246_FOURTH_MULTI_INDICES,
)


@unittest.skipUnless(
    chapter6_arb_backend_available(),
    "python-flint is not installed",
)
class Chapter6ArbP246CenterTensorTests(unittest.TestCase):
    def test_scalar_fixed_mass_center_tensor_contains_zero(self):
        generator = np.array([[-1.0]])
        ratio = math.exp(-1.0)
        activity = 0.2
        target = activity * ratio / (1.0 - ratio) ** 2
        result = evaluate_chapter6_arb_p246_center_tensor(
            generator=generator,
            gaunt_matrices=(
                np.array([[1.0]]),
                np.array([[2.0]]),
                np.array([[-0.5]]),
            ),
            interaction_weights=(1.0, 4.0, 0.25),
            lambda_effective=0.0,
            activity_prefactor=activity,
            target_molecular_density=target,
            spectral_gap_lower=0.9,
            working_energy_radius=0.01,
            outward_tensor_variation_allowance=1.0,
            length_cutoff=40,
            precision_bits=128,
        )

        self.assertIsInstance(result, Chapter6ArbP246CenterTensor)
        self.assertEqual(len(result.directional_jets), 15)
        self.assertEqual(
            tuple(result.tensor.component_balls),
            CHAPTER6_P246_FOURTH_MULTI_INDICES,
        )
        self.assertTrue(
            all(ball.contains(0.0) for ball in result.tensor.component_balls.values())
        )
        self.assertTrue(result.closed)
        self.assertTrue(result.p246_center_tensor_enclosed)
        self.assertFalse(result.p246_ball_tensor_tube_enclosed)
        self.assertFalse(result.source_specific_p246_ball_certified)
        self.assertFalse(result.finite_low_tensor_certified)
        self.assertFalse(result.continuum_source_enclosed)

    def test_requires_exactly_three_modes(self):
        with self.assertRaisesRegex(ValueError, "exactly three modes"):
            evaluate_chapter6_arb_p246_center_tensor(
                generator=np.array([[-1.0]]),
                gaunt_matrices=(np.array([[1.0]]),),
                interaction_weights=(1.0,),
                lambda_effective=0.0,
                activity_prefactor=0.2,
                target_molecular_density=0.1,
                spectral_gap_lower=0.9,
                working_energy_radius=0.01,
                outward_tensor_variation_allowance=1.0,
                length_cutoff=20,
                precision_bits=128,
            )

    def test_scalar_center_removes_length_cutoff_exactly(self):
        ratio = math.exp(-1.0)
        activity = 0.2
        target = activity * ratio / (1.0 - ratio) ** 2
        result = evaluate_chapter6_arb_p246_center_tensor(
            generator=np.array([[-1.0]]),
            gaunt_matrices=(
                np.array([[1.0]]),
                np.array([[2.0]]),
                np.array([[-0.5]]),
            ),
            interaction_weights=(1.0, 4.0, 0.25),
            lambda_effective=0.0,
            activity_prefactor=activity,
            target_molecular_density=target,
            spectral_gap_lower=0.9,
            working_energy_radius=0.01,
            outward_tensor_variation_allowance=1.0,
            length_cutoff=1,
            precision_bits=128,
            exact_infinite_length=True,
        )

        self.assertTrue(result.closed)
        self.assertTrue(result.infinite_length_sum_certified)
        self.assertTrue(result.length_cutoff_removed)
        self.assertTrue(
            all(jet.length_cutoff_removed for jet in result.directional_jets)
        )


if __name__ == "__main__":
    unittest.main()
