from __future__ import annotations

from dataclasses import replace
import unittest

from scripts import check_chapter6_wlc_arb_p2_segment as checker


class Chapter6WLCArbP2SegmentCheckerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.row = replace(
            checker._evaluate_smoke_row(),
            arb_backend_available=True,
        )

    def test_smoke_row_closes_only_segment_claim(self) -> None:
        self.assertFalse(self.row.source_specific_p2_segment_certified)
        self.assertIsNone(checker._failed_gate(self.row, expected_full=False))

    def test_stale_energy_radius_is_rejected(self) -> None:
        energy_radius = 1.01 * self.row.working_energy_radius
        charge = (
            self.row.polarization_constant
            * self.row.maximum_cell_fourth_upper
            * energy_radius
        )
        row = replace(
            self.row,
            working_energy_radius=energy_radius,
            segment_tensor_variation_charge=charge,
            remaining_outward_allowance=(
                self.row.outward_tensor_variation_allowance - charge
            ),
        )
        self.assertEqual(
            checker._failed_gate(row, expected_full=False),
            "source_envelope",
        )

    def test_newton_domain_must_fit_multiplier_half_of_generator_ball(self) -> None:
        self.assertIn(
            "maximum_lambda_domain_shift",
            checker.Chapter6WLCArbP2SegmentRow.__dataclass_fields__,
        )
        row = replace(
            self.row,
            maximum_lambda_domain_shift=self.row.working_field_radius,
        )
        self.assertEqual(
            checker._failed_gate(row, expected_full=False),
            "source_envelope",
        )

    def test_live_p2_direction_must_be_subordinate_to_embedding(self) -> None:
        self.assertIn(
            "p2_direction_norm_upper",
            checker.Chapter6WLCArbP2SegmentRow.__dataclass_fields__,
        )
        row = replace(
            self.row,
            p2_direction_norm_upper=1.01 * self.row.total_interaction_embedding,
        )
        self.assertEqual(
            checker._failed_gate(row, expected_full=False),
            "source_envelope",
        )

    def test_noninterior_newton_tube_is_rejected(self) -> None:
        row = replace(self.row, minimum_newton_margin=0.0)
        self.assertEqual(
            checker._failed_gate(row, expected_full=False),
            "segment_cells",
        )

    def test_budget_overrun_is_rejected(self) -> None:
        row = replace(self.row, remaining_outward_allowance=-1.0)
        self.assertEqual(
            checker._failed_gate(row, expected_full=False),
            "segment_budget",
        )

    def test_broader_claim_promotion_is_rejected(self) -> None:
        row = replace(self.row, source_specific_p2_certified=True)
        self.assertEqual(
            checker._failed_gate(row, expected_full=False),
            "claim_boundary",
        )

    def test_multiplier_shift_outside_working_ball_is_rejected(self) -> None:
        row = replace(
            self.row,
            maximum_lambda_shift=self.row.working_field_radius,
        )
        self.assertEqual(
            checker._failed_gate(row, expected_full=False),
            "source_envelope",
        )


if __name__ == "__main__":
    unittest.main()
