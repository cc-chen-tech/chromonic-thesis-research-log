from __future__ import annotations

from dataclasses import replace
import unittest

from scripts import check_chapter6_wlc_arb_p246_center as checker


class Chapter6WLCArbP246CenterCheckerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.row = replace(
            checker._evaluate_smoke_row(),
            arb_backend_available=True,
        )

    def test_smoke_row_closes_only_center_claim(self) -> None:
        self.assertFalse(self.row.authoritative_source_evaluated)
        self.assertFalse(self.row.source_specific_p246_ball_certified)
        self.assertIsNone(checker._failed_gate(self.row, expected_full=False))

    def test_full_mode_rejects_smoke_evidence(self) -> None:
        self.assertEqual(
            checker._failed_gate(self.row, expected_full=True),
            "source",
        )

    def test_missing_directional_jet_is_rejected(self) -> None:
        row = replace(self.row, directional_jet_count=14)
        self.assertEqual(
            checker._failed_gate(row, expected_full=False),
            "directions",
        )

    def test_inward_frobenius_bound_is_rejected(self) -> None:
        row = replace(
            self.row,
            frobenius_norm_upper_bound=0.99 * self.row.recomputed_frobenius_lower,
        )
        self.assertEqual(
            checker._failed_gate(row, expected_full=False),
            "tensor_norm",
        )

    def test_stale_recomputed_norm_is_rejected(self) -> None:
        row = replace(
            self.row,
            recomputed_frobenius_lower=(
                0.99 * self.row.recomputed_frobenius_lower
            ),
        )
        self.assertEqual(
            checker._failed_gate(row, expected_full=False),
            "tensor_norm",
        )

    def test_smaller_working_radius_is_rejected(self) -> None:
        row = replace(
            self.row,
            working_energy_radius=0.99 * self.row.working_energy_radius,
        )
        self.assertEqual(
            checker._failed_gate(row, expected_full=False),
            "source",
        )

    def test_smoke_source_promotion_is_rejected(self) -> None:
        row = replace(self.row, source_specific_p246_ball_certified=True)
        self.assertEqual(
            checker._failed_gate(row, expected_full=False),
            "claim_boundary",
        )

    def test_broader_tensor_claim_is_rejected(self) -> None:
        row = replace(self.row, finite_low_tensor_certified=True)
        self.assertEqual(
            checker._failed_gate(row, expected_full=False),
            "claim_boundary",
        )


if __name__ == "__main__":
    unittest.main()
