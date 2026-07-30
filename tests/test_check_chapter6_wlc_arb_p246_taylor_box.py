from __future__ import annotations

from dataclasses import replace
import unittest

from scripts import check_chapter6_wlc_arb_p246_taylor_box as checker


class Chapter6WLCArbP246TaylorBoxCheckerTests(unittest.TestCase):
    def test_smoke_row_preserves_local_claim_boundary(self):
        row = checker._evaluate_smoke_row()

        self.assertIsNone(checker._failed_gate(row, expected_full=False))
        self.assertTrue(row.p246_box_cell_enclosed)
        self.assertTrue(row.p246_box_budget_positive)
        self.assertFalse(row.p246_ball_tensor_tube_enclosed)
        self.assertFalse(row.source_specific_p246_ball_certified)

    def test_checker_rejects_ball_claim_promotion(self):
        row = replace(
            checker._evaluate_smoke_row(),
            p246_ball_tensor_tube_enclosed=True,
        )

        self.assertEqual(
            checker._failed_gate(row, expected_full=False),
            "claim_boundary",
        )

    def test_main_accepts_injected_authoritative_row(self):
        row = replace(
            checker._evaluate_smoke_row(),
            authoritative_source_evaluated=True,
        )

        self.assertEqual(checker.main(["--mode", "full"], lambda: row), 0)


if __name__ == "__main__":
    unittest.main()
