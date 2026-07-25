from __future__ import annotations

from dataclasses import replace
import unittest

from scripts import check_chapter6_wlc_arb_p246_infinite_center as checker


class Chapter6WLCArbP246InfiniteCenterCheckerTests(unittest.TestCase):
    def test_smoke_row_certifies_only_source_center_length_removal(self):
        row = checker._evaluate_smoke_row()

        self.assertIsNone(checker._failed_gate(row, expected_full=False))
        self.assertTrue(row.infinite_length_sum_certified)
        self.assertTrue(row.length_cutoff_removed)
        self.assertTrue(row.p246_center_tensor_enclosed)
        self.assertFalse(row.p246_ball_tensor_tube_enclosed)
        self.assertFalse(row.source_specific_p246_ball_certified)
        self.assertFalse(row.continuum_source_enclosed)

    def test_gate_rejects_missing_length_cutoff_removal(self):
        row = replace(
            checker._evaluate_smoke_row(),
            length_cutoff_removed=False,
        )

        self.assertEqual(
            checker._failed_gate(row, expected_full=False),
            "infinite_length",
        )

    def test_main_accepts_injected_authoritative_row(self):
        row = replace(
            checker._evaluate_smoke_row(),
            authoritative_source_evaluated=True,
        )

        self.assertEqual(checker.main(["--mode", "full"], lambda: row), 0)


if __name__ == "__main__":
    unittest.main()
