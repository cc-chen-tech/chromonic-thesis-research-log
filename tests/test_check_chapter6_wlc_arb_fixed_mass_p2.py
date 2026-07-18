from __future__ import annotations

from dataclasses import replace
import unittest

from scripts import check_chapter6_wlc_arb_fixed_mass_p2 as checker


class Chapter6WLCArbFixedMassP2CheckerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.row = replace(
            checker._evaluate_smoke_row(),
            arb_backend_available=True,
        )

    def test_smoke_evidence_passes_local_claim_gate(self) -> None:
        self.assertIsNone(checker._failed_gate(self.row, expected_full=False))

    def test_uncertified_spectral_gap_is_rejected(self) -> None:
        row = replace(
            self.row,
            used_spectral_gap=self.row.certified_spectral_gap + 1e-12,
        )
        self.assertEqual(
            checker._failed_gate(row, expected_full=False),
            "source",
        )

    def test_broader_response_claim_is_rejected(self) -> None:
        row = replace(self.row, source_specific_p2_certified=True)
        self.assertEqual(
            checker._failed_gate(row, expected_full=False),
            "claim_boundary",
        )

    def test_residual_that_misses_zero_is_rejected(self) -> None:
        row = replace(
            self.row,
            substituted_residual_lowers=(
                1e-15,
                *self.row.substituted_residual_lowers[1:],
            ),
        )
        self.assertEqual(
            checker._failed_gate(row, expected_full=False),
            "fixed_mass",
        )

    def test_newton_image_outside_domain_is_rejected(self) -> None:
        row = replace(
            self.row,
            lambda0_newton_upper=self.row.lambda0_domain_upper,
        )
        self.assertEqual(
            checker._failed_gate(row, expected_full=False),
            "lambda0_interval_newton",
        )


if __name__ == "__main__":
    unittest.main()
