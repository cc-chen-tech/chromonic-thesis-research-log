from __future__ import annotations

import math
import unittest

from scripts import check_chapter6_wlc_arb_block_jet as arb_checker
from chromonic.chapter6_wlc_arb_block_jet import (
    Chapter6ArbMatrixExponentialJet,
    chapter6_arb_backend_available,
    chapter6_arb_block_toeplitz_matrix,
    chapter6_enclose_binary64,
    evaluate_chapter6_arb_matrix_exponential_jet,
    evaluate_chapter6_arb_matrix_exponential_jet_balls,
)


class Chapter6ArbBackendTests(unittest.TestCase):
    def test_backend_probe_returns_boolean(self) -> None:
        self.assertIsInstance(chapter6_arb_backend_available(), bool)

    def test_binary64_enclosure_rejects_invalid_inputs_before_backend(self) -> None:
        for value, error in (
            (True, TypeError),
            (math.inf, ValueError),
            (math.nan, ValueError),
        ):
            with self.subTest(value=value):
                with self.assertRaises(error):
                    chapter6_enclose_binary64(value)
        for ulps, error in ((0, ValueError), (True, TypeError), (1.5, TypeError)):
            with self.subTest(ulps=ulps):
                with self.assertRaises(error):
                    chapter6_enclose_binary64(1.0, ulps=ulps)

    def test_missing_backend_raises_runtime_error(self) -> None:
        if chapter6_arb_backend_available():
            self.skipTest("Arb backend is installed")
        with self.assertRaisesRegex(RuntimeError, "python-flint"):
            chapter6_enclose_binary64(1.0)

    @unittest.skipUnless(
        chapter6_arb_backend_available(),
        "python-flint is not installed",
    )
    def test_binary64_enclosure_contains_source_with_positive_ulp_radius(
        self,
    ) -> None:
        for source in (0.0, 0.1, -2.5, 1e-200, 1e200):
            with self.subTest(source=source):
                enclosed = chapter6_enclose_binary64(source)
                self.assertTrue(enclosed.contains(source))
                self.assertGreaterEqual(
                    float(enclosed.rad()),
                    math.ulp(source),
                )


class Chapter6ArbBlockJetTests(unittest.TestCase):
    def test_block_jet_rejects_invalid_shapes_before_backend(self) -> None:
        invalid = (
            ([], ValueError),
            ([[[1.0]], [[1.0]], [[1.0]], [[1.0]], [[1.0]], [[1.0]]], ValueError),
            ([[[1.0, 2.0]]], ValueError),
            ([[[1.0, 0.0], [0.0, 1.0]], [[1.0]]], ValueError),
            ([[[True]]], TypeError),
            ([[[math.inf]]], ValueError),
        )
        for coefficients, error in invalid:
            with self.subTest(coefficients=coefficients):
                with self.assertRaises(error):
                    evaluate_chapter6_arb_matrix_exponential_jet(
                        coefficients,
                        contour_length=1.0,
                    )

    @unittest.skipUnless(
        chapter6_arb_backend_available(),
        "python-flint is not installed",
    )
    def test_upper_block_toeplitz_layout(self) -> None:
        coefficients = (
            ((1.0, 2.0), (3.0, 4.0)),
            ((5.0, 6.0), (7.0, 8.0)),
            ((9.0, 10.0), (11.0, 12.0)),
        )
        matrix = chapter6_arb_block_toeplitz_matrix(coefficients)

        self.assertEqual(matrix.nrows(), 6)
        self.assertEqual(matrix.ncols(), 6)
        for block_row in range(3):
            for block_column in range(3):
                for row in range(2):
                    for column in range(2):
                        entry = matrix[2 * block_row + row, 2 * block_column + column]
                        if block_column < block_row:
                            self.assertEqual(float(entry.mid()), 0.0)
                            self.assertEqual(float(entry.rad()), 0.0)
                        else:
                            expected = coefficients[
                                block_column - block_row
                            ][row][column]
                            self.assertTrue(entry.contains(expected))

    @unittest.skipUnless(
        chapter6_arb_backend_available(),
        "python-flint is not installed",
    )
    def test_scalar_affine_jet_contains_analytic_coefficients(self) -> None:
        base = 0.2
        direction = -0.35
        contour = 1.7
        coefficients = (
            ((base,),),
            ((direction,),),
            ((0.0,),),
            ((0.0,),),
            ((0.0,),),
        )

        result = evaluate_chapter6_arb_matrix_exponential_jet(
            coefficients,
            contour_length=contour,
            precision_bits=128,
        )

        self.assertIsInstance(result, Chapter6ArbMatrixExponentialJet)
        self.assertEqual(result.order, 4)
        self.assertEqual(result.block_size, 1)
        for order, block in enumerate(result.coefficient_blocks):
            expected = (
                math.exp(contour * base)
                * (contour * direction) ** order
                / math.factorial(order)
            )
            self.assertTrue(block[0, 0].contains(expected))
        self.assertTrue(result.binary64_inputs_enclosed)
        self.assertTrue(result.block_jet_arithmetic_closed)
        self.assertTrue(result.closed)
        self.assertGreater(result.maximum_input_radius, 0.0)
        self.assertGreater(result.maximum_output_radius, 0.0)
        self.assertFalse(result.finite_length_interval_certified)
        self.assertFalse(result.finite_low_tensor_certified)
        self.assertFalse(result.continuum_coercivity)

    @unittest.skipUnless(
        chapter6_arb_backend_available(),
        "python-flint is not installed",
    )
    def test_scalar_quadratic_jet_uses_second_generator_coefficient(self) -> None:
        base = -0.1
        linear = 0.4
        quadratic = -0.3
        contour = 2.0
        coefficients = (
            ((base,),),
            ((linear,),),
            ((quadratic,),),
        )

        result = evaluate_chapter6_arb_matrix_exponential_jet(
            coefficients,
            contour_length=contour,
            precision_bits=128,
        )

        expected_second = math.exp(contour * base) * (
            contour * quadratic
            + 0.5 * (contour * linear) ** 2
        )
        self.assertTrue(result.coefficient_blocks[2][0, 0].contains(expected_second))

    @unittest.skipUnless(
        chapter6_arb_backend_available(),
        "python-flint is not installed",
    )
    def test_pre_enclosed_coefficient_balls_preserve_input_width(self) -> None:
        from flint import arb, arb_mat

        base = arb_mat([[arb("0.2 +/- 0.01")]])
        direction = arb_mat([[arb("-0.3 +/- 0.02")]])
        contour = arb("1.0 +/- 0.005")

        result = evaluate_chapter6_arb_matrix_exponential_jet_balls(
            (base, direction),
            contour_length_ball=contour,
            precision_bits=128,
        )

        self.assertGreaterEqual(result.maximum_input_radius, 0.02)
        for base_endpoint in (0.19, 0.21):
            for direction_endpoint in (-0.32, -0.28):
                for contour_endpoint in (0.995, 1.005):
                    expected_zero = math.exp(contour_endpoint * base_endpoint)
                    expected_one = (
                        expected_zero
                        * contour_endpoint
                        * direction_endpoint
                    )
                    self.assertTrue(
                        result.coefficient_blocks[0][0, 0].contains(
                            expected_zero
                        )
                    )
                    self.assertTrue(
                        result.coefficient_blocks[1][0, 0].contains(
                            expected_one
                        )
                    )
        self.assertTrue(result.binary64_inputs_enclosed)
        self.assertTrue(result.closed)


@unittest.skipUnless(
    chapter6_arb_backend_available(),
    "python-flint is not installed",
)
class Chapter6ArbBlockJetCheckerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.row = arb_checker._evaluate_row(full=True)

    def test_checker_full_row_closes_only_arithmetic_primitive(self) -> None:
        row = self.row
        self.assertIsNone(arb_checker._failed_gate(row, expected_full=True))
        self.assertTrue(row.arb_backend_available)
        self.assertTrue(row.binary64_inputs_enclosed)
        self.assertTrue(row.block_jet_identity_enclosed)
        self.assertFalse(row.finite_length_interval_certified)
        self.assertFalse(row.finite_angular_interval_certified)
        self.assertFalse(row.finite_low_tensor_certified)
        self.assertFalse(row.continuum_source_enclosed)
        self.assertFalse(row.continuum_coercivity)

    def test_checker_rejects_identity_and_claim_promotion(self) -> None:
        from dataclasses import replace

        self.assertEqual(
            arb_checker._failed_gate(
                replace(self.row, scalar_affine_identity_enclosed=False),
                expected_full=True,
            ),
            "block_identity",
        )
        for flag in (
            "finite_length_interval_certified",
            "finite_angular_interval_certified",
            "finite_low_tensor_certified",
            "finite_low_block_certified",
            "low_projection_certified",
            "source_specific_p2_certified",
            "continuum_source_enclosed",
            "continuum_coercivity",
        ):
            with self.subTest(flag=flag):
                self.assertEqual(
                    arb_checker._failed_gate(
                        replace(self.row, **{flag: True}),
                        expected_full=True,
                    ),
                    "claim_boundary",
                )

    def test_checker_main_accepts_injected_full_row(self) -> None:
        self.assertEqual(
            arb_checker.main(
                ["--mode", "full"],
                row_evaluator=lambda full: self.row,
            ),
            0,
        )


if __name__ == "__main__":
    unittest.main()
