from __future__ import annotations

from fractions import Fraction
import math
import unittest

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    CHAPTER6_P246_FOURTH_MULTI_INDICES,
    CHAPTER6_P246_FOURTH_RECONSTRUCTION_INVERSE,
    CHAPTER6_P246_TENSOR_DIRECTIONS,
    evaluate_chapter6_arb_symmetric_fourth_tensor,
)


def _evaluation_matrix() -> tuple[tuple[Fraction, ...], ...]:
    return tuple(
        tuple(
            Fraction(
                math.factorial(4),
                math.prod(math.factorial(value) for value in (a, b, c)),
            )
            * x**a
            * y**b
            * z**c
            for a, b, c in CHAPTER6_P246_FOURTH_MULTI_INDICES
        )
        for x, y, z in CHAPTER6_P246_TENSOR_DIRECTIONS
    )


def _multiply_exact(
    left: tuple[tuple[Fraction, ...], ...],
    right: tuple[tuple[Fraction, ...], ...],
) -> tuple[tuple[Fraction, ...], ...]:
    return tuple(
        tuple(
            sum(
                (left[row][inner] * right[inner][column]
                 for inner in range(len(right))),
                Fraction(0),
            )
            for column in range(len(right[0]))
        )
        for row in range(len(left))
    )


def _exact_inverse() -> tuple[tuple[Fraction, ...], ...]:
    return tuple(
        tuple(Fraction(numerator, denominator) for numerator, denominator in row)
        for row in CHAPTER6_P246_FOURTH_RECONSTRUCTION_INVERSE
    )


def _directional_balls(
    components: dict[tuple[int, int, int], Fraction],
):
    arb, _, _ = _load_flint()
    values = []
    for x, y, z in CHAPTER6_P246_TENSOR_DIRECTIONS:
        homogeneous = sum(
            (
                coefficient
                * Fraction(
                    math.factorial(4),
                    math.prod(
                        math.factorial(value) for value in (a, b, c)
                    ),
                )
                * x**a
                * y**b
                * z**c
                for (a, b, c), coefficient in components.items()
            ),
            Fraction(0),
        )
        norm_fourth = (x * x + y * y + z * z) ** 2
        values.append(
            arb(homogeneous.numerator)
            / arb(homogeneous.denominator * norm_fourth)
        )
    return tuple(values)


class Chapter6ArbSymmetricFourthTensorFrameTests(unittest.TestCase):
    def test_declared_frame_has_fifteen_unique_nonzero_integer_directions(self):
        self.assertEqual(len(CHAPTER6_P246_TENSOR_DIRECTIONS), 15)
        self.assertEqual(len(set(CHAPTER6_P246_TENSOR_DIRECTIONS)), 15)
        for direction in CHAPTER6_P246_TENSOR_DIRECTIONS:
            self.assertEqual(len(direction), 3)
            self.assertTrue(all(isinstance(value, int) for value in direction))
            self.assertNotEqual(direction, (0, 0, 0))

    def test_stored_rational_inverse_is_exact(self):
        identity = _multiply_exact(_exact_inverse(), _evaluation_matrix())
        expected = tuple(
            tuple(Fraction(row == column) for column in range(15))
            for row in range(15)
        )
        self.assertEqual(identity, expected)
        self.assertEqual(
            max(
                denominator
                for row in CHAPTER6_P246_FOURTH_RECONSTRUCTION_INVERSE
                for _, denominator in row
            ),
            24,
        )


@unittest.skipUnless(
    chapter6_arb_backend_available(),
    "python-flint is not installed",
)
class Chapter6ArbSymmetricFourthTensorEvaluationTests(unittest.TestCase):
    def test_exact_frame_reconstructs_sparse_synthetic_tensor(self):
        components = {
            (4, 0, 0): Fraction(7, 5),
            (3, 1, 0): Fraction(-2, 7),
            (2, 1, 1): Fraction(3, 11),
            (0, 0, 4): Fraction(5, 13),
        }
        result = evaluate_chapter6_arb_symmetric_fourth_tensor(
            _directional_balls(components)
        )

        for alpha in CHAPTER6_P246_FOURTH_MULTI_INDICES:
            expected = components.get(alpha, Fraction(0))
            self.assertTrue(
                result.component_balls[alpha].contains(
                    expected.numerator / expected.denominator
                )
            )
        self.assertTrue(result.closed)
        self.assertTrue(result.symmetric_fourth_tensor_enclosed)
        self.assertFalse(result.finite_low_tensor_certified)
        self.assertFalse(result.continuum_source_enclosed)

    def test_coordinate_permutation_relabels_components(self):
        components = {
            (4, 0, 0): Fraction(2, 3),
            (3, 0, 1): Fraction(-4, 9),
            (1, 2, 1): Fraction(5, 8),
        }
        permuted = {
            (c, b, a): coefficient
            for (a, b, c), coefficient in components.items()
        }
        result = evaluate_chapter6_arb_symmetric_fourth_tensor(
            _directional_balls(permuted)
        )
        for (a, b, c), coefficient in components.items():
            self.assertTrue(
                result.component_balls[(c, b, a)].contains(
                    coefficient.numerator / coefficient.denominator
                )
            )

    def test_frobenius_upper_bound_encloses_exact_norm(self):
        components = {
            (4, 0, 0): Fraction(7, 5),
            (3, 1, 0): Fraction(-2, 7),
            (2, 1, 1): Fraction(3, 11),
            (0, 0, 4): Fraction(5, 13),
        }
        result = evaluate_chapter6_arb_symmetric_fourth_tensor(
            _directional_balls(components)
        )
        exact_squared = sum(
            Fraction(math.factorial(4), math.prod(math.factorial(v) for v in alpha))
            * coefficient**2
            for alpha, coefficient in components.items()
        )
        self.assertGreaterEqual(
            result.frobenius_norm_upper_bound,
            math.sqrt(float(exact_squared)),
        )

    def test_rejects_wrong_number_of_directional_values(self):
        balls = _directional_balls({(4, 0, 0): Fraction(1)})
        with self.assertRaisesRegex(ValueError, "exactly 15"):
            evaluate_chapter6_arb_symmetric_fourth_tensor(balls[:-1])
        with self.assertRaisesRegex(ValueError, "exactly 15"):
            evaluate_chapter6_arb_symmetric_fourth_tensor(balls + balls[:1])

    def test_rejects_nonfinite_directional_ball(self):
        arb, _, _ = _load_flint()
        balls = list(_directional_balls({(4, 0, 0): Fraction(1)}))
        balls[3] = arb("nan")
        with self.assertRaisesRegex(ValueError, "finite Arb"):
            evaluate_chapter6_arb_symmetric_fourth_tensor(balls)


if __name__ == "__main__":
    unittest.main()
