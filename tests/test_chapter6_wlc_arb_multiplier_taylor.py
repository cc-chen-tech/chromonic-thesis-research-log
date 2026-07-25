from __future__ import annotations

from fractions import Fraction
import math
from types import SimpleNamespace
import unittest

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_arb_multiplier_taylor import (
    _arb_integer_power,
    chapter6_homogeneous_multi_indices,
    chapter6_p246_multi_indices,
    evaluate_chapter6_arb_directional_taylor_frobenius_upper,
    evaluate_chapter6_arb_homogeneous_polynomial,
    evaluate_chapter6_arb_multiplier_taylor,
    evaluate_chapter6_arb_multiplier_taylor_direction_expansion_nd,
    evaluate_chapter6_arb_multiplier_taylor_nd,
    evaluate_chapter6_arb_multiplier_taylor_nd_from_directional_balls,
    evaluate_chapter6_arb_multiplier_taylor_affine_remainder_expansion,
    evaluate_chapter6_arb_multiplier_taylor_direction_expansion,
    evaluate_chapter6_arb_polynomial_direction_expansion,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    CHAPTER6_P246_TENSOR_DIRECTIONS,
    chapter6_p2468_anchored_fourth_frame,
    chapter6_symmetric_fourth_frame,
)


def _directional_balls(order, components):
    arb, _, _ = _load_flint()
    values = []
    for direction in CHAPTER6_P246_TENSOR_DIRECTIONS:
        homogeneous = sum(
            (
                coefficient
                * math.prod(
                    entry**power
                    for entry, power in zip(direction, alpha)
                )
                for alpha, coefficient in components.items()
            ),
            Fraction(0),
        )
        norm_squared = sum(entry * entry for entry in direction)
        norm_power = arb(norm_squared).sqrt() ** order
        values.append(
            arb(homogeneous.numerator)
            / arb(homogeneous.denominator)
            / norm_power
        )
    return tuple(values)


def _directional_balls_nd(order, components, directions):
    arb, _, _ = _load_flint()
    values = []
    for direction in directions:
        homogeneous = sum(
            (
                coefficient
                * math.prod(
                    entry**power
                    for entry, power in zip(direction, alpha)
                )
                for alpha, coefficient in components.items()
            ),
            Fraction(0),
        )
        norm = arb(sum(entry * entry for entry in direction)).sqrt()
        values.append(
            arb(homogeneous.numerator)
            / arb(homogeneous.denominator)
            / _arb_integer_power(norm, order, arb)
        )
    return tuple(values)


@unittest.skipUnless(
    chapter6_arb_backend_available(),
    "python-flint is not installed",
)
class Chapter6ArbMultiplierTaylorTests(unittest.TestCase):
    def test_directional_taylor_frobenius_stays_finite_across_zero(self):
        arb, _, _ = _load_flint()
        frame = chapter6_p2468_anchored_fourth_frame()
        directional = tuple(
            tuple(arb(0, "0.1") for _ in frame.directions)
            for _ in range(4)
        )

        bounds = evaluate_chapter6_arb_directional_taylor_frobenius_upper(
            directional,
            frame,
        )

        self.assertTrue(all(math.isfinite(bound) for bound in bounds))

    def test_directional_taylor_frobenius_matches_unit_repeated_tensors(self):
        frame = chapter6_p2468_anchored_fourth_frame()
        directional = tuple(
            _directional_balls_nd(
                order,
                {
                    (order, 0, 0, 0): Fraction(
                        1,
                        math.factorial(order),
                    )
                },
                frame.directions,
            )
            for order in range(1, 5)
        )

        bounds = evaluate_chapter6_arb_directional_taylor_frobenius_upper(
            directional,
            frame,
        )

        self.assertEqual(len(bounds), 4)
        for bound in bounds:
            self.assertGreaterEqual(bound, 1.0)
            self.assertLess(bound, 1.0 + 1e-12)

    def test_integer_power_stays_finite_for_interval_crossing_zero(self):
        arb, _, _ = _load_flint()
        interval = arb(0, "0.001")

        for exponent in range(5):
            value = _arb_integer_power(interval, exponent, arb)
            self.assertTrue(value.is_finite())

    def test_reconstructs_every_order_one_through_four(self):
        for order in range(1, 5):
            indices = chapter6_p246_multi_indices(order)
            components = {
                alpha: Fraction((-1) ** index * (index + 1), index + 3)
                for index, alpha in enumerate(indices)
            }
            result = evaluate_chapter6_arb_homogeneous_polynomial(
                order,
                _directional_balls(order, components),
            )

            self.assertTrue(result.closed)
            self.assertEqual(tuple(result.coefficient_balls), indices)
            for alpha, expected in components.items():
                self.assertTrue(
                    result.coefficient_balls[alpha].contains(
                        expected.numerator / expected.denominator
                    )
                )

    def test_direction_expansion_matches_direct_polynomial(self):
        arb, _, _ = _load_flint()
        components = {
            (4, 0, 0): Fraction(2, 3),
            (2, 1, 1): Fraction(-3, 5),
            (0, 2, 2): Fraction(7, 11),
            (1, 0, 3): Fraction(5, 13),
        }
        polynomial = evaluate_chapter6_arb_homogeneous_polynomial(
            4,
            _directional_balls(4, components),
        )
        base_exact = (Fraction(1, 10), Fraction(-1, 20), Fraction(1, 30))
        direction_exact = (Fraction(3, 5), Fraction(4, 5), Fraction(0))
        base = tuple(
            arb(value.numerator) / arb(value.denominator) for value in base_exact
        )
        direction = tuple(
            arb(value.numerator) / arb(value.denominator)
            for value in direction_exact
        )
        expansion = evaluate_chapter6_arb_polynomial_direction_expansion(
            polynomial,
            base,
            direction,
        )

        for sample in (Fraction(-1, 7), Fraction(0), Fraction(2, 9)):
            direct = sum(
                (
                    coefficient
                    * math.prod(
                        (
                            value + sample * step
                        )
                        ** power
                        for value, step, power in zip(
                            base_exact,
                            direction_exact,
                            alpha,
                        )
                    )
                    for alpha, coefficient in components.items()
                ),
                Fraction(0),
            )
            evaluated = sum(
                coefficient
                * arb(sample.numerator) ** power
                / arb(sample.denominator) ** power
                for power, coefficient in enumerate(expansion)
            )
            self.assertTrue(evaluated.contains(float(direct)))

    def test_rejects_wrong_order_or_direction_count(self):
        balls = _directional_balls(2, {(2, 0, 0): Fraction(1)})
        with self.assertRaisesRegex(ValueError, "one through four"):
            evaluate_chapter6_arb_homogeneous_polynomial(0, balls)
        with self.assertRaisesRegex(ValueError, "15 directional"):
            evaluate_chapter6_arb_homogeneous_polynomial(2, balls[:-1])

    def test_combined_multiplier_taylor_reproduces_directional_jets(self):
        arb, _, _ = _load_flint()
        directional_by_order = {
            order: _directional_balls(
                order,
                {
                    alpha: Fraction(index + 1, index + order + 2)
                    for index, alpha in enumerate(
                        chapter6_p246_multi_indices(order)
                    )
                },
            )
            for order in range(1, 5)
        }
        jets = tuple(
            SimpleNamespace(
                closed=True,
                multiplier_coefficient_balls=(
                    arb(0),
                    *(directional_by_order[order][index] for order in range(1, 5)),
                ),
            )
            for index in range(15)
        )
        taylor = evaluate_chapter6_arb_multiplier_taylor(jets)
        self.assertTrue(taylor.closed)

        direction = CHAPTER6_P246_TENSOR_DIRECTIONS[12]
        norm = arb(sum(entry * entry for entry in direction)).sqrt()
        normalized = tuple(arb(entry) / norm for entry in direction)
        expansion = evaluate_chapter6_arb_multiplier_taylor_direction_expansion(
            taylor,
            (arb(0), arb(0), arb(0)),
            normalized,
        )
        for order in range(1, 5):
            self.assertTrue(
                expansion[order].overlaps(directional_by_order[order][12])
            )
        repeated = evaluate_chapter6_arb_multiplier_taylor_direction_expansion(
            taylor,
            (arb(0), arb(0), arb(0)),
            normalized,
        )
        for first, second in zip(expansion, repeated):
            self.assertEqual(str(first), str(second))
            self.assertTrue(first.is_finite())

    def test_affine_remainder_preserves_linear_interval_cancellation(self):
        arb, _, _ = _load_flint()
        directional_by_order = {
            1: _directional_balls(
                1,
                {
                    (1, 0, 0): Fraction(1),
                    (0, 1, 0): Fraction(2),
                    (0, 0, 1): Fraction(3),
                },
            ),
            **{
                order: _directional_balls(
                    order,
                    {alpha: Fraction(0) for alpha in chapter6_p246_multi_indices(order)},
                )
                for order in range(2, 5)
            },
        }
        jets = tuple(
            SimpleNamespace(
                closed=True,
                multiplier_coefficient_balls=(
                    arb(0),
                    *(directional_by_order[order][index] for order in range(1, 5)),
                ),
            )
            for index in range(15)
        )
        taylor = evaluate_chapter6_arb_multiplier_taylor(jets)
        interval = arb(0, "0.01")
        expansion = (
            evaluate_chapter6_arb_multiplier_taylor_affine_remainder_expansion(
                taylor,
                (1.0, 2.0, 3.0),
                (interval, interval, interval),
                (arb(1), arb(0), arb(0)),
            )
        )

        self.assertTrue(all(value.contains(0) for value in expansion))
        self.assertLess(float(expansion[0].rad()), 1e-12)

    def test_p2468_multiplier_taylor_reconstructs_every_order(self):
        arb, _, _ = _load_flint()
        frame = chapter6_p2468_anchored_fourth_frame()
        directional_by_order = {}
        components_by_order = {}
        for order in range(1, 5):
            indices = chapter6_homogeneous_multi_indices(order, 4)
            components = {
                alpha: Fraction(
                    (-1) ** index * (index + 1),
                    index + order + 3,
                )
                for index, alpha in enumerate(indices)
            }
            components_by_order[order] = components
            directional_by_order[order] = _directional_balls_nd(
                order,
                components,
                frame.directions,
            )
        jets = tuple(
            SimpleNamespace(
                closed=True,
                multiplier_coefficient_balls=(
                    arb(0),
                    *(
                        directional_by_order[order][direction_index]
                        for order in range(1, 5)
                    ),
                ),
            )
            for direction_index in range(frame.component_count)
        )
        taylor = evaluate_chapter6_arb_multiplier_taylor_nd(jets, frame)

        self.assertTrue(taylor.closed)
        self.assertEqual(taylor.dimension, 4)
        for polynomial, order in zip(
            taylor.homogeneous_polynomials,
            range(1, 5),
        ):
            self.assertEqual(
                tuple(polynomial.coefficient_balls),
                chapter6_homogeneous_multi_indices(order, 4),
            )
            for alpha, expected in components_by_order[order].items():
                self.assertTrue(
                    polynomial.coefficient_balls[alpha].contains(
                        expected.numerator / expected.denominator
                    )
                )

        restored = (
            evaluate_chapter6_arb_multiplier_taylor_nd_from_directional_balls(
                tuple(
                    directional_by_order[order]
                    for order in range(1, 5)
                ),
                frame,
            )
        )
        self.assertTrue(restored.closed)
        for original, replayed in zip(
            taylor.homogeneous_polynomials,
            restored.homogeneous_polynomials,
        ):
            self.assertEqual(
                tuple(original.coefficient_balls),
                tuple(replayed.coefficient_balls),
            )
            for alpha in original.coefficient_balls:
                self.assertTrue(
                    original.coefficient_balls[alpha].overlaps(
                        replayed.coefficient_balls[alpha]
                    )
                )

        direction = frame.directions[-1]
        norm = arb(sum(entry * entry for entry in direction)).sqrt()
        normalized = tuple(arb(entry) / norm for entry in direction)
        expansion = (
            evaluate_chapter6_arb_multiplier_taylor_direction_expansion_nd(
                taylor,
                (arb(0),) * 4,
                normalized,
            )
        )
        for order in range(1, 5):
            self.assertTrue(
                expansion[order].overlaps(
                    directional_by_order[order][-1]
                )
            )

    def test_six_dimensional_multiplier_taylor_reconstructs_every_order(self):
        arb, _, _ = _load_flint()
        frame = chapter6_symmetric_fourth_frame(6)
        directional_by_order = {}
        components_by_order = {}
        for order in range(1, 5):
            indices = chapter6_homogeneous_multi_indices(order, 6)
            components = {
                alpha: Fraction(
                    (-1) ** index * (index + 1),
                    index + order + 7,
                )
                for index, alpha in enumerate(indices)
            }
            components_by_order[order] = components
            directional_by_order[order] = _directional_balls_nd(
                order,
                components,
                frame.directions,
            )
        jets = tuple(
            SimpleNamespace(
                closed=True,
                multiplier_coefficient_balls=(
                    arb(0),
                    *(
                        directional_by_order[order][direction_index]
                        for order in range(1, 5)
                    ),
                ),
            )
            for direction_index in range(frame.component_count)
        )

        taylor = evaluate_chapter6_arb_multiplier_taylor_nd(jets, frame)

        self.assertTrue(taylor.closed)
        self.assertEqual(taylor.dimension, 6)
        for polynomial, order in zip(
            taylor.homogeneous_polynomials,
            range(1, 5),
        ):
            self.assertEqual(
                tuple(polynomial.coefficient_balls),
                chapter6_homogeneous_multi_indices(order, 6),
            )
            for alpha, expected in components_by_order[order].items():
                self.assertTrue(
                    polynomial.coefficient_balls[alpha].contains(
                        expected.numerator / expected.denominator
                    )
                )


if __name__ == "__main__":
    unittest.main()
