from __future__ import annotations

import math

import pytest

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
    chapter6_enclose_binary64,
    evaluate_chapter6_arb_matrix_exponential_jet_balls,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _arb_matrix_series_product,
)
from chromonic.chapter6_wlc_correlated_response import (
    _arb_resolvent_series,
    evaluate_chapter6_arb_correlated_one_high_jet,
    evaluate_chapter6_arb_correlated_two_high_second_jet,
)
from chromonic.chapter6_wlc_projection_exterior import (
    evaluate_chapter6_arb_cubic_magnitude_frobenius_upper,
    evaluate_chapter6_arb_fixed_mass_multiplier_majorant,
    evaluate_chapter6_arb_marked_coefficient_perturbation_jet,
    evaluate_chapter6_arb_marked_departure_aggregate_mass_jet,
    evaluate_chapter6_arb_marked_block_departure_one_high_jet,
    evaluate_chapter6_arb_marked_block_projection_exterior_common_jet,
    evaluate_chapter6_arb_marked_block_projection_exterior_one_high_tensor,
    evaluate_chapter6_arb_marked_block_projection_exterior_one_high_quadratic_tensor,
    evaluate_chapter6_arb_marked_block_projection_exterior_one_high_second_jet,
    evaluate_chapter6_arb_marked_block_projection_exterior_one_high_jet,
    evaluate_chapter6_arb_marked_block_projection_exterior_two_high_second_jet,
    evaluate_chapter6_arb_marked_block_projection_exterior_two_high_quadratic_tensor,
    evaluate_chapter6_arb_marked_tail_aggregate_mass_jet,
    evaluate_chapter6_arb_projection_exterior_one_high_jet,
    evaluate_chapter6_arb_projection_exterior_one_high_tensor,
    evaluate_chapter6_arb_quartic_magnitude_frobenius_upper,
    evaluate_chapter6_arb_rectangular_frobenius_upper,
    evaluate_chapter6_structured_source_tail_shell_bound,
)
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    chapter6_p2468_anchored_cubic_frame,
)
from chromonic.chapter6_wlc_arb_symmetric_quadratic import (
    chapter6_p2468_anchored_quadratic_frame,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    chapter6_symmetric_fourth_frame,
)


pytestmark = pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is required for projection-exterior tests",
)


def _matrix(values, arb_mat):
    result = arb_mat(len(values), len(values[0]))
    for row, entries in enumerate(values):
        for column, value in enumerate(entries):
            result[row, column] = value
    return result


def _aggregate_mass_series(
    generator_blocks,
    activity,
    arb,
    arb_mat,
    *,
    output_row=0,
    output_column=0,
):
    exponential = evaluate_chapter6_arb_matrix_exponential_jet_balls(
        generator_blocks,
        contour_length_ball=arb(1),
    )
    transfer = exponential.coefficient_blocks
    resolvent = _arb_resolvent_series(transfer, arb_mat)
    squared = _arb_matrix_series_product(resolvent, resolvent, arb_mat)
    aggregate = tuple(
        activity
        * (
            value[output_row, output_column]
            - (
                arb(1)
                if order == 0 and output_row == output_column
                else arb(0)
            )
        )
        for order, value in enumerate(resolvent)
    )
    mass = tuple(
        activity
        * (
            left[output_row, output_column]
            - right[output_row, output_column]
        )
        for left, right in zip(squared, resolvent)
    )
    return aggregate, mass


def _exact_marked_departure_matrix(matrix, arb_mat):
    result = arb_mat(3, 3)
    result[0, 0] = matrix[0, 0]
    result[2, 0] = matrix[1, 0]
    for row in range(2):
        for column in range(2):
            result[1 + row, 1 + column] = matrix[row, column]
    return result


def _exact_marked_tail_matrix(matrix, arb_mat):
    result = arb_mat(5, 5)
    for output in range(2):
        for input_index in range(2):
            result[output, input_index] = matrix[output, input_index]
            result[3 + output, 3 + input_index] = matrix[
                output,
                input_index,
            ]
        result[2, output] = matrix[2, output]
        result[2, 3 + output] = matrix[2, output]
        result[3 + output, 2] = matrix[output, 2]
    result[2, 2] = matrix[2, 2]
    return result


def test_marked_majorant_contains_exact_projection_exterior_response():
    arb, arb_mat, _ = _load_flint()
    base = _matrix(
        ((arb("-0.8"), arb("0.12")), (arb("0.12"), arb("-3.0"))),
        arb_mat,
    )
    common = (
        _matrix(
            ((arb("0.08"), arb("-0.03")), (arb("-0.03"), arb("0.04"))),
            arb_mat,
        ),
        _matrix(
            ((arb("-0.01"), arb("0.002")), (arb("0.002"), arb("0.005"))),
            arb_mat,
        ),
        _matrix(
            ((arb("0.001"), arb(0)), (arb(0), arb("-0.0005"))),
            arb_mat,
        ),
    )
    high = _matrix(
        ((arb("0.2"), arb("-0.05")), (arb("-0.05"), arb("0.1"))),
        arb_mat,
    )
    full = evaluate_chapter6_arb_correlated_one_high_jet(
        generator_coefficient_blocks=(base, *common),
        high_direction_ball=high,
        activity_ball=arb("0.8"),
        molecular_density_ball=arb("2.0"),
        spectral_gap_lower=0.7,
    )
    projected = evaluate_chapter6_arb_correlated_one_high_jet(
        generator_coefficient_blocks=tuple(
            _matrix(((block[0, 0],),), arb_mat)
            for block in (base, *common)
        ),
        high_direction_ball=_matrix(((high[0, 0],),), arb_mat),
        activity_ball=arb("0.8"),
        molecular_density_ball=arb("2.0"),
        spectral_gap_lower=0.7,
    )
    exact_exterior = (
        full.normalized_one_high_third_derivative_ball
        - projected.normalized_one_high_third_derivative_ball
    )
    majorant = evaluate_chapter6_arb_projection_exterior_one_high_jet(
        projected_spectral_upper=-0.8,
        exterior_spectral_upper=-3.0,
        base_cross_norm_upper=0.12,
        common_taylor_block_norms=(
            ((0.08, 0.03), (0.03, 0.04)),
            ((0.01, 0.002), (0.002, 0.005)),
            ((0.001, 0.0), (0.0, 0.0005)),
        ),
        high_block_norms=((0.2, 0.05), (0.05, 0.1)),
        activity_prefactor=0.8,
        molecular_density=2.0,
    )

    assert majorant.closed
    assert majorant.exterior_response_upper >= float(
        abs(exact_exterior).upper()
    )
    assert majorant.marked_majorant_spectral_upper < 0.0
    assert majorant.finite_projection_error_certified
    assert not majorant.continuum_source_enclosed


def test_marked_majorant_rejects_nondecaying_comparison():
    with pytest.raises(ValueError, match="must decay"):
        evaluate_chapter6_arb_projection_exterior_one_high_jet(
            projected_spectral_upper=-0.1,
            exterior_spectral_upper=-0.2,
            base_cross_norm_upper=1.0,
            common_taylor_block_norms=(
                ((0.1, 0.1), (0.1, 0.1)),
                ((0.1, 0.1), (0.1, 0.1)),
                ((0.1, 0.1), (0.1, 0.1)),
            ),
            high_block_norms=((0.1, 0.1), (0.1, 0.1)),
            activity_prefactor=math.nextafter(0.8, math.inf),
            molecular_density=2.0,
        )


def test_marked_directional_bounds_reconstruct_finite_cubic_error():
    frame = chapter6_p2468_anchored_cubic_frame()
    common = (
        ((0.08, 0.03), (0.03, 0.04)),
        ((0.01, 0.002), (0.002, 0.005)),
        ((0.001, 0.0), (0.0, 0.0005)),
    )
    result = evaluate_chapter6_arb_projection_exterior_one_high_tensor(
        projected_spectral_upper=-0.8,
        exterior_spectral_upper=-3.0,
        base_cross_norm_upper=0.12,
        common_taylor_block_norm_families=(
            (common,) * frame.component_count
        ),
        high_block_norms=((0.2, 0.05), (0.05, 0.1)),
        activity_prefactor=0.8,
        molecular_density=2.0,
        frame=frame,
    )

    assert result.closed
    assert result.direction_count == frame.component_count
    assert result.fixed_slot_cubic_frobenius_upper > 0.0
    assert result.embedded_fourth_frobenius_upper >= (
        2.0 * result.fixed_slot_cubic_frobenius_upper
    )
    assert result.maximum_directional_exterior_upper > 0.0
    assert result.finite_projection_error_certified
    assert not result.continuum_coercivity


def test_marked_multiblock_majorant_retains_finite_buffer():
    result = (
        evaluate_chapter6_arb_marked_block_projection_exterior_one_high_jet(
            base_comparison_matrix=(
                (-0.8, 0.1, 0.0),
                (0.1, -2.0, 0.2),
                (0.0, 0.2, -4.0),
            ),
            common_taylor_block_norm_matrices=(
                (
                    (0.08, 0.03, 0.0),
                    (0.03, 0.04, 0.01),
                    (0.0, 0.01, 0.02),
                ),
                (
                    (0.01, 0.0, 0.0),
                    (0.0, 0.005, 0.0),
                    (0.0, 0.0, 0.003),
                ),
                (
                    (0.001, 0.0, 0.0),
                    (0.0, 0.0005, 0.0),
                    (0.0, 0.0, 0.0002),
                ),
            ),
            high_block_norm_matrix=(
                (0.2, 0.05, 0.0),
                (0.05, 0.1, 0.03),
                (0.0, 0.03, 0.08),
            ),
            endpoint_block_index=0,
            activity_prefactor=math.nextafter(0.8, math.inf),
            molecular_density=2.0,
        )
    )

    assert result.closed
    assert result.block_count == 3
    assert result.finite_block_count == 2
    assert result.marked_dimension == 5
    assert result.base_comparison_spectral_upper < 0.0
    assert result.exterior_response_upper > 0.0
    assert result.finite_projection_error_certified


def test_marked_multiblock_directional_bounds_reconstruct_cubic_tensor():
    frame = chapter6_p2468_anchored_cubic_frame()
    common = (
        (
            (0.08, 0.03, 0.0),
            (0.03, 0.04, 0.01),
            (0.0, 0.01, 0.02),
        ),
        (
            (0.01, 0.0, 0.0),
            (0.0, 0.005, 0.0),
            (0.0, 0.0, 0.003),
        ),
        (
            (0.001, 0.0, 0.0),
            (0.0, 0.0005, 0.0),
            (0.0, 0.0, 0.0002),
        ),
    )
    result = (
        evaluate_chapter6_arb_marked_block_projection_exterior_one_high_tensor(
            base_comparison_matrix=(
                (-0.8, 0.1, 0.0),
                (0.1, -2.0, 0.2),
                (0.0, 0.2, -4.0),
            ),
            common_taylor_block_norm_families=(
                (common,) * frame.component_count
            ),
            high_block_norm_matrix=(
                (0.2, 0.05, 0.0),
                (0.05, 0.1, 0.03),
                (0.0, 0.03, 0.08),
            ),
            endpoint_block_index=0,
            activity_prefactor=math.nextafter(0.8, math.inf),
            molecular_density=2.0,
            frame=frame,
        )
    )

    assert result.closed
    assert result.direction_count == frame.component_count
    assert result.fixed_slot_cubic_frobenius_upper > 0.0
    assert result.embedded_fourth_frobenius_upper >= (
        2.0 * result.fixed_slot_cubic_frobenius_upper
    )
    assert result.finite_projection_error_certified
    assert not result.continuum_source_enclosed


def test_marked_two_high_schur_tail_bounds_full_minus_projection():
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec

    def matrix(values):
        return _matrix(
            tuple(tuple(arb(str(value)) for value in row) for row in values),
            arb_mat,
        )

    try:
        ctx.prec = 128
        full_blocks = (
            matrix(((-0.8, 0.04), (0.04, -1.4))),
            matrix(((0.12, 0.02), (0.02, -0.05))),
            matrix(((-0.01, 0.003), (0.003, 0.02))),
        )
        full_high = matrix(((0.2, 0.03), (0.03, -0.08)))
        projected_blocks = tuple(
            _matrix(((block[0, 0],),), arb_mat) for block in full_blocks
        )
        projected_high = _matrix(((full_high[0, 0],),), arb_mat)
        projected = evaluate_chapter6_arb_correlated_two_high_second_jet(
            common_generator_coefficient_blocks=projected_blocks,
            first_high_direction_ball=projected_high,
            second_high_direction_ball=projected_high,
            activity_ball=arb("0.8"),
            molecular_density_ball=arb("2.3"),
            spectral_gap_lower=0.7,
        )
        full = evaluate_chapter6_arb_correlated_two_high_second_jet(
            common_generator_coefficient_blocks=full_blocks,
            first_high_direction_ball=full_high,
            second_high_direction_ball=full_high,
            activity_ball=arb("0.8"),
            molecular_density_ball=arb("2.3"),
            spectral_gap_lower=0.7,
        )
        tail = (
            evaluate_chapter6_arb_marked_block_projection_exterior_two_high_second_jet(
                base_comparison_matrix=(
                    (-0.8, 0.04),
                    (0.04, -1.4),
                ),
                common_taylor_block_norm_matrices=(
                    ((0.12, 0.02), (0.02, 0.05)),
                    ((0.01, 0.003), (0.003, 0.02)),
                ),
                first_high_block_norm_matrix=(
                    (0.2, 0.03),
                    (0.03, 0.08),
                ),
                second_high_block_norm_matrix=(
                    (0.2, 0.03),
                    (0.03, 0.08),
                ),
                endpoint_block_index=0,
                activity_prefactor=0.8,
                molecular_density=2.3,
                projected_jet=projected,
            )
        )
    finally:
        ctx.prec = previous

    actual_difference = (
        full.fixed_mass_second_common_derivative_ball
        - projected.fixed_mass_second_common_derivative_ball
    )
    actual_base_difference = (
        full.fixed_mass_two_high_series[0]
        - projected.fixed_mass_two_high_series[0]
    )
    assert tail.closed
    assert tail.fixed_mass_second_common_derivative_upper >= float(
        abs(actual_difference).upper()
    )
    assert tail.fixed_mass_base_response_upper >= float(
        abs(actual_base_difference).upper()
    )
    assert tail.schur_tail_algebra_enclosed
    assert not tail.continuum_source_enclosed


def test_marked_two_high_schur_tails_reconstruct_quadratic_tensor():
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    frame = chapter6_p2468_anchored_quadratic_frame()
    try:
        ctx.prec = 128
        projected_jets = []
        for direction in frame.directions:
            scale = arb(sum(entry * entry for entry in direction)).sqrt()
            projected_jets.append(
                evaluate_chapter6_arb_correlated_two_high_second_jet(
                    common_generator_coefficient_blocks=(
                        _matrix(((arb("-0.8"),),), arb_mat),
                        _matrix(((arb("0.1") * scale,),), arb_mat),
                        _matrix(((arb("-0.01") * scale * scale,),), arb_mat),
                    ),
                    first_high_direction_ball=_matrix(
                        ((arb("0.2"),),),
                        arb_mat,
                    ),
                    second_high_direction_ball=_matrix(
                        ((arb("0.2"),),),
                        arb_mat,
                    ),
                    activity_ball=arb("0.8"),
                    molecular_density_ball=arb("2.3"),
                    spectral_gap_lower=0.7,
                )
            )
        result = (
            evaluate_chapter6_arb_marked_block_projection_exterior_two_high_quadratic_tensor(
                base_comparison_matrix=(
                    (-0.8, 0.04),
                    (0.04, -1.4),
                ),
                common_taylor_block_norm_families=tuple(
                    (
                        ((0.1, 0.02), (0.02, 0.05)),
                        ((0.01, 0.003), (0.003, 0.02)),
                    )
                    for _ in frame.directions
                ),
                first_high_block_norm_matrix=(
                    (0.2, 0.03),
                    (0.03, 0.08),
                ),
                second_high_block_norm_matrix=(
                    (0.2, 0.03),
                    (0.03, 0.08),
                ),
                endpoint_block_index=0,
                activity_prefactor=0.8,
                molecular_density=2.3,
                projected_jets=tuple(projected_jets),
                frame=frame,
            )
        )
    finally:
        ctx.prec = previous

    assert result.closed
    assert result.direction_count == frame.component_count
    assert result.fixed_slot_quadratic_frobenius_upper > 0.0
    assert result.maximum_base_response_exterior_upper > 0.0
    assert result.every_directional_schur_tail_enclosed
    assert result.finite_projection_error_certified
    assert not result.continuum_source_enclosed


def test_marked_multiblock_one_high_second_jet_retains_finite_buffer():
    result = (
        evaluate_chapter6_arb_marked_block_projection_exterior_one_high_second_jet(
            base_comparison_matrix=(
                (-0.8, 0.08, 0.0),
                (0.08, -2.0, 0.05),
                (0.0, 0.05, -6.0),
            ),
            common_taylor_block_norm_matrices=(
                ((0.2, 0.1, 0.0), (0.1, 0.2, 0.1), (0.0, 0.1, 0.2)),
                ((0.02, 0.0, 0.0), (0.0, 0.02, 0.0), (0.0, 0.0, 0.02)),
            ),
            high_block_norm_matrix=(
                (0.2, 0.1, 0.0),
                (0.1, 0.2, 0.1),
                (0.0, 0.1, 0.2),
            ),
            endpoint_block_index=0,
            activity_prefactor=0.8,
            molecular_density=2.3,
            precision_bits=128,
        )
    )

    assert result.closed
    assert result.marked_dimension == 5
    assert result.exterior_response_upper > 0.0


def test_marked_multiblock_one_high_quadratic_tensor_closes():
    frame = chapter6_p2468_anchored_quadratic_frame()
    common_family = (
        ((0.2, 0.1, 0.0), (0.1, 0.2, 0.1), (0.0, 0.1, 0.2)),
        ((0.02, 0.0, 0.0), (0.0, 0.02, 0.0), (0.0, 0.0, 0.02)),
    )
    result = (
        evaluate_chapter6_arb_marked_block_projection_exterior_one_high_quadratic_tensor(
            base_comparison_matrix=(
                (-0.8, 0.08, 0.0),
                (0.08, -2.0, 0.05),
                (0.0, 0.05, -6.0),
            ),
            common_taylor_block_norm_families=(
                common_family,
            )
            * frame.component_count,
            high_block_norm_matrix=(
                (0.2, 0.1, 0.0),
                (0.1, 0.2, 0.1),
                (0.0, 0.1, 0.2),
            ),
            endpoint_block_index=0,
            activity_prefactor=0.8,
            molecular_density=2.3,
            frame=frame,
            precision_bits=128,
        )
    )

    assert result.closed
    assert result.fixed_slot_quadratic_frobenius_upper > 0.0
    assert result.embedded_cubic_frobenius_upper > 0.0


def test_marked_common_fourth_majorant_contains_exact_projection_error():
    from chromonic.chapter6_wlc_arb_block_jet import (
        evaluate_chapter6_arb_matrix_exponential_jet_balls,
    )
    from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
        evaluate_chapter6_arb_infinite_length_mass_jet,
    )

    arb, arb_mat, _ = _load_flint()
    signed = (
        _matrix(
            ((arb("-0.8"), arb("0.12")), (arb("0.12"), arb("-3.0"))),
            arb_mat,
        ),
        _matrix(
            ((arb("0.08"), arb("-0.03")), (arb("-0.03"), arb("0.04"))),
            arb_mat,
        ),
        _matrix(
            ((arb("-0.01"), arb("0.002")), (arb("0.002"), arb("0.005"))),
            arb_mat,
        ),
        _matrix(
            ((arb("0.001"), arb(0)), (arb(0), arb("-0.0005"))),
            arb_mat,
        ),
        _matrix(
            ((arb("-0.0002"), arb("0.0001")), (arb("0.0001"), arb("0.0003"))),
            arb_mat,
        ),
    )
    full_transfer = evaluate_chapter6_arb_matrix_exponential_jet_balls(
        signed,
        contour_length_ball=arb(1),
    )
    full = evaluate_chapter6_arb_infinite_length_mass_jet(
        full_transfer.coefficient_blocks,
        activity_ball=arb("0.8"),
        spectral_gap_lower=0.7,
    )
    projected_transfer = evaluate_chapter6_arb_matrix_exponential_jet_balls(
        tuple(_matrix(((block[0, 0],),), arb_mat) for block in signed),
        contour_length_ball=arb(1),
    )
    projected = evaluate_chapter6_arb_infinite_length_mass_jet(
        projected_transfer.coefficient_blocks,
        activity_ball=arb("0.8"),
        spectral_gap_lower=0.7,
    )
    exact = (
        math.factorial(4)
        * (
            full.aggregate_coefficient_balls[4]
            - projected.aggregate_coefficient_balls[4]
        )
        / arb("2.0")
    )
    exact_mass = tuple(
        full.mass_coefficient_balls[order]
        - projected.mass_coefficient_balls[order]
        for order in range(5)
    )
    exact_susceptibility = (
        full.susceptibility_ball - projected.susceptibility_ball
    )
    majorant = (
        evaluate_chapter6_arb_marked_block_projection_exterior_common_jet(
            base_comparison_matrix=(
                (
                    math.nextafter(-0.8, math.inf),
                    math.nextafter(0.12, math.inf),
                ),
                (
                    math.nextafter(0.12, math.inf),
                    math.nextafter(-3.0, math.inf),
                ),
            ),
            common_taylor_block_norm_matrices=(
                ((0.08, 0.03), (0.03, 0.04)),
                ((0.01, 0.002), (0.002, 0.005)),
                ((0.001, 0.0), (0.0, 0.0005)),
                ((0.0002, 0.0001), (0.0001, 0.0003)),
            ),
            endpoint_block_index=0,
            activity_prefactor=math.nextafter(0.8, math.inf),
            molecular_density=2.0,
        )
    )

    assert majorant.closed
    assert majorant.order == 4
    assert majorant.marked_dimension == 3
    assert majorant.exterior_response_upper >= float(abs(exact).upper())
    assert len(majorant.exterior_mass_coefficient_uppers) == 5
    assert all(
        upper >= abs(float(value.mid()))
        for upper, value in zip(
            majorant.exterior_mass_coefficient_uppers,
            exact_mass,
        )
    )
    assert majorant.exterior_susceptibility_upper >= abs(
        float(exact_susceptibility.mid())
    )
    assert majorant.finite_projection_error_certified
    assert not majorant.continuum_source_enclosed


def test_quartic_magnitude_reconstruction_is_finite_and_fail_closed():
    frame = chapter6_symmetric_fourth_frame(2)
    result = evaluate_chapter6_arb_quartic_magnitude_frobenius_upper(
        (0.1,) * frame.component_count,
        frame=frame,
    )

    assert result >= 0.1
    assert math.isfinite(result)
    with pytest.raises(ValueError, match="match the fourth frame"):
        evaluate_chapter6_arb_quartic_magnitude_frobenius_upper(
            (0.1,) * (frame.component_count - 1),
            frame=frame,
        )


def test_positive_multiplier_majorant_contains_full_fixed_mass_jet():
    from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
        evaluate_chapter6_arb_fixed_mass_direction_jet,
        evaluate_chapter6_arb_infinite_length_mass_jet,
    )
    from chromonic.chapter6_wlc_arb_block_jet import (
        evaluate_chapter6_arb_matrix_exponential_jet_balls,
    )

    arb, arb_mat, _ = _load_flint()
    shifted_base = _matrix(((-0.8, 0.12), (0.12, -3.0)), arb_mat)
    base_transfer = evaluate_chapter6_arb_matrix_exponential_jet_balls(
        (shifted_base,),
        contour_length_ball=arb(1),
    )
    base_mass = evaluate_chapter6_arb_infinite_length_mass_jet(
        base_transfer.coefficient_blocks,
        activity_ball=arb("0.8"),
        spectral_gap_lower=0.7,
    )
    target = float(base_mass.mass_coefficient_balls[0].mid())
    direction = ((0.08, -0.03), (-0.03, 0.04))
    actual = evaluate_chapter6_arb_fixed_mass_direction_jet(
        generator=((-0.3, 0.12), (0.12, -2.5)),
        gaunt_matrices=(
            tuple(tuple(-value for value in row) for row in direction),
        ),
        interaction_weights=(1.0,),
        direction_coordinates=(1.0,),
        lambda_effective=0.5,
        activity_prefactor=0.8,
        target_molecular_density=target,
        spectral_gap_lower=0.7,
        length_cutoff=1,
        precision_bits=128,
        exact_infinite_length=True,
        maximum_order=4,
    )
    majorant = evaluate_chapter6_arb_fixed_mass_multiplier_majorant(
        base_comparison_matrix=((-0.8, 0.12), (0.12, -3.0)),
        physical_direction_block_norm_matrix=((0.08, 0.03), (0.03, 0.04)),
        activity_prefactor=0.8,
        molecular_density=target,
        susceptibility_lower=float(actual.all_length_susceptibility_ball.lower()),
    )

    assert actual.closed
    assert majorant.closed
    assert len(majorant.multiplier_coefficient_uppers) == 4
    assert majorant.normalized_fourth_response_upper >= float(
        abs(actual.normalized_fourth_derivative_ball).upper()
    )
    assert all(
        upper >= float(abs(coefficient).upper())
        for upper, coefficient in zip(
            majorant.multiplier_coefficient_uppers,
            actual.multiplier_coefficient_balls[1:],
        )
    )


def test_marked_coefficient_perturbation_contains_signed_jet_difference():
    from chromonic.chapter6_wlc_arb_block_jet import (
        evaluate_chapter6_arb_matrix_exponential_jet_balls,
    )
    from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
        evaluate_chapter6_arb_infinite_length_mass_jet,
    )

    arb, arb_mat, _ = _load_flint()
    signed_common = (
        _matrix(((-0.8, 0.12), (0.12, -3.0)), arb_mat),
        _matrix(((0.08, -0.03), (-0.03, 0.04)), arb_mat),
        _matrix(((-0.01, 0.002), (0.002, 0.005)), arb_mat),
        _matrix(((0.001, 0.0), (0.0, -0.0005)), arb_mat),
        _matrix(((-0.0002, 0.0001), (0.0001, 0.0003)), arb_mat),
    )
    signed_delta = (
        arb("0.0004"),
        arb("-0.0003"),
        arb("0.00002"),
        arb("-0.000001"),
        arb("0.0000002"),
    )
    signed_full = []
    for common, delta in zip(signed_common, signed_delta):
        block = _matrix(
            tuple(
                tuple(common[row, column] for column in range(2))
                for row in range(2)
            ),
            arb_mat,
        )
        for index in range(2):
            block[index, index] += delta
        signed_full.append(block)
    common_transfer = evaluate_chapter6_arb_matrix_exponential_jet_balls(
        signed_common,
        contour_length_ball=arb(1),
    )
    full_transfer = evaluate_chapter6_arb_matrix_exponential_jet_balls(
        tuple(signed_full),
        contour_length_ball=arb(1),
    )
    common_mass = evaluate_chapter6_arb_infinite_length_mass_jet(
        common_transfer.coefficient_blocks,
        activity_ball=arb("0.8"),
        spectral_gap_lower=0.7,
    )
    full_mass = evaluate_chapter6_arb_infinite_length_mass_jet(
        full_transfer.coefficient_blocks,
        activity_ball=arb("0.8"),
        spectral_gap_lower=0.7,
    )
    exact_mass_difference = tuple(
        full - common
        for full, common in zip(
            full_mass.mass_coefficient_balls,
            common_mass.mass_coefficient_balls,
        )
    )
    exact_fixed_mass_difference = math.factorial(4) * (
        full_mass.aggregate_coefficient_balls[4]
        - common_mass.aggregate_coefficient_balls[4]
        + arb("2.0") * signed_delta[4]
    ) / arb("2.0")

    majorant = evaluate_chapter6_arb_marked_coefficient_perturbation_jet(
        base_comparison_matrix=((-0.8, 0.12), (0.12, -3.0)),
        common_taylor_block_norm_matrices=(
            ((0.08, 0.03), (0.03, 0.04)),
            ((0.01, 0.002), (0.002, 0.005)),
            ((0.001, 0.0), (0.0, 0.0005)),
            ((0.0002, 0.0001), (0.0001, 0.0003)),
        ),
        perturbation_coefficient_uppers=tuple(
            float(abs(value)) for value in signed_delta
        ),
        endpoint_block_index=0,
        activity_prefactor=0.8,
        molecular_density=2.0,
    )

    assert majorant.closed
    assert all(
        upper >= abs(float(exact.mid()))
        for upper, exact in zip(
            majorant.mass_difference_coefficient_uppers,
            exact_mass_difference,
        )
    )
    assert majorant.normalized_fixed_mass_difference_upper >= float(
        abs(exact_fixed_mass_difference.mid())
    )


def test_marked_departure_majorant_counts_buffer_only_paths():
    arb, arb_mat, _ = _load_flint()
    base = _matrix(
        (
            (arb("-0.8"), arb("0.1"), arb(0)),
            (arb("0.1"), arb("-2.0"), arb(0)),
            (arb(0), arb(0), arb("-4.0")),
        ),
        arb_mat,
    )
    common = (
        _matrix(
            (
                (arb("0.08"), arb("-0.03"), arb(0)),
                (arb("-0.03"), arb("0.04"), arb(0)),
                (arb(0), arb(0), arb("0.02")),
            ),
            arb_mat,
        ),
        _matrix(
            (
                (arb("-0.01"), arb("0.002"), arb(0)),
                (arb("0.002"), arb("0.005"), arb(0)),
                (arb(0), arb(0), arb("0.003")),
            ),
            arb_mat,
        ),
        _matrix(
            (
                (arb("0.001"), arb(0), arb(0)),
                (arb(0), arb("-0.0005"), arb(0)),
                (arb(0), arb(0), arb("0.0002")),
            ),
            arb_mat,
        ),
    )
    high = _matrix(
        (
            (arb("0.2"), arb("-0.05"), arb(0)),
            (arb("-0.05"), arb("0.1"), arb(0)),
            (arb(0), arb(0), arb("0.08")),
        ),
        arb_mat,
    )
    full = evaluate_chapter6_arb_correlated_one_high_jet(
        generator_coefficient_blocks=(base, *common),
        high_direction_ball=high,
        activity_ball=arb("0.8"),
        molecular_density_ball=arb("2.0"),
        spectral_gap_lower=0.7,
    )
    projected = evaluate_chapter6_arb_correlated_one_high_jet(
        generator_coefficient_blocks=tuple(
            _matrix(((block[0, 0],),), arb_mat)
            for block in (base, *common)
        ),
        high_direction_ball=_matrix(((high[0, 0],),), arb_mat),
        activity_ball=arb("0.8"),
        molecular_density_ball=arb("2.0"),
        spectral_gap_lower=0.7,
    )
    exact_departure = (
        full.normalized_one_high_third_derivative_ball
        - projected.normalized_one_high_third_derivative_ball
    )
    majorant = evaluate_chapter6_arb_marked_block_departure_one_high_jet(
        base_comparison_matrix=(
            (-0.8, 0.1, 0.0),
            (0.1, -2.0, 0.0),
            (0.0, 0.0, -4.0),
        ),
        common_taylor_block_norm_matrices=(
            (
                (0.08, 0.03, 0.0),
                (0.03, 0.04, 0.0),
                (0.0, 0.0, 0.02),
            ),
            (
                (0.01, 0.002, 0.0),
                (0.002, 0.005, 0.0),
                (0.0, 0.0, 0.003),
            ),
            (
                (0.001, 0.0, 0.0),
                (0.0, 0.0005, 0.0),
                (0.0, 0.0, 0.0002),
            ),
        ),
        high_block_norm_matrix=(
            (0.2, 0.05, 0.0),
            (0.05, 0.1, 0.0),
            (0.0, 0.0, 0.08),
        ),
        endpoint_block_index=0,
        activity_prefactor=0.8,
        molecular_density=2.0,
    )

    assert majorant.closed
    assert majorant.marked_dimension == 4
    assert majorant.departure_response_upper > 0.0
    assert majorant.departure_response_upper >= float(
        abs(exact_departure).upper()
    )
    assert majorant.every_departure_path_enclosed


def test_marked_departure_aggregate_mass_jet_contains_exact_difference():
    arb, arb_mat, _ = _load_flint()
    ball = chapter6_enclose_binary64
    base = _matrix(
        ((ball(-0.8), ball(-0.12)), (ball(-0.12), ball(-3.0))),
        arb_mat,
    )
    direction = _matrix(
        ((ball(0.2), ball(-0.05)), (ball(-0.05), ball(-0.1))),
        arb_mat,
    )
    multiplier = tuple(
        ball(value) for value in (0.03, -0.002, 0.0001, -0.00001)
    )
    identity = _matrix(((arb(1), arb(0)), (arb(0), arb(1))), arb_mat)
    marked_identity = _matrix(
        (
            (arb(1), arb(0), arb(0)),
            (arb(0), arb(1), arb(0)),
            (arb(0), arb(0), arb(1)),
        ),
        arb_mat,
    )
    marked_blocks = (
        _exact_marked_departure_matrix(base, arb_mat),
        _exact_marked_departure_matrix(direction, arb_mat)
        - multiplier[0] * marked_identity,
        -multiplier[1] * marked_identity,
        -multiplier[2] * marked_identity,
        -multiplier[3] * marked_identity,
    )
    activity = ball(0.8)
    exact_aggregate, exact_mass = _aggregate_mass_series(
        marked_blocks,
        activity,
        arb,
        arb_mat,
        output_row=1,
        output_column=0,
    )

    result = evaluate_chapter6_arb_marked_departure_aggregate_mass_jet(
        base_comparison_matrix=((-0.8, 0.12), (0.12, -3.0)),
        direction_block_norm_matrix=((0.2, 0.05), (0.05, 0.1)),
        multiplier_coefficient_absolute_uppers=(
            0.03,
            0.002,
            0.0001,
            0.00001,
        ),
        endpoint_block_index=0,
        activity_prefactor=0.8,
        precision_bits=128,
    )

    assert result.closed
    assert result.order == 4
    assert result.marked_dimension == 3
    for order in range(5):
        aggregate_difference = exact_aggregate[order]
        mass_difference = exact_mass[order]
        assert result.aggregate_coefficient_upper_bounds[order] >= float(
            abs(aggregate_difference).upper()
        )
        assert result.mass_coefficient_upper_bounds[order] >= float(
            abs(mass_difference).upper()
        )
    assert result.every_departure_path_enclosed
    assert result.infinite_length_sum_certified
    assert len(result.length_moment_coefficient_upper_bounds) == 6
    assert (
        result.length_moment_coefficient_upper_bounds[0]
        == result.aggregate_coefficient_upper_bounds
    )
    assert (
        result.length_moment_coefficient_upper_bounds[1]
        == result.mass_coefficient_upper_bounds
    )
    assert not result.continuum_source_enclosed


def test_marked_tail_aggregate_mass_jet_ignores_buffer_only_paths():
    arb, arb_mat, _ = _load_flint()
    ball = chapter6_enclose_binary64
    base = _matrix(
        (
            (ball(-0.8), ball(0.12), ball(0.0)),
            (ball(0.12), ball(-2.0), ball(-0.08)),
            (ball(0.0), ball(-0.08), ball(-4.0)),
        ),
        arb_mat,
    )
    direction = _matrix(
        (
            (ball(0.2), ball(-0.05), ball(0.02)),
            (ball(-0.05), ball(-0.1), ball(0.03)),
            (ball(0.02), ball(0.03), ball(0.08)),
        ),
        arb_mat,
    )
    marked_identity = _matrix(
        tuple(
            tuple(arb(1) if row == column else arb(0) for column in range(5))
            for row in range(5)
        ),
        arb_mat,
    )
    multiplier = tuple(ball(value) for value in (0.03, -0.002))
    marked_blocks = (
        _exact_marked_tail_matrix(base, arb_mat),
        _exact_marked_tail_matrix(direction, arb_mat)
        - multiplier[0] * marked_identity,
        -multiplier[1] * marked_identity,
    )
    exact_aggregate, exact_mass = _aggregate_mass_series(
        marked_blocks,
        ball(0.8),
        arb,
        arb_mat,
        output_row=3,
        output_column=0,
    )

    result = evaluate_chapter6_arb_marked_tail_aggregate_mass_jet(
        base_comparison_matrix=(
            (-0.8, 0.12, 0.0),
            (0.12, -2.0, 0.08),
            (0.0, 0.08, -4.0),
        ),
        direction_block_norm_matrix=(
            (0.2, 0.05, 0.02),
            (0.05, 0.1, 0.03),
            (0.02, 0.03, 0.08),
        ),
        multiplier_coefficient_absolute_uppers=(0.03, 0.002),
        endpoint_block_index=0,
        activity_prefactor=0.8,
    )

    assert result.closed
    assert result.marker_kind == "final_block"
    assert result.marked_dimension == 5
    assert len(result.length_moment_coefficient_balls) == 6
    for order in range(3):
        assert result.aggregate_coefficient_upper_bounds[order] >= float(
            abs(exact_aggregate[order]).upper()
        )
        assert result.mass_coefficient_upper_bounds[order] >= float(
            abs(exact_mass[order]).upper()
        )


def test_arb_rectangular_frobenius_upper_contains_operator_norm():
    import numpy as np

    matrix = np.array(((1.0, -2.0, 0.5), (0.25, 3.0, -0.75)))
    result = evaluate_chapter6_arb_rectangular_frobenius_upper(matrix)

    assert result.closed
    assert result.row_count == 2
    assert result.column_count == 3
    assert result.frobenius_norm_upper >= np.linalg.norm(matrix, ord=2)
    assert result.frobenius_norm_upper >= np.linalg.norm(matrix, ord="fro")


def test_cubic_magnitude_reconstruction_is_finite():
    frame = chapter6_p2468_anchored_cubic_frame()
    upper = evaluate_chapter6_arb_cubic_magnitude_frobenius_upper(
        tuple(0.01 * (index + 1) for index in range(frame.component_count)),
        frame=frame,
    )

    assert upper > 0.0


def test_structured_source_tail_preserves_shell_selection_rules():
    result = evaluate_chapter6_structured_source_tail_shell_bound(
        molecular_density=2.745984325468291,
        angular_excluded_scale=0.7,
    )

    assert result.closed
    assert result.finite_audit_degree == 360
    assert result.explicit_source_degrees[0] == 62
    assert result.explicit_source_degrees[-1] == 240
    assert result.shell_operator_norm_upper.shape == (3, 3)
    assert result.shell_operator_norm_upper[0, 0] < (
        result.full_tail_linf_upper
    )
    assert result.remainder_linf_upper < result.full_tail_linf_upper
    assert result.structured_source_tail_coupling_enclosed
    assert not result.continuum_source_enclosed


def test_structured_source_tail_accepts_a_valid_custom_even_shell_split():
    result = evaluate_chapter6_structured_source_tail_shell_bound(
        molecular_density=2.365513476625477,
        angular_excluded_scale=1.0,
        source_maximum_degree=8,
        buffer_maximum_degree=16,
        explicit_tail_terminal_degree=32,
    )

    assert result.closed
    assert result.source_maximum_degree == 8
    assert result.buffer_maximum_degree == 16
    assert result.explicit_tail_terminal_degree == 32
    assert result.finite_audit_degree == 48
    assert result.explicit_source_degrees[0] == 10
    assert result.explicit_source_degrees[-1] == 32
    assert result.gaunt_selection_rules_consumed
    assert result.structured_source_tail_coupling_enclosed
