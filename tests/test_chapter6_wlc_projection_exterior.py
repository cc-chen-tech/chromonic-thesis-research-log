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
)
from chromonic.chapter6_wlc_projection_exterior import (
    evaluate_chapter6_arb_bivariate_marked_tail_aggregate_mass_jet,
    evaluate_chapter6_arb_cubic_magnitude_frobenius_upper,
    evaluate_chapter6_arb_marked_departure_aggregate_mass_jet,
    evaluate_chapter6_arb_marked_block_departure_one_high_jet,
    evaluate_chapter6_arb_marked_block_projection_exterior_one_high_jet,
    evaluate_chapter6_arb_marked_tail_aggregate_mass_jet,
    evaluate_chapter6_arb_projection_exterior_one_high_jet,
    evaluate_chapter6_arb_projection_exterior_one_high_tensor,
    evaluate_chapter6_arb_rectangular_frobenius_upper,
    evaluate_chapter6_structured_source_tail_shell_bound,
)
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    chapter6_p2468_anchored_cubic_frame,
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
            activity_prefactor=0.8,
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
            activity_prefactor=0.8,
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


def test_bivariate_marked_tail_jet_resolves_direction_counts():
    base = (
        (-0.8, 0.12, 0.0),
        (0.12, -2.0, 0.08),
        (0.0, 0.08, -4.0),
    )
    first = (
        (0.2, 0.05, 0.02),
        (0.05, 0.1, 0.03),
        (0.02, 0.03, 0.08),
    )
    second = (
        (0.1, 0.02, 0.01),
        (0.02, 0.07, 0.04),
        (0.01, 0.04, 0.05),
    )
    multiplier = (0.03, 0.002, 0.0001, 0.00001)
    result = evaluate_chapter6_arb_bivariate_marked_tail_aggregate_mass_jet(
        base_comparison_matrix=base,
        first_direction_block_norm_matrix=first,
        second_direction_block_norm_matrix=second,
        multiplier_coefficient_absolute_uppers=multiplier,
        endpoint_block_index=0,
        activity_prefactor=0.8,
    )
    diagonal = evaluate_chapter6_arb_marked_tail_aggregate_mass_jet(
        base_comparison_matrix=base,
        direction_block_norm_matrix=tuple(
            tuple(
                first[row][column] + second[row][column]
                for column in range(3)
            )
            for row in range(3)
        ),
        multiplier_coefficient_absolute_uppers=tuple(
            (2**order) * value
            for order, value in enumerate(multiplier, start=1)
        ),
        endpoint_block_index=0,
        activity_prefactor=0.8,
    )

    assert result.closed
    assert result.maximum_total_order == 4
    for total_order in range(5):
        aggregate_sum = math.fsum(
            result.aggregate_coefficient_upper(
                first_order,
                total_order - first_order,
            )
            for first_order in range(total_order + 1)
        )
        mass_sum = math.fsum(
            result.mass_coefficient_upper(
                first_order,
                total_order - first_order,
            )
            for first_order in range(total_order + 1)
        )
        assert aggregate_sum >= diagonal.aggregate_coefficient_upper_bounds[
            total_order
        ]
        assert mass_sum >= diagonal.mass_coefficient_upper_bounds[total_order]


def test_bivariate_marked_tail_constant_term_is_direction_independent():
    base = (
        (-0.18059412011619097, 0.9372918862923676, 0.0),
        (0.9372918862923676, -196.4788902276604, 0.9372306445602481),
        (0.0, 0.9372306445602481, -749.6001532404554),
    )
    first = (
        (1.7804169484004995, 0.4675913526134189, 0.0),
        (0.4675913526134189, 1.6931663886014077, 0.46729567874855443),
        (0.0, 0.46729567874855443, 1.0000000000009097),
    )
    multiplier = (
        0.5421984912827612,
        12.161420822143556,
        334.9920535087586,
        11647.474166870119,
    )
    zero_second = evaluate_chapter6_arb_bivariate_marked_tail_aggregate_mass_jet(
        base_comparison_matrix=base,
        first_direction_block_norm_matrix=first,
        second_direction_block_norm_matrix=((0.0,) * 3,) * 3,
        multiplier_coefficient_absolute_uppers=multiplier,
        endpoint_block_index=0,
        activity_prefactor=0.7408182206817179,
    )
    large_second = evaluate_chapter6_arb_bivariate_marked_tail_aggregate_mass_jet(
        base_comparison_matrix=base,
        first_direction_block_norm_matrix=first,
        second_direction_block_norm_matrix=((3.0,) * 3,) * 3,
        multiplier_coefficient_absolute_uppers=multiplier,
        endpoint_block_index=0,
        activity_prefactor=0.7408182206817179,
    )

    assert zero_second.closed
    assert large_second.closed
    assert zero_second.mass_coefficient_upper_bounds[0] == pytest.approx(
        large_second.mass_coefficient_upper_bounds[0],
        rel=1.0e-12,
    )
    assert zero_second.aggregate_coefficient_upper_bounds[0] == pytest.approx(
        large_second.aggregate_coefficient_upper_bounds[0],
        rel=1.0e-12,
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
