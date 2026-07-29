from __future__ import annotations

import math

import pytest

import chromonic.chapter6_wlc_correlated_response as response_module
from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_arb_backend_available,
)
from chromonic.chapter6_wlc_correlated_response import (
    evaluate_chapter6_arb_correlated_one_high_center_tensor,
    evaluate_chapter6_arb_correlated_one_high_quadratic_tensor,
    evaluate_chapter6_arb_correlated_one_high_second_jet,
    evaluate_chapter6_arb_correlated_one_high_tensor,
    evaluate_chapter6_arb_correlated_one_high_jet,
    evaluate_chapter6_arb_source_correlated_one_high_jet,
    evaluate_chapter6_arb_correlated_two_high_quadratic_tensor,
    evaluate_chapter6_arb_correlated_two_high_second_jet,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    evaluate_chapter6_arb_fixed_mass_p2_jet,
)
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    chapter6_p2468_anchored_cubic_frame,
    evaluate_chapter6_arb_symmetric_cubic_tensor_nd,
)
from chromonic.chapter6_wlc_arb_symmetric_quadratic import (
    chapter6_axis_pair_quadratic_frame,
    chapter6_p2468_anchored_quadratic_frame,
)


pytestmark = pytest.mark.skipif(
    not chapter6_arb_backend_available(),
    reason="python-flint is required for Arb correlated-response tests",
)


def _diagonal(values, arb_mat):
    matrix = arb_mat(len(values), len(values))
    for index, value in enumerate(values):
        matrix[index, index] = value
    return matrix


def test_arb_correlated_one_high_jet_encloses_commuting_exact_derivative():
    arb, arb_mat, _ = _load_flint()
    common_slope = 0.1
    high_slope = 0.2
    activity = 0.8
    density = 2.3
    blocks = (
        _diagonal((arb("-0.7"), arb("-1.4")), arb_mat),
        _diagonal((arb(str(common_slope)), arb(0)), arb_mat),
        _diagonal((arb(0), arb(0)), arb_mat),
        _diagonal((arb(0), arb(0)), arb_mat),
    )
    high = _diagonal((arb(str(high_slope)), arb(0)), arb_mat)

    result = evaluate_chapter6_arb_correlated_one_high_jet(
        generator_coefficient_blocks=blocks,
        high_direction_ball=high,
        activity_ball=arb(str(activity)),
        molecular_density_ball=arb(str(density)),
        spectral_gap_lower=0.7,
        precision_bits=128,
    )

    transfer = math.exp(-0.7)
    fourth_moment = (
        transfer
        * (
            1.0
            + 11.0 * transfer
            + 11.0 * transfer**2
            + transfer**3
        )
        / (1.0 - transfer) ** 5
    )
    third = (
        activity
        * high_slope
        * common_slope**3
        * fourth_moment
        / density
    )
    assert result.closed
    assert result.normalized_one_high_third_derivative_ball.contains(third)
    assert result.infinite_length_sum_certified
    assert result.high_multiplier_derivatives_required == 0
    assert not result.fixed_mass_tensor_certified


def test_arb_correlated_one_high_second_jet_encloses_commuting_derivative():
    arb, arb_mat, _ = _load_flint()
    common_slope = 0.1
    high_slope = 0.2
    activity = 0.8
    density = 2.3
    blocks = (
        _diagonal((arb("-0.7"), arb("-1.4")), arb_mat),
        _diagonal((arb(str(common_slope)), arb(0)), arb_mat),
        _diagonal((arb(0), arb(0)), arb_mat),
    )
    high = _diagonal((arb(str(high_slope)), arb(0)), arb_mat)

    result = evaluate_chapter6_arb_correlated_one_high_second_jet(
        generator_coefficient_blocks=blocks,
        high_direction_ball=high,
        activity_ball=arb(str(activity)),
        molecular_density_ball=arb(str(density)),
        spectral_gap_lower=0.7,
        precision_bits=128,
    )

    transfer = math.exp(-0.7)
    third_moment = (
        transfer
        * (1.0 + 4.0 * transfer + transfer**2)
        / (1.0 - transfer) ** 4
    )
    second = (
        activity
        * high_slope
        * common_slope**2
        * third_moment
        / density
    )
    assert result.closed
    assert result.normalized_one_high_second_derivative_ball.contains(second)
    assert result.order == 2
    assert result.infinite_length_sum_certified
    assert result.high_multiplier_derivatives_required == 0


def test_arb_correlated_one_high_quadratic_tensor_reconstructs_low_pairs():
    arb, arb_mat, _ = _load_flint()
    frame = chapter6_p2468_anchored_quadratic_frame()
    common_slopes = (0.1, -0.05, 0.03, 0.08)
    block_families = []
    for direction in frame.directions:
        norm = math.sqrt(sum(entry * entry for entry in direction))
        slope = sum(
            coefficient * entry / norm
            for coefficient, entry in zip(common_slopes, direction)
        )
        block_families.append((
            _diagonal((arb("-0.7"), arb("-1.4")), arb_mat),
            _diagonal((arb(str(slope)), arb(0)), arb_mat),
            _diagonal((arb(0), arb(0)), arb_mat),
        ))

    result = evaluate_chapter6_arb_correlated_one_high_quadratic_tensor(
        common_generator_block_families=tuple(block_families),
        high_direction_ball=_diagonal((arb("0.2"), arb(0)), arb_mat),
        activity_ball=arb("0.8"),
        molecular_density_ball=arb("2.3"),
        spectral_gap_lower=0.7,
        frame=frame,
        precision_bits=128,
    )

    assert result.closed
    assert result.direction_count == frame.component_count
    assert result.tensor.closed
    assert result.tensor.frobenius_norm_upper_bound > 0.0
    assert result.embedded_cubic_frobenius_upper == pytest.approx(
        math.sqrt(3.0) * result.tensor.frobenius_norm_upper_bound
    )


def test_axis_pair_quadratic_frame_is_exact_in_arbitrary_dimension():
    frame = chapter6_axis_pair_quadratic_frame(3)

    assert frame.dimension == 3
    assert frame.component_count == 6
    assert frame.directions == (
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 1, 0),
        (1, 0, 1),
        (0, 1, 1),
    )
    assert frame.exact_frame_certified


@pytest.mark.parametrize(("dimension", "error"), [(0, ValueError), (True, TypeError)])
def test_axis_pair_quadratic_frame_rejects_invalid_dimension(dimension, error):
    with pytest.raises(error):
        chapter6_axis_pair_quadratic_frame(dimension)


def test_arb_correlated_one_high_jet_rejects_nonpositive_gap():
    arb, arb_mat, _ = _load_flint()
    blocks = tuple(
        _diagonal((arb("-0.7"), arb("-1.4")), arb_mat)
        for _ in range(4)
    )

    with pytest.raises(ValueError, match="spectral_gap_lower"):
        evaluate_chapter6_arb_correlated_one_high_jet(
            generator_coefficient_blocks=blocks,
            high_direction_ball=_diagonal((arb(1), arb(0)), arb_mat),
            activity_ball=arb(1),
            molecular_density_ball=arb(1),
            spectral_gap_lower=0.0,
            precision_bits=128,
        )


def test_arb_source_correlated_one_high_jet_uses_fixed_mass_common_path():
    generator = [[-0.7, 0.0], [0.0, -1.4]]
    common = [[-0.1, 0.0], [0.0, 0.0]]
    high = [[-0.2, 0.0], [0.0, 0.0]]
    target = 0.8 * math.exp(-0.7) / (1.0 - math.exp(-0.7)) ** 2
    fixed_mass = evaluate_chapter6_arb_fixed_mass_p2_jet(
        generator=generator,
        p2_gaunt_matrix=common,
        interaction_weight=1.0,
        lambda_effective=0.0,
        activity_prefactor=0.8,
        target_molecular_density=target,
        spectral_gap_lower=0.7,
        length_cutoff=160,
        precision_bits=128,
    )

    result = evaluate_chapter6_arb_source_correlated_one_high_jet(
        generator=generator,
        common_gaunt_matrix=common,
        common_interaction_weight=1.0,
        high_gaunt_matrix=high,
        high_interaction_weight=1.0,
        fixed_mass_jet=fixed_mass,
        activity_prefactor=0.8,
        target_molecular_density=target,
        spectral_gap_lower=0.7,
        precision_bits=128,
    )

    assert fixed_mass.closed
    assert result.closed
    assert result.high_multiplier_derivatives_required == 0
    assert result.normalized_one_high_third_derivative_ball.is_finite()


def test_arb_correlated_one_high_tensor_reconstructs_common_cubic():
    arb, arb_mat, _ = _load_flint()
    frame = chapter6_p2468_anchored_cubic_frame()
    common_slopes = (0.1, -0.05, 0.03, 0.08)
    block_families = []
    for direction in frame.directions:
        norm = math.sqrt(sum(entry * entry for entry in direction))
        slope = sum(
            coefficient * entry / norm
            for coefficient, entry in zip(common_slopes, direction)
        )
        block_families.append((
            _diagonal((arb("-0.7"), arb("-1.4")), arb_mat),
            _diagonal((arb(str(slope)), arb(0)), arb_mat),
            _diagonal((arb(0), arb(0)), arb_mat),
            _diagonal((arb(0), arb(0)), arb_mat),
        ))
    high = _diagonal((arb("0.2"), arb(0)), arb_mat)

    result = evaluate_chapter6_arb_correlated_one_high_tensor(
        common_generator_block_families=tuple(block_families),
        high_direction_ball=high,
        activity_ball=arb("0.8"),
        molecular_density_ball=arb("2.3"),
        spectral_gap_lower=0.7,
        frame=frame,
        precision_bits=128,
    )

    assert result.closed
    assert result.direction_count == frame.component_count
    assert result.tensor.closed
    assert result.tensor.frobenius_norm_upper_bound > 0.0
    assert result.embedded_fourth_frobenius_upper == pytest.approx(
        2.0 * result.tensor.frobenius_norm_upper_bound
    )
    assert result.maximum_directional_response_upper > 0.0
    assert not result.fixed_mass_tensor_certified


def test_arb_correlated_center_tensor_builds_paths_from_multiplier_jets():
    arb, arb_mat, _ = _load_flint()
    frame = chapter6_p2468_anchored_cubic_frame()
    generator = _diagonal((arb("-0.7"), arb("-1.4")), arb_mat)
    coordinate_directions = (
        _diagonal((arb("0.10"), arb(0)), arb_mat),
        _diagonal((arb("-0.05"), arb(0)), arb_mat),
        _diagonal((arb("0.03"), arb(0)), arb_mat),
        _diagonal((arb("0.08"), arb(0)), arb_mat),
    )
    directions = []
    multiplier_families = []
    for direction in frame.directions:
        norm = arb(sum(entry * entry for entry in direction)).sqrt()
        common = arb_mat(2, 2)
        for coordinate, matrix in zip(direction, coordinate_directions):
            common += matrix * (arb(coordinate) / norm)
        directions.append(common)
        multiplier_families.append(
            (arb(0), arb("0.01"), arb("-0.002"), arb("0.0003"))
        )

    result = evaluate_chapter6_arb_correlated_one_high_center_tensor(
        generator_ball=generator,
        common_direction_balls=tuple(directions),
        multiplier_coefficient_families=tuple(multiplier_families),
        high_direction_ball=_diagonal((arb("0.2"), arb(0)), arb_mat),
        activity_ball=arb("0.8"),
        molecular_density_ball=arb("2.3"),
        spectral_gap_lower=0.7,
        frame=frame,
        precision_bits=128,
    )

    assert result.closed
    assert result.direction_count == frame.component_count
    assert result.embedded_fourth_frobenius_upper > 0.0
    assert not result.fixed_mass_tensor_certified


def test_arb_cubic_frobenius_remains_finite_when_components_cross_zero():
    arb, _, _ = _load_flint()
    frame = chapter6_p2468_anchored_cubic_frame()
    result = evaluate_chapter6_arb_symmetric_cubic_tensor_nd(
        tuple(
            arb(0, str(0.01 * (index + 1)))
            for index in range(frame.component_count)
        ),
        frame=frame,
    )

    assert result.closed
    assert math.isfinite(result.frobenius_norm_upper_bound)
    assert result.frobenius_norm_upper_bound > 0.0


def test_two_high_schur_jet_cancels_the_only_scalar_generator_direction():
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = 128
        blocks = (
            _diagonal((arb("-0.8"),), arb_mat),
            _diagonal((arb("0.12"),), arb_mat),
            _diagonal((arb("-0.01"),), arb_mat),
        )
        first_high = _diagonal((arb("0.2"),), arb_mat)
        second_high = _diagonal((arb("-0.3"),), arb_mat)

        result = evaluate_chapter6_arb_correlated_two_high_second_jet(
            common_generator_coefficient_blocks=blocks,
            first_high_direction_ball=first_high,
            second_high_direction_ball=second_high,
            activity_ball=arb("0.8"),
            molecular_density_ball=arb("2.3"),
            spectral_gap_lower=0.7,
            precision_bits=128,
        )
    finally:
        ctx.prec = previous

    assert result.closed
    assert float(result.mass_susceptibility_ball.lower()) > 0.0
    assert result.fixed_mass_second_common_derivative_ball.contains(0)
    assert (
        float(result.fixed_mass_second_common_derivative_ball.rad())
        < 1e-25
    )


def test_two_high_schur_jet_reuses_identical_mass_insertion_path(monkeypatch):
    arb, arb_mat, _ = _load_flint()
    calls = 0
    original = (
        response_module
        .evaluate_chapter6_arb_sparse_ordered_two_insertion_aggregate_series
    )

    def counted(**kwargs):
        nonlocal calls
        calls += 1
        return original(**kwargs)

    monkeypatch.setattr(
        response_module,
        "evaluate_chapter6_arb_sparse_ordered_two_insertion_aggregate_series",
        counted,
    )
    response_module.evaluate_chapter6_arb_correlated_two_high_second_jet(
        common_generator_coefficient_blocks=(
            _diagonal((arb("-0.8"),), arb_mat),
            _diagonal((arb("0.12"),), arb_mat),
            _diagonal((arb("-0.01"),), arb_mat),
        ),
        first_high_direction_ball=_diagonal((arb("0.2"),), arb_mat),
        second_high_direction_ball=_diagonal((arb("-0.3"),), arb_mat),
        activity_ball=arb("0.8"),
        molecular_density_ball=arb("2.3"),
        spectral_gap_lower=0.7,
        precision_bits=128,
    )

    assert calls == 7


def test_two_high_schur_jet_is_symmetric_for_noncommuting_directions():
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec

    def symmetric(a, b, c):
        matrix = arb_mat(2, 2)
        matrix[0, 0] = arb(a)
        matrix[0, 1] = arb(b)
        matrix[1, 0] = arb(b)
        matrix[1, 1] = arb(c)
        return matrix

    try:
        ctx.prec = 128
        blocks = (
            symmetric("-0.8", "0.04", "-1.3"),
            symmetric("0.12", "0.03", "-0.05"),
            symmetric("-0.01", "0.005", "0.02"),
        )
        first = symmetric("0.2", "0.07", "-0.03")
        second = symmetric("-0.08", "0.05", "0.15")
        arguments = dict(
            common_generator_coefficient_blocks=blocks,
            activity_ball=arb("0.8"),
            molecular_density_ball=arb("2.3"),
            spectral_gap_lower=0.7,
            precision_bits=128,
        )
        forward = evaluate_chapter6_arb_correlated_two_high_second_jet(
            first_high_direction_ball=first,
            second_high_direction_ball=second,
            **arguments,
        )
        reverse = evaluate_chapter6_arb_correlated_two_high_second_jet(
            first_high_direction_ball=second,
            second_high_direction_ball=first,
            **arguments,
        )
    finally:
        ctx.prec = previous

    assert forward.closed
    assert reverse.closed
    assert (
        forward.fixed_mass_second_common_derivative_ball
        - reverse.fixed_mass_second_common_derivative_ball
    ).contains(0)
    assert (
        float(
            abs(
                forward.fixed_mass_second_common_derivative_ball
            ).lower()
        )
        > 1e-4
    )


def test_two_high_schur_jet_intersects_independent_mass_susceptibility():
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = 128
        blocks = (
            _diagonal((arb("-0.8"), arb("-1.2")), arb_mat),
            _diagonal((arb("0.1"), arb("-0.1")), arb_mat),
            _diagonal((arb(0), arb(0)), arb_mat),
        )
        direction = _diagonal((arb("0.2"), arb("-0.1")), arb_mat)
        baseline = evaluate_chapter6_arb_correlated_two_high_second_jet(
            common_generator_coefficient_blocks=blocks,
            first_high_direction_ball=direction,
            second_high_direction_ball=direction,
            activity_ball=arb("0.8"),
            molecular_density_ball=arb("2.3"),
            spectral_gap_lower=0.7,
            precision_bits=128,
        )
        certified = baseline.mass_susceptibility_ball
        result = evaluate_chapter6_arb_correlated_two_high_second_jet(
            common_generator_coefficient_blocks=blocks,
            first_high_direction_ball=direction,
            second_high_direction_ball=direction,
            activity_ball=arb("0.8"),
            molecular_density_ball=arb("2.3"),
            spectral_gap_lower=0.7,
            precision_bits=128,
            certified_mass_susceptibility_ball=certified,
        )
    finally:
        ctx.prec = previous

    assert result.closed
    assert result.certified_mass_susceptibility_used
    assert result.certified_mass_susceptibility_overlap
    assert result.mass_susceptibility_ball.overlaps(certified)
    assert float(result.mass_susceptibility_ball.lower()) > 0.0


def test_two_high_schur_jet_rejects_disjoint_mass_susceptibility():
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = 128
        blocks = (
            _diagonal((arb("-0.8"), arb("-1.2")), arb_mat),
            _diagonal((arb("0.1"), arb("-0.1")), arb_mat),
            _diagonal((arb(0), arb(0)), arb_mat),
        )
        direction = _diagonal((arb("0.2"), arb("-0.1")), arb_mat)
        with pytest.raises(RuntimeError, match="does not overlap"):
            evaluate_chapter6_arb_correlated_two_high_second_jet(
                common_generator_coefficient_blocks=blocks,
                first_high_direction_ball=direction,
                second_high_direction_ball=direction,
                activity_ball=arb("0.8"),
                molecular_density_ball=arb("2.3"),
                spectral_gap_lower=0.7,
                precision_bits=128,
                certified_mass_susceptibility_ball=arb("1000"),
            )
    finally:
        ctx.prec = previous


def test_two_high_quadratic_tensor_reconstructs_ten_p2468_low_pairs():
    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    frame = chapter6_p2468_anchored_cubic_frame()

    def symmetric(a, b, c):
        matrix = arb_mat(2, 2)
        matrix[0, 0] = arb(a)
        matrix[0, 1] = arb(b)
        matrix[1, 0] = arb(b)
        matrix[1, 1] = arb(c)
        return matrix

    try:
        ctx.prec = 128
        generator = symmetric("-0.8", "0.04", "-1.3")
        coordinate_directions = (
            symmetric("0.12", "0.03", "-0.05"),
            symmetric("-0.02", "0.01", "0.08"),
            symmetric("0.04", "-0.02", "0.03"),
            symmetric("-0.03", "0.015", "0.06"),
        )
        families = []
        for direction in frame.directions:
            norm = arb(sum(entry * entry for entry in direction)).sqrt()
            common = arb_mat(2, 2)
            for coordinate, matrix in zip(
                direction,
                coordinate_directions,
            ):
                common += matrix * (arb(coordinate) / norm)
            families.append((
                generator,
                common,
                symmetric("-0.01", "0.005", "0.02"),
                arb_mat(2, 2),
            ))
        result = (
            evaluate_chapter6_arb_correlated_two_high_quadratic_tensor(
                common_generator_block_families=tuple(families),
                first_high_direction_ball=symmetric(
                    "0.2",
                    "0.07",
                    "-0.03",
                ),
                second_high_direction_ball=symmetric(
                    "-0.08",
                    "0.05",
                    "0.15",
                ),
                activity_ball=arb("0.8"),
                molecular_density_ball=arb("2.3"),
                spectral_gap_lower=0.7,
                precision_bits=128,
            )
        )
    finally:
        ctx.prec = previous

    assert result.closed
    assert result.direction_count == 10
    assert result.tensor.component_count == 10
    assert result.tensor.closed
    assert result.fixed_slot_low_pair_frobenius_upper > 0.0
    assert result.uniform_fixed_mass_base_response_upper > 0.0
    assert result.every_base_response_enclosed
    assert not result.continuum_source_enclosed
