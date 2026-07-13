from dataclasses import FrozenInstanceError
import inspect
import math

import numpy as np
import pytest

import chromonic.chapter5_wlc_modal_boundary_layer as modal_boundary_layer
from scripts import check_chapter5_wlc_modal_boundary_layer as modal_checker
from chromonic.chapter5_wlc_modal_boundary_layer import (
    Chapter5WLCModalBoundaryLayer,
    evaluate_chapter5_wlc_modal_squared_l2_fraction,
)
from chromonic.chapter5_wlc_rigid_asymptotics import (
    solve_chapter5_wlc_rigid_binodal_asymptote,
)


_FINAL_MODAL_SCHEDULE = (
    (10.0, 20),
    (20.0, 24),
    (30.0, 28),
    (50.0, 40),
    (70.0, 42),
    (100.0, 44),
    (150.0, 56),
    (200.0, 58),
    (300.0, 62),
)


def _direct_positive_even_sum(alpha, first_degree, last_degree):
    """Independent finite reference sum of the heat-kernel squared-L2 weight."""

    return math.fsum(
        (2 * degree + 1) * math.exp(-degree * (degree + 1) / (2.0 * alpha))
        for degree in range(first_degree, last_degree + 1, 2)
    )


def test_heat_kernel_spectrum_normalizes_and_recovers_s2_defect():
    alpha = 1.0e4
    layer = Chapter5WLCModalBoundaryLayer(
        persistence_length=100.0,
        localization_parameter=alpha,
    )

    assert layer.heat_kernel_coefficient(0) == pytest.approx(1.0, abs=0.0)
    assert 1.0 - layer.heat_kernel_coefficient(2) == pytest.approx(
        3.0 / (2.0 * alpha),
        rel=8e-5,
    )
    with pytest.raises(FrozenInstanceError):
        layer.localization_parameter = 1.0


def test_exact_positive_term_tail_is_strictly_decreasing_with_even_cutoff():
    layer = Chapter5WLCModalBoundaryLayer(
        persistence_length=100.0,
        localization_parameter=20.0,
    )
    squared_l2_fractions = [
        evaluate_chapter5_wlc_modal_squared_l2_fraction(layer, degree, summation_absolute_tolerance=1e-14)
        for degree in (0, 2, 4, 6)
    ]

    assert all(squared_l2_fraction.converged for squared_l2_fraction in squared_l2_fractions)
    assert all(squared_l2_fraction.total_squared_l2_weight > 0.0 for squared_l2_fraction in squared_l2_fractions)
    assert all(squared_l2_fraction.omitted_squared_l2_weight > 0.0 for squared_l2_fraction in squared_l2_fractions)
    assert all(squared_l2_fraction.relative_omitted_squared_l2_fraction > 0.0 for squared_l2_fraction in squared_l2_fractions)
    assert np.all(np.diff([squared_l2_fraction.omitted_squared_l2_weight for squared_l2_fraction in squared_l2_fractions]) < 0.0)
    assert np.all(np.diff([squared_l2_fraction.relative_omitted_squared_l2_fraction for squared_l2_fraction in squared_l2_fractions]) < 0.0)


def test_tail_certificate_reports_a_bounded_remaining_tail_sum():
    layer = Chapter5WLCModalBoundaryLayer(
        persistence_length=30.0,
        localization_parameter=12.0,
    )
    squared_l2_fraction = evaluate_chapter5_wlc_modal_squared_l2_fraction(
        layer,
        maximum_degree=8,
        summation_absolute_tolerance=1e-12,
    )

    assert squared_l2_fraction.converged
    assert squared_l2_fraction.terms_evaluated > 5
    assert squared_l2_fraction.remaining_squared_l2_weight_bound >= 0.0
    assert squared_l2_fraction.remaining_squared_l2_weight_bound <= 1e-12
    assert squared_l2_fraction.remaining_squared_l2_weight_bound <= 1e-12 * squared_l2_fraction.total_squared_l2_weight


def test_moderate_alpha_certificate_matches_direct_positive_sums():
    layer = Chapter5WLCModalBoundaryLayer(30.0, 12.0)
    squared_l2_fraction = evaluate_chapter5_wlc_modal_squared_l2_fraction(
        layer,
        maximum_degree=8,
        summation_absolute_tolerance=1e-12,
    )
    direct_total = _direct_positive_even_sum(12.0, 0, 200)
    direct_omitted = _direct_positive_even_sum(12.0, 10, 200)

    assert squared_l2_fraction.converged
    assert squared_l2_fraction.total_squared_l2_weight == pytest.approx(direct_total, abs=1e-12)
    assert squared_l2_fraction.omitted_squared_l2_weight == pytest.approx(direct_omitted, abs=1e-12)
    assert squared_l2_fraction.relative_omitted_squared_l2_fraction == pytest.approx(
        direct_omitted / direct_total,
        abs=1e-13,
    )


def test_remaining_squared_l2_weight_bound_contains_independent_unaccumulated_reference():
    layer = Chapter5WLCModalBoundaryLayer(30.0, 12.0)
    squared_l2_fraction = evaluate_chapter5_wlc_modal_squared_l2_fraction(
        layer,
        maximum_degree=8,
        summation_absolute_tolerance=1e-12,
    )
    last_accumulated_degree = 2 * (squared_l2_fraction.terms_evaluated - 1)
    actual_unaccumulated = _direct_positive_even_sum(
        12.0,
        last_accumulated_degree + 2,
        200,
    )

    assert squared_l2_fraction.remaining_squared_l2_weight_bound >= actual_unaccumulated


def test_module_scope_is_axisymmetric_even_legendre_not_full_s2():
    assert modal_boundary_layer.__all__ == [
        "Chapter5WLCModalBoundaryLayer",
        "Chapter5WLCModalDegreeCertificate",
        "Chapter5WLCModalDegreeScaling",
        "Chapter5WLCModalScheduleComparison",
        "Chapter5WLCModalSchedulePoint",
        "Chapter5WLCModalSquaredL2Fraction",
        "certify_chapter5_wlc_modal_degree",
        "compare_chapter5_wlc_modal_schedule",
        "continuous_chapter5_wlc_modal_degree",
        "evaluate_chapter5_wlc_modal_degree_scaling",
        "evaluate_chapter5_wlc_modal_squared_l2_fraction",
    ]
    assert "axisymmetric" in modal_boundary_layer.__doc__
    assert "full-S2" in modal_boundary_layer.__doc__


def test_public_squared_l2_api_removes_ambiguous_metric_aliases():
    assert not hasattr(modal_boundary_layer, "Chapter5WLCModalTail")
    assert not hasattr(modal_boundary_layer, "evaluate_chapter5_wlc_modal_tail")
    assert "relative_tolerance" not in inspect.signature(
        modal_boundary_layer.certify_chapter5_wlc_modal_degree
    ).parameters
    assert "relative_tolerance" not in inspect.signature(
        modal_boundary_layer.compare_chapter5_wlc_modal_schedule
    ).parameters
    assert "squared_l2_fraction_tolerance" in inspect.signature(
        modal_boundary_layer.certify_chapter5_wlc_modal_degree
    ).parameters
    assert "summation_absolute_tolerance" in inspect.signature(
        modal_boundary_layer.evaluate_chapter5_wlc_modal_squared_l2_fraction
    ).parameters

    with pytest.raises(TypeError):
        modal_boundary_layer.certify_chapter5_wlc_modal_degree(
            Chapter5WLCModalBoundaryLayer(30.0, 12.0),
            relative_tolerance=1e-6,
        )


@pytest.mark.parametrize(
    ("persistence_length", "localization_parameter"),
    [
        (0.0, 1.0),
        (-1.0, 1.0),
        (np.inf, 1.0),
        (1.0, 0.0),
        (1.0, -1.0),
        (1.0, np.inf),
    ],
)
def test_boundary_layer_rejects_invalid_controls(
    persistence_length,
    localization_parameter,
):
    with pytest.raises(ValueError):
        Chapter5WLCModalBoundaryLayer(
            persistence_length=persistence_length,
            localization_parameter=localization_parameter,
        )


@pytest.mark.parametrize(
    ("maximum_degree", "summation_absolute_tolerance", "maximum_terms"),
    [
        (-2, 1e-12, 1000),
        (3, 1e-12, 1000),
        (2, 0.0, 1000),
        (2, np.inf, 1000),
        (2, 1e-12, 0),
    ],
)
def test_tail_rejects_invalid_controls(
    maximum_degree,
    summation_absolute_tolerance,
    maximum_terms,
):
    layer = Chapter5WLCModalBoundaryLayer(10.0, 4.0)
    with pytest.raises(ValueError):
        evaluate_chapter5_wlc_modal_squared_l2_fraction(
            layer,
            maximum_degree=maximum_degree,
            summation_absolute_tolerance=summation_absolute_tolerance,
            maximum_terms=maximum_terms,
        )
    with pytest.raises(ValueError, match="even"):
        layer.heat_kernel_coefficient(1)


def test_extreme_finite_alpha_remains_finite_and_converges():
    narrow = Chapter5WLCModalBoundaryLayer(1.0, 1e-12)
    broad = Chapter5WLCModalBoundaryLayer(1e12, 1e6)

    narrow_tail = evaluate_chapter5_wlc_modal_squared_l2_fraction(narrow, 2)
    broad_tail = evaluate_chapter5_wlc_modal_squared_l2_fraction(
        broad,
        2000,
        summation_absolute_tolerance=1e-12,
        maximum_terms=100_000,
    )

    assert np.isfinite(narrow_tail.relative_omitted_squared_l2_fraction)
    assert 0.0 <= narrow_tail.relative_omitted_squared_l2_fraction <= 1.0
    assert broad_tail.converged
    assert np.isfinite(broad_tail.total_squared_l2_weight)
    assert 0.0 < broad_tail.relative_omitted_squared_l2_fraction < 1.0


def test_tiny_alpha_retains_finite_strictly_decreasing_log_tails():
    layer = Chapter5WLCModalBoundaryLayer(1.0, 1e-12)
    squared_l2_fractions = [evaluate_chapter5_wlc_modal_squared_l2_fraction(layer, degree) for degree in (0, 2, 4)]

    assert all(squared_l2_fraction.converged for squared_l2_fraction in squared_l2_fractions)
    assert all(squared_l2_fraction.omitted_squared_l2_weight == 0.0 for squared_l2_fraction in squared_l2_fractions)
    assert all(squared_l2_fraction.relative_omitted_squared_l2_fraction == 0.0 for squared_l2_fraction in squared_l2_fractions)
    assert np.all(np.isfinite([squared_l2_fraction.log_omitted_squared_l2_weight for squared_l2_fraction in squared_l2_fractions]))
    assert np.all(np.isfinite([squared_l2_fraction.log_relative_omitted_squared_l2_fraction for squared_l2_fraction in squared_l2_fractions]))
    assert np.all(np.diff([squared_l2_fraction.log_omitted_squared_l2_weight for squared_l2_fraction in squared_l2_fractions]) < 0.0)
    assert np.all(np.diff([squared_l2_fraction.log_relative_omitted_squared_l2_fraction for squared_l2_fraction in squared_l2_fractions]) < 0.0)
    assert all(squared_l2_fraction.log_remaining_squared_l2_weight_bound < 0.0 for squared_l2_fraction in squared_l2_fractions)


def test_tail_reports_explicit_nonconvergence_when_work_bound_is_exhausted():
    layer = Chapter5WLCModalBoundaryLayer(30.0, 12.0)
    squared_l2_fraction = evaluate_chapter5_wlc_modal_squared_l2_fraction(
        layer,
        maximum_degree=8,
        maximum_terms=1,
    )

    assert not squared_l2_fraction.converged
    assert squared_l2_fraction.remaining_squared_l2_weight_bound == np.inf
    assert squared_l2_fraction.log_remaining_squared_l2_weight_bound == np.inf


def test_required_degree_is_minimal_even_certificate():
    layer = Chapter5WLCModalBoundaryLayer(30.0, 12.0)
    tolerance = 1e-6
    certificate = modal_boundary_layer.certify_chapter5_wlc_modal_degree(
        layer,
        squared_l2_fraction_tolerance=tolerance,
        summation_absolute_tolerance=1e-12,
    )

    assert certificate.required_degree % 2 == 0
    assert certificate.squared_l2_fraction.converged
    assert certificate.log_certified_relative_omitted_squared_l2_fraction <= math.log(tolerance)
    assert certificate.previous_squared_l2_fraction is not None
    assert certificate.previous_squared_l2_fraction.maximum_degree == certificate.required_degree - 2
    assert certificate.previous_squared_l2_fraction.converged
    assert (
        certificate.previous_log_relative_omitted_squared_l2_fraction
        > math.log(tolerance)
    )


def test_required_degree_uses_log_space_when_float_tail_underflows():
    layer = Chapter5WLCModalBoundaryLayer(1.0, 1e-12)
    certificate = modal_boundary_layer.certify_chapter5_wlc_modal_degree(
        layer,
        squared_l2_fraction_tolerance=1e-100,
        summation_absolute_tolerance=1e-200,
    )

    assert certificate.required_degree == 0
    assert certificate.squared_l2_fraction.omitted_squared_l2_weight == 0.0
    assert math.isfinite(certificate.log_certified_relative_omitted_squared_l2_fraction)
    assert certificate.log_certified_relative_omitted_squared_l2_fraction <= math.log(1e-100)
    assert certificate.previous_squared_l2_fraction is None


def test_required_degree_rejects_an_exhausted_tail_certificate():
    layer = Chapter5WLCModalBoundaryLayer(30.0, 12.0)

    with pytest.raises(ValueError, match="converged"):
        modal_boundary_layer.certify_chapter5_wlc_modal_degree(
            layer,
            squared_l2_fraction_tolerance=1e-6,
            maximum_terms=1,
        )


def test_continuous_degree_has_parameter_free_rigid_amplitude():
    tolerance = 1e-6
    persistence_lengths = np.array([10.0, 100.0, 1000.0])
    results = [
        modal_boundary_layer.evaluate_chapter5_wlc_modal_degree_scaling(
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            persistence_length=persistence_length,
            squared_l2_fraction_tolerance=tolerance,
        )
        for persistence_length in persistence_lengths
    ]
    asymptote = solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    expected_amplitude = (
        math.sqrt(2.0 * math.log(1.0 / tolerance))
        * asymptote.modal_scale_amplitude
    )

    assert [result.required_degree for result in results] == sorted(
        result.required_degree for result in results
    )
    assert np.all(np.diff([result.required_degree for result in results]) > 0)
    assert [result.continuous_degree_amplitude for result in results] == pytest.approx(
        [expected_amplitude] * len(results),
        rel=2e-14,
    )
    assert [
        result.continuous_degree / persistence_length**0.4
        for result, persistence_length in zip(results, persistence_lengths)
    ] == pytest.approx([expected_amplitude] * len(results), rel=2e-14)


def test_squared_l2_fraction_tolerance_has_the_declared_relative_l2_meaning():
    alpha = 12.0
    relative_l2_error = 1e-3
    squared_l2_fraction_tolerance = relative_l2_error**2
    layer = Chapter5WLCModalBoundaryLayer(30.0, alpha)
    certificate = modal_boundary_layer.certify_chapter5_wlc_modal_degree(
        layer,
        squared_l2_fraction_tolerance=squared_l2_fraction_tolerance,
    )

    assert math.sqrt(squared_l2_fraction_tolerance) == relative_l2_error
    assert certificate.log_certified_relative_omitted_squared_l2_fraction <= math.log(
        squared_l2_fraction_tolerance
    )
    assert modal_boundary_layer.continuous_chapter5_wlc_modal_degree(
        alpha,
        squared_l2_fraction_tolerance,
    ) == pytest.approx(
        math.sqrt(4.0 * alpha * math.log(1.0 / relative_l2_error)),
        rel=2e-14,
    )


def test_exact_infinite_final_schedule_covers_the_independent_modal_law():
    comparison = modal_boundary_layer.compare_chapter5_wlc_modal_schedule(
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        schedule=_FINAL_MODAL_SCHEDULE,
        squared_l2_fraction_tolerance=1e-6,
    )

    assert comparison.squared_l2_fraction_tolerance == 1e-6
    assert comparison.converged
    assert comparison.covered
    assert [point.persistence_length for point in comparison.points] == [
        persistence_length for persistence_length, _ in _FINAL_MODAL_SCHEDULE
    ]
    assert [point.required_degree for point in comparison.points] == [
        14,
        20,
        24,
        28,
        34,
        38,
        46,
        50,
        60,
    ]
    assert [point.prescribed_degree for point in comparison.points] == [
        degree for _, degree in _FINAL_MODAL_SCHEDULE
    ]
    assert all(point.safety_ratio >= 1.0 for point in comparison.points)
    assert all(point.achieved_squared_l2_fraction.converged for point in comparison.points)
    assert all(
        point.achieved_log_certified_relative_omitted_squared_l2_fraction <= math.log(1e-6)
        for point in comparison.points
    )
    assert [point.status for point in comparison.points] == ["covered"] * len(
        _FINAL_MODAL_SCHEDULE
    )


def test_schedule_comparison_reports_an_explicit_uncovered_fixture():
    comparison = modal_boundary_layer.compare_chapter5_wlc_modal_schedule(
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        schedule=((10.0, 12),),
        squared_l2_fraction_tolerance=1e-6,
    )

    point = comparison.points[0]
    assert comparison.converged
    assert not comparison.covered
    assert point.required_degree == 14
    assert point.prescribed_degree == 12
    assert point.safety_ratio == pytest.approx(12.0 / 14.0)
    assert point.achieved_squared_l2_fraction.converged
    assert point.achieved_log_certified_relative_omitted_squared_l2_fraction > math.log(1e-6)
    assert not point.covered
    assert point.status == "uncovered"


def test_schedule_comparison_uses_defined_zero_required_degree_safety_ratios():
    zero_degree = modal_boundary_layer.compare_chapter5_wlc_modal_schedule(
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        schedule=((10.0, 0),),
        squared_l2_fraction_tolerance=0.9,
    ).points[0]
    positive_degree = modal_boundary_layer.compare_chapter5_wlc_modal_schedule(
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        schedule=((10.0, 2),),
        squared_l2_fraction_tolerance=0.9,
    ).points[0]

    assert zero_degree.required_degree == 0
    assert zero_degree.safety_ratio == 1.0
    assert positive_degree.required_degree == 0
    assert positive_degree.safety_ratio == math.inf


@pytest.mark.parametrize(
    "schedule",
    [
        (),
        ((10.0, 20), (10.0, 22)),
        ((10.0, 21),),
        ((10.0, -2),),
        ((0.0, 20),),
    ],
)
def test_schedule_comparison_rejects_invalid_benchmark_inputs(schedule):
    with pytest.raises(ValueError):
        modal_boundary_layer.compare_chapter5_wlc_modal_schedule(
            beta=1.0,
            stacking_energy=0.0,
            excluded_volume_scale=1.0,
            schedule=schedule,
            squared_l2_fraction_tolerance=1e-6,
        )


def test_smoke_checker_marks_the_full_schedule_skipped_without_passing_it(capsys):
    status = modal_checker.main(["--mode", "smoke"])
    output = capsys.readouterr().out

    assert status == 0
    assert output.splitlines()[0] == (
        "mode=smoke squared_l2_fraction_tolerance=1e-06"
    )
    assert "full_schedule=SKIPPED/NOT RUN" in output
    assert "check=passed: smoke validation only" in output
    assert "check=passed: full schedule" not in output


def test_full_checker_prints_a_deterministic_covered_schedule_table(capsys):
    status = modal_checker.main(["--mode", "full"])
    output = capsys.readouterr().out

    assert status == 0
    assert output.splitlines()[0] == "mode=full squared_l2_fraction_tolerance=1e-06"
    assert output.splitlines()[1] == (
        "lp required_degree prescribed_degree safety_ratio achieved_squared_l2_fraction achieved_log_squared_l2_fraction status"
    )
    assert "10 14 20 1.42857142857" in output
    assert "300 60 62 1.03333333333" in output
    assert output.rstrip().endswith("check=passed: full squared_l2_fraction schedule covered")


def test_full_checker_returns_nonzero_after_an_uncovered_table_row(capsys):
    status = modal_checker.main(
        ["--mode", "full"],
        schedule=((10.0, 12),),
    )
    lines = capsys.readouterr().out.splitlines()

    failure_index = lines.index("check=failed: uncovered=10")
    row_index = next(index for index, line in enumerate(lines) if " uncovered" in line)
    assert status == 1
    assert lines[1] == (
        "lp required_degree prescribed_degree safety_ratio achieved_squared_l2_fraction achieved_log_squared_l2_fraction status"
    )
    assert lines[row_index].startswith("10 14 12 ")
    assert row_index < failure_index
    assert not any("check=passed" in line for line in lines)


def test_full_checker_returns_nonzero_after_a_nonconverged_table_row(capsys):
    status = modal_checker.main(
        ["--mode", "full"],
        schedule=((10.0, 1000),),
        maximum_terms=100,
    )
    lines = capsys.readouterr().out.splitlines()

    failure_index = lines.index("check=failed: uncovered=10 nonconverged=10")
    row_index = next(index for index, line in enumerate(lines) if " uncovered" in line)
    assert status == 1
    assert lines[1] == (
        "lp required_degree prescribed_degree safety_ratio achieved_squared_l2_fraction achieved_log_squared_l2_fraction status"
    )
    assert lines[row_index].startswith("10 14 1000 ")
    assert row_index < failure_index
    assert not any("check=passed" in line for line in lines)
