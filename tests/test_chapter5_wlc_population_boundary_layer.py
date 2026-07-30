from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import check_chapter5_wlc_population_boundary_layer as boundary_checker
from chromonic.chapter5_wlc_population_boundary_layer import (
    chapter5_wlc_population_boundary_profile,
    derive_chapter5_wlc_population_boundary_law,
    evaluate_chapter5_wlc_population_boundary_endpoint,
    evaluate_chapter5_wlc_population_boundary_universal,
)
from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_dominant_shape import (
    evaluate_chapter5_wlc_dominant_shape_bound,
)
from chromonic.chapter5_wlc_infinite import (
    evaluate_chapter5_wlc_spectral_population,
)
from chromonic.chapter5_wlc_infinite_rigid import (
    CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
)
from chromonic.chapter5_wlc_population_remainder import (
    chapter5_wlc_population_kernel_r01,
    evaluate_chapter5_wlc_population_remainder,
)
from chromonic.chapter5_wlc_rigid_asymptotics import (
    Chapter5WLCRigidBinodalAsymptote,
    solve_chapter5_wlc_rigid_binodal_asymptote,
)


def _laguerre_profile(x, terms=4000):
    x = float(x)
    previous = 1.0
    current = 1.0 - x
    partial = -current
    previous_partial = 0.0
    for degree in range(2, terms + 1):
        following = (
            (2.0 * degree - 1.0 - x) * current
            - (degree - 1.0) * previous
        ) / degree
        previous_partial = partial
        partial += (-1.0) ** degree * following / degree
        previous, current = current, following
    cesaro_endpoint = 0.5 * (partial + previous_partial)
    return 4.0 * np.exp(-x) * cesaro_endpoint


def _independent_entire_profile(x):
    x = float(x)
    z = 0.5 * x
    series = -np.log(2.0)
    term = z
    series += term
    for degree in range(1, 512):
        term *= z * degree / (degree + 1.0) ** 2
        series += term
    return 4.0 * np.exp(-x) * series


def _split_profile_integrals(points=400):
    nodes, weights = np.polynomial.legendre.leggauss(points)
    totals = np.zeros(3)
    for lower, upper in ((0.0, 8.0), (8.0, 32.0), (32.0, 80.0)):
        x = lower + 0.5 * (nodes + 1.0) * (upper - lower)
        w = 0.5 * (upper - lower) * weights
        profile = chapter5_wlc_population_boundary_profile(x)
        totals += (
            np.sum(w * profile),
            np.sum(w * x * profile),
            np.sum(w * profile**2),
        )
    return totals


def test_population_boundary_profile_is_vectorized_readonly_and_finite():
    x = np.array([0.0, 0.1, 1.0, 4.0, 12.0, 100.0])
    profile = chapter5_wlc_population_boundary_profile(x)

    assert profile.shape == x.shape
    assert profile[0] == pytest.approx(-4.0 * np.log(2.0), rel=2e-15)
    assert np.all(np.isfinite(profile))
    assert not profile.flags.writeable
    with pytest.raises(ValueError):
        profile[0] = 0.0


@pytest.mark.parametrize("value", [-1.0, np.inf, -np.inf, np.nan, True])
def test_population_boundary_profile_rejects_invalid_inputs(value):
    with pytest.raises((TypeError, ValueError), match="nonnegative|finite"):
        chapter5_wlc_population_boundary_profile(value)


@pytest.mark.parametrize("x", [0.0, 0.1, 1.0, 4.0, 12.0])
def test_closed_profile_matches_independent_laguerre_sum(x):
    actual = float(chapter5_wlc_population_boundary_profile(x))
    expected = _laguerre_profile(x)

    assert actual == pytest.approx(expected, abs=2.0e-6)


@pytest.mark.parametrize("x", [40.0, 80.0, 80.0001, 100.0, 200.0])
def test_profile_does_not_stop_before_the_entire_series_peak(x):
    actual = float(chapter5_wlc_population_boundary_profile(x))
    expected = _independent_entire_profile(x)

    assert actual == pytest.approx(expected, rel=2.0e-13, abs=1.0e-300)


def test_profile_is_continuous_across_the_scaled_asymptotic_switch():
    left = float(chapter5_wlc_population_boundary_profile(80.0))
    right = float(chapter5_wlc_population_boundary_profile(80.00000001))

    assert left == pytest.approx(right, rel=1.0e-7)


def test_universal_quadrature_closes_moments_and_l2_amplitude():
    result = evaluate_chapter5_wlc_population_boundary_universal()
    independent = _split_profile_integrals()

    assert result.quadrature_points == 800
    assert result.quadrature_upper == 80.0
    assert result.mass_moment == pytest.approx(0.0, abs=result.identity_budget)
    assert result.second_moment == pytest.approx(2.0, abs=result.identity_budget)
    assert result.relative_l2_amplitude == pytest.approx(
        1.055958637204,
        abs=2.0e-11,
    )
    assert result.profile_l2_integral == pytest.approx(
        2.0 * result.relative_l2_amplitude**2,
        rel=2e-15,
    )
    assert independent[0] / 2.0 == pytest.approx(
        result.mass_moment,
        abs=4.0 * result.identity_budget,
    )
    assert independent[1] / 2.0 == pytest.approx(
        result.second_moment,
        abs=4.0 * result.identity_budget,
    )
    assert np.sqrt(independent[2] / 2.0) == pytest.approx(
        result.relative_l2_amplitude,
        abs=4.0 * result.amplitude_budget,
    )
    assert result.status == "closed"
    with pytest.raises(FrozenInstanceError):
        result.mass_moment = 1.0


@pytest.mark.parametrize("points", [True, 31, 4097, 200.5])
def test_universal_quadrature_rejects_invalid_point_controls(points):
    with pytest.raises((TypeError, ValueError), match="quadrature_points"):
        evaluate_chapter5_wlc_population_boundary_universal(
            quadrature_points=points,
        )


@pytest.mark.parametrize("upper", [0.0, -1.0, np.inf, np.nan, True])
def test_universal_quadrature_rejects_invalid_upper_limit(upper):
    with pytest.raises((TypeError, ValueError), match="quadrature_upper"):
        evaluate_chapter5_wlc_population_boundary_universal(
            quadrature_upper=upper,
        )


def test_conditional_boundary_law_has_no_fit_powers_and_amplitudes():
    asymptote = solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    universal = evaluate_chapter5_wlc_population_boundary_universal()
    result = derive_chapter5_wlc_population_boundary_law(asymptote)
    expected_epsilon = (
        asymptote.tail_gap_amplitude
        / (2.0 * asymptote.localization_amplitude)
    )

    assert result.epsilon_amplitude == pytest.approx(expected_epsilon, rel=2e-15)
    assert result.relative_l2_amplitude == pytest.approx(
        universal.relative_l2_amplitude * expected_epsilon,
        rel=2e-15,
    )
    assert result.absolute_l2_amplitude == pytest.approx(
        result.relative_l2_amplitude
        * np.sqrt(asymptote.localization_amplitude),
        rel=2e-15,
    )
    assert result.absolute_l2_power == pytest.approx(0.1)
    assert result.relative_l2_power == pytest.approx(-0.3)
    assert result.fixed_mode_power == pytest.approx(-1.1)
    assert result.sobolev_power(0.0) == pytest.approx(0.1)
    assert result.sobolev_power(0.25) == pytest.approx(0.0)
    assert result.sobolev_power(0.5) == pytest.approx(-0.1)
    assert result.sobolev_power(1.0) == pytest.approx(-0.3)
    assert result.sobolev_power(2.5) == pytest.approx(-0.9)
    assert result.sobolev_power(3.0) == pytest.approx(-1.1)
    assert result.sobolev_power(4.0) == pytest.approx(-1.1)
    assert result.sobolev_log_correction(2.5) == 0.0
    assert result.sobolev_log_correction(3.0) == 0.5
    assert result.sobolev_log_correction(4.0) == 0.0
    assert result.fixed_mode_amplitude(2) == pytest.approx(
        -3.0 * np.sqrt(5.0) * expected_epsilon
        / asymptote.localization_amplitude,
        rel=2e-15,
    )
    assert result.claim_label == "conditional_harmonic_population_boundary_law"
    assert result.status == "closed"


@pytest.mark.parametrize("degree", [-2, 0, 1, 3, 2.0, True])
def test_conditional_boundary_law_rejects_invalid_fixed_degree(degree):
    result = derive_chapter5_wlc_population_boundary_law(
        solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    )
    with pytest.raises((TypeError, ValueError), match="positive even"):
        result.fixed_mode_amplitude(degree)


@pytest.mark.parametrize("order", [-0.1, np.inf, np.nan, True])
def test_conditional_boundary_law_rejects_invalid_sobolev_order(order):
    result = derive_chapter5_wlc_population_boundary_law(
        solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    )
    with pytest.raises((TypeError, ValueError), match="Sobolev order"):
        result.sobolev_power(order)


def test_conditional_boundary_law_rejects_malformed_asymptote():
    asymptote = solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)
    malformed = Chapter5WLCRigidBinodalAsymptote(
        **{
            **asymptote.__dict__,
            "tail_gap_amplitude": np.nan,
        }
    )

    with pytest.raises(ValueError, match="asymptote.*finite"):
        derive_chapter5_wlc_population_boundary_law(malformed)


@pytest.fixture(scope="module")
def real_endpoint_sources():
    basis = even_legendre_wlc_basis(12, 160)
    propagator = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=np.array([1.0]),
        field_coefficients=np.array([-1.2, 0.11, -0.025, 0.006, -0.001, 0.0002]),
        persistence_length=30.0,
    )
    lambda_effective = propagator.dominant_eigenvalue + 0.2
    population = evaluate_chapter5_wlc_spectral_population(
        propagator,
        lambda_effective=lambda_effective,
        beta=1.0,
        stacking_energy=0.0,
    )
    remainder = evaluate_chapter5_wlc_population_remainder(
        propagator,
        population,
        lambda_effective=lambda_effective,
    )
    shape = evaluate_chapter5_wlc_dominant_shape_bound(
        propagator,
        predicted_localization_parameter=20.0,
    )
    return remainder, shape


@pytest.fixture(scope="module")
def real_boundary_endpoint(real_endpoint_sources):
    remainder, shape = real_endpoint_sources
    return evaluate_chapter5_wlc_population_boundary_endpoint(
        remainder,
        shape,
        evaluate_chapter5_wlc_population_boundary_universal(),
    )


def test_boundary_endpoint_preserves_source_dimensions_and_readonly_modes(
    real_endpoint_sources,
    real_boundary_endpoint,
):
    remainder, shape = real_endpoint_sources
    result = real_boundary_endpoint

    assert result.source_state_count == remainder.source_state_count
    assert result.source_mode_count == remainder.source_mode_count
    assert result.source_maximum_degree == shape.source_maximum_degree
    assert result.localization_parameter == shape.trial.localization_parameter
    assert np.array_equal(result.degrees, np.arange(0, 14, 2))
    assert np.array_equal(result.fixed_degrees, np.array([2, 4, 6]))
    for values in (
        result.degrees,
        result.fixed_degrees,
        result.fixed_remainder_coefficients,
        result.fixed_cross_coefficients,
    ):
        assert not values.flags.writeable
    with pytest.raises(FrozenInstanceError):
        result.absolute_l2 = 0.0


def test_boundary_endpoint_norms_match_independent_direct_calculations(
    real_endpoint_sources,
    real_boundary_endpoint,
):
    remainder, _ = real_endpoint_sources
    result = real_boundary_endpoint
    direct_absolute = np.linalg.norm(remainder.remainder_coefficients)
    direct_dominant = np.linalg.norm(remainder.dominant_coefficients)
    direct_population = np.linalg.norm(remainder.population_coefficients)

    assert result.absolute_l2 == pytest.approx(direct_absolute, rel=2e-15)
    assert result.dominant_l2 == pytest.approx(direct_dominant, rel=2e-15)
    assert result.population_l2 == pytest.approx(direct_population, rel=2e-15)
    assert result.relative_dominant_l2 == pytest.approx(
        direct_absolute / direct_dominant,
        rel=2e-15,
    )
    assert result.relative_population_l2 == pytest.approx(
        direct_absolute / direct_population,
        rel=2e-15,
    )
    assert result.cross_relative_l2 == pytest.approx(
        np.linalg.norm(remainder.dominant_excited_cross) / direct_dominant,
        rel=2e-15,
    )
    assert result.diagonal_relative_l2 == pytest.approx(
        np.linalg.norm(remainder.excited_diagonal) / direct_dominant,
        rel=2e-15,
    )
    assert result.excited_cross_relative_l2 == pytest.approx(
        np.linalg.norm(remainder.excited_excited_cross) / direct_dominant,
        rel=2e-15,
    )


def test_boundary_endpoint_weak_norms_and_fixed_modes_are_direct(
    real_endpoint_sources,
    real_boundary_endpoint,
):
    remainder, _ = real_endpoint_sources
    result = real_boundary_endpoint
    degrees = result.degrees.astype(float)
    coefficients = remainder.remainder_coefficients

    expected_hm05 = np.sqrt(
        np.sum(coefficients**2 / np.sqrt(1.0 + degrees * (degrees + 1.0)))
    )
    expected_hm1 = np.sqrt(
        np.sum(coefficients**2 / (1.0 + degrees * (degrees + 1.0)))
    )
    assert result.hminus_half_norm == pytest.approx(expected_hm05, rel=2e-15)
    assert result.hminus_one_norm == pytest.approx(expected_hm1, rel=2e-15)
    assert np.array_equal(
        result.fixed_remainder_coefficients,
        remainder.remainder_coefficients[1:4],
    )
    assert np.array_equal(
        result.fixed_cross_coefficients,
        remainder.dominant_excited_cross[1:4],
    )


def test_boundary_endpoint_profile_ratios_use_no_fit_universal_prediction(
    real_endpoint_sources,
    real_boundary_endpoint,
):
    remainder, shape = real_endpoint_sources
    result = real_boundary_endpoint
    universal = evaluate_chapter5_wlc_population_boundary_universal()
    expected_r01 = chapter5_wlc_population_kernel_r01(
        remainder.tail_gap,
        remainder.top_two_even_spacing,
    )
    expected_cross = universal.relative_l2_amplitude * expected_r01
    expected_p2 = (
        -3.0
        * np.sqrt(5.0)
        * expected_r01
        / shape.trial.localization_parameter
    )

    assert result.epsilon == pytest.approx(
        remainder.tail_gap / remainder.top_two_even_spacing,
        rel=2e-15,
    )
    assert result.r01 == pytest.approx(expected_r01, rel=2e-15)
    assert result.predicted_cross_relative_l2 == pytest.approx(
        expected_cross,
        rel=2e-15,
    )
    assert result.cross_profile_ratio == pytest.approx(
        result.cross_relative_l2 / expected_cross,
        rel=2e-15,
    )
    assert result.predicted_cross_p2 == pytest.approx(expected_p2, rel=2e-15)
    assert result.fixed_p2_profile_ratio == pytest.approx(
        remainder.dominant_excited_cross[1] / expected_p2,
        rel=2e-15,
    )
    assert result.status == "closed"


@pytest.mark.parametrize(
    ("source_name", "replacement", "message"),
    [
        ("remainder", {"status": "near_degenerate"}, "remainder.*closed"),
        ("shape", {"status": "unresolved"}, "shape.*closed"),
        ("remainder", {"source_state_count": 99}, "source dimensions"),
        ("remainder", {"tail_gap": 0.0}, "tail gap"),
    ],
)
def test_boundary_endpoint_fails_closed_on_invalid_sources(
    real_endpoint_sources,
    source_name,
    replacement,
    message,
):
    remainder, shape = real_endpoint_sources
    if source_name == "remainder":
        remainder = replace(remainder, **replacement)
    else:
        shape = replace(shape, **replacement)

    with pytest.raises(ValueError, match=message):
        evaluate_chapter5_wlc_population_boundary_endpoint(
            remainder,
            shape,
            evaluate_chapter5_wlc_population_boundary_universal(),
        )


def test_boundary_endpoint_rejects_nonfinite_coefficients(real_endpoint_sources):
    remainder, shape = real_endpoint_sources
    coefficients = np.array(remainder.remainder_coefficients, copy=True)
    coefficients[-1] = np.nan
    malformed = replace(remainder, remainder_coefficients=coefficients)

    with pytest.raises(ValueError, match="coefficients.*finite"):
        evaluate_chapter5_wlc_population_boundary_endpoint(
            malformed,
            shape,
            evaluate_chapter5_wlc_population_boundary_universal(),
        )


def _checker_refinement(
    *,
    schedule=CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
    roots=True,
    tails=True,
    crossings=True,
    modal=True,
    source_status="wlc_infinite_rigid_refinement_converged",
):
    points = []
    final_sources = []
    for persistence_length, degrees in schedule:
        for maximum_degree in degrees:
            propagator = object()
            population = object()
            lambda_effective = 2.0 + 0.001 * persistence_length
            if maximum_degree == degrees[-1]:
                final_sources.append((propagator, population, lambda_effective))
            phase = SimpleNamespace(
                lambda_effective=lambda_effective,
                state=SimpleNamespace(
                    propagator=propagator,
                    spectral_population=population,
                ),
            )
            points.append(
                SimpleNamespace(
                    persistence_length=persistence_length,
                    maximum_degree=maximum_degree,
                    root=SimpleNamespace(
                        result=SimpleNamespace(
                            nematic=SimpleNamespace(result=phase),
                        ),
                    ),
                )
            )
    return (
        SimpleNamespace(
            schedule=schedule,
            points=tuple(points),
            finite_roots_converged=roots,
            tails_normalizable=tails,
            physical_crossings=crossings,
            modal_cutoff_converged=modal,
            status=source_status,
        ),
        final_sources,
    )


def _checker_endpoint(index, *, status="closed", cross_ratio=0.97):
    scale = index + 1.0
    return SimpleNamespace(
        localization_parameter=10.0 + index,
        tail_gap=0.3 / np.sqrt(scale),
        top_two_even_spacing=0.8 / scale**0.2,
        epsilon=0.375 / scale**0.3,
        r01=0.2 / scale**0.25,
        absolute_l2=0.8 + 0.08 * index,
        dominant_l2=3.0 + index,
        relative_dominant_l2=0.30 - 0.02 * index,
        relative_population_l2=0.36 - 0.02 * index,
        cross_relative_l2=0.22 - 0.012 * index,
        diagonal_relative_l2=0.05 / scale,
        excited_cross_relative_l2=0.02 / scale,
        hminus_half_norm=0.4 - 0.01 * index,
        hminus_one_norm=0.2 - 0.012 * index,
        fixed_remainder_coefficients=np.array(
            [-0.30 / scale, -0.20 / scale, -0.10 / scale]
        ),
        predicted_cross_relative_l2=0.2 - 0.01 * index,
        cross_profile_ratio=cross_ratio,
        fixed_p2_profile_ratio=0.9,
        status=status,
    )


def _checker_asymptote():
    return solve_chapter5_wlc_rigid_binodal_asymptote(1.0, 0.0, 1.0)


def test_boundary_checker_smoke_truthfully_skips_full_continuation(capsys):
    status = boundary_checker.main(["--mode", "smoke"])
    output = capsys.readouterr().out

    assert status == 0
    assert "full_continuation=SKIPPED/NOT RUN" in output
    assert "status=not_run" in output
    assert "endpoint evidence" not in output


def test_boundary_checker_uses_authoritative_schedule_and_endpoint_sources(capsys):
    refinement, final_sources = _checker_refinement()
    schedules = []
    remainder_calls = []
    shape_calls = []
    counter = iter(range(9))

    def refinement_evaluator(schedule):
        schedules.append(schedule)
        return refinement

    def remainder_evaluator(propagator, population, lambda_effective):
        remainder_calls.append((propagator, population, lambda_effective))
        return SimpleNamespace(status="closed")

    def shape_evaluator(propagator, predicted_localization_parameter):
        shape_calls.append((propagator, predicted_localization_parameter))
        return SimpleNamespace(status="closed")

    status = boundary_checker.main(
        ["--mode", "full"],
        refinement_evaluator=refinement_evaluator,
        remainder_evaluator=remainder_evaluator,
        shape_evaluator=shape_evaluator,
        endpoint_evaluator=lambda *args: _checker_endpoint(next(counter)),
        asymptote_evaluator=_checker_asymptote,
    )
    capsys.readouterr()

    assert status == 0
    assert schedules == [CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE]
    assert schedules[0] is CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
    assert remainder_calls == final_sources
    assert [item[0] for item in shape_calls] == [item[0] for item in final_sources]
    localization_amplitude = _checker_asymptote().localization_amplitude
    assert [item[1] for item in shape_calls] == pytest.approx(
        [
            localization_amplitude * persistence_length**0.8
            for persistence_length, _ in CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
        ]
    )


def test_boundary_checker_rejects_truncated_returned_schedule(capsys):
    refinement, _ = _checker_refinement(
        schedule=CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE[:-1]
    )
    counter = iter(range(8))

    status = boundary_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        remainder_evaluator=lambda *args: SimpleNamespace(status="closed"),
        shape_evaluator=lambda *args, **kwargs: SimpleNamespace(status="closed"),
        endpoint_evaluator=lambda *args: _checker_endpoint(next(counter)),
        asymptote_evaluator=_checker_asymptote,
    )
    output = capsys.readouterr().out

    assert status == 1
    assert "check=failed: status=not_converged" in output


def test_boundary_checker_prints_nine_rows_and_separates_analytic_powers(capsys):
    refinement, _ = _checker_refinement()
    counter = iter(range(9))

    status = boundary_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        remainder_evaluator=lambda *args: SimpleNamespace(status="closed"),
        shape_evaluator=lambda *args, **kwargs: SimpleNamespace(status="closed"),
        endpoint_evaluator=lambda *args: _checker_endpoint(next(counter)),
        asymptote_evaluator=_checker_asymptote,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 0
    assert lines[0] == "mode=full"
    assert sum(line[:1].isdigit() for line in lines) == 9
    assert any(
        line.startswith("analytic_powers=claim_label:conditional_harmonic")
        for line in lines
    )
    assert any(
        line.startswith("effective_powers=evidence_label:numerical_endpoint_evidence")
        for line in lines
    )
    assert lines[-1] == "check=passed: population boundary-layer split closed"


@pytest.mark.parametrize(
    ("refinement_kwargs", "local_status", "cross_ratio", "expected"),
    [
        ({"roots": False}, "closed", 0.97, "not_converged"),
        (
            {"source_status": "wlc_infinite_rigid_root_not_converged"},
            "closed",
            0.97,
            "not_converged",
        ),
        ({}, "unresolved", 0.97, "local_not_closed"),
        ({}, "closed", 1.2, "profile_not_converged"),
    ],
)
def test_boundary_checker_fails_closed(
    capsys,
    refinement_kwargs,
    local_status,
    cross_ratio,
    expected,
):
    refinement, _ = _checker_refinement(**refinement_kwargs)
    counter = iter(range(9))

    status = boundary_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        remainder_evaluator=lambda *args: SimpleNamespace(status="closed"),
        shape_evaluator=lambda *args, **kwargs: SimpleNamespace(status="closed"),
        endpoint_evaluator=lambda *args: _checker_endpoint(
            next(counter),
            status=local_status,
            cross_ratio=cross_ratio,
        ),
        asymptote_evaluator=_checker_asymptote,
    )
    output = capsys.readouterr().out

    assert status == 1
    assert f"check=failed: status={expected}" in output
