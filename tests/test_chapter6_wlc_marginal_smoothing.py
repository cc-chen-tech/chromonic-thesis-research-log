import math
from dataclasses import replace

import numpy as np
import pytest

from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
)
from chromonic.chapter6_spherical_wlc import (
    chapter6_real_apolar_wlc_basis,
    evaluate_chapter6_spherical_wlc_axisymmetric_stability,
    evaluate_chapter6_spherical_wlc_generalized_stability,
    evaluate_chapter6_spherical_wlc_population,
    evaluate_chapter6_spherical_wlc_propagator,
)
from chromonic.chapter6_continuum_fredholm import (
    evaluate_chapter6_fredholm_factorization,
)
from chromonic.chapter6_wlc_marginal_smoothing import (
    chapter6_isotropic_wlc_tail_bound,
    chapter6_ordered_marginal_tail_bound,
    evaluate_chapter6_marginal_smoothing_diagnostic,
    evaluate_chapter6_second_moment_marginal,
)
from scripts import check_chapter6_spherical_wlc_axisymmetric_stability as raw_checker
from scripts import check_chapter6_wlc_marginal_smoothing as smoothing_checker


@pytest.fixture(scope="module")
def degree_two_ordered_population():
    quadrature = chapter6_full_sphere_quadrature(8, 16)
    basis = chapter6_real_apolar_wlc_basis(2, quadrature)
    field = np.zeros(len(basis.mode_degrees) - 1)
    axisymmetric_index = int(basis.axisymmetric_indices[1] - 1)
    field[axisymmetric_index] = -0.35
    propagator = evaluate_chapter6_spherical_wlc_propagator(
        basis=basis,
        lengths=np.array([1.0]),
        field_coefficients=field,
        persistence_length=5.0,
    )
    return evaluate_chapter6_spherical_wlc_population(
        propagator=propagator,
        molecular_density=1.3,
        lambda_effective=1.8,
    )


@pytest.fixture(scope="module")
def degree_four_factorization():
    config = raw_checker.CHAPTER6_WLC_STABILITY_REFINEMENT[0]
    _, phase, _ = raw_checker._solve_authoritative_source(config)
    raw = evaluate_chapter6_spherical_wlc_axisymmetric_stability(
        phase,
        perturbation_size=2e-4,
    )
    generalized = evaluate_chapter6_spherical_wlc_generalized_stability(raw)
    return evaluate_chapter6_fredholm_factorization(generalized)


def test_ordered_marginal_tail_uses_first_unresolved_onsager_mode():
    result = chapter6_ordered_marginal_tail_bound(
        maximum_degree=12,
        molecular_density=2.0,
        angular_excluded_scale=0.7,
        second_length_moment=9.0,
        density_cap=3.0,
    )
    degree = 14
    prefactor = 2.0 * 0.7 * 2.0 * 9.0 * 3.0
    exact = prefactor * -chapter6_onsager_even_eigenvalue_closed_form(degree)
    inverse_cube = prefactor / degree**3

    assert result.maximum_degree == 12
    assert result.next_even_degree == degree
    assert result.molecular_density == pytest.approx(2.0)
    assert result.angular_excluded_scale == pytest.approx(0.7)
    assert result.second_length_moment == pytest.approx(9.0)
    assert result.density_cap == pytest.approx(3.0)
    assert result.onsager_magnitude == pytest.approx(
        -chapter6_onsager_even_eigenvalue_closed_form(degree)
    )
    assert result.exact_spectrum_tail_bound == pytest.approx(exact)
    assert result.inverse_cube_tail_bound == pytest.approx(inverse_cube)
    assert result.exact_spectrum_tail_bound <= result.inverse_cube_tail_bound
    assert result.closed
    assert result.status == "chapter6_ordered_marginal_tail_bound_closed"


def test_even_onsager_magnitudes_decrease_after_degree_two():
    degrees = np.arange(4, 202, 2)
    magnitudes = np.asarray(
        [
            -chapter6_onsager_even_eigenvalue_closed_form(int(degree))
            for degree in degrees
        ]
    )

    assert np.all(magnitudes > 0.0)
    assert np.all(np.diff(magnitudes) < 0.0)


@pytest.mark.parametrize(
    ("maximum_degree", "density", "scale", "second", "cap", "error"),
    [
        (True, 1.0, 0.7, 2.0, 1.0, TypeError),
        (3, 1.0, 0.7, 2.0, 1.0, ValueError),
        (0, 1.0, 0.7, 2.0, 1.0, ValueError),
        (4, True, 0.7, 2.0, 1.0, TypeError),
        (4, 0.0, 0.7, 2.0, 1.0, ValueError),
        (4, np.nan, 0.7, 2.0, 1.0, ValueError),
        (4, 1.0, True, 2.0, 1.0, TypeError),
        (4, 1.0, 0.0, 2.0, 1.0, ValueError),
        (4, 1.0, np.inf, 2.0, 1.0, ValueError),
        (4, 1.0, 0.7, True, 1.0, TypeError),
        (4, 1.0, 0.7, -1.0, 1.0, ValueError),
        (4, 1.0, 0.7, np.nan, 1.0, ValueError),
        (4, 1.0, 0.7, 2.0, True, TypeError),
        (4, 1.0, 0.7, 2.0, 0.0, ValueError),
        (4, 1.0, 0.7, 2.0, math.inf, ValueError),
    ],
)
def test_ordered_marginal_tail_rejects_invalid_inputs(
    maximum_degree,
    density,
    scale,
    second,
    cap,
    error,
):
    with pytest.raises(error):
        chapter6_ordered_marginal_tail_bound(
            maximum_degree,
            density,
            scale,
            second,
            cap,
        )


def test_isotropic_wlc_tail_uses_exact_diffusive_susceptibility_bound():
    result = chapter6_isotropic_wlc_tail_bound(
        maximum_degree=8,
        molecular_density=1.7,
        angular_excluded_scale=0.7,
        persistence_length=10.0,
    )
    degree = 10
    omega = degree * (degree + 1.0) / 20.0
    susceptibility = 2.0 * 1.7 / omega
    onsager_magnitude = float(
        -chapter6_onsager_even_eigenvalue_closed_form(degree)
    )
    exact = 2.0 * 0.7 * 1.7 * onsager_magnitude * susceptibility
    inverse_cube = (
        8.0 * 0.7 * 1.7**2 * 10.0 / (degree**4 * (degree + 1.0))
    )

    assert result.maximum_degree == 8
    assert result.next_even_degree == degree
    assert result.molecular_density == pytest.approx(1.7)
    assert result.angular_excluded_scale == pytest.approx(0.7)
    assert result.persistence_length == pytest.approx(10.0)
    assert result.diffusion_rate == pytest.approx(omega)
    assert result.susceptibility_upper_bound == pytest.approx(susceptibility)
    assert result.onsager_magnitude == pytest.approx(onsager_magnitude)
    assert result.exact_spectrum_tail_bound == pytest.approx(exact)
    assert result.inverse_cube_tail_bound == pytest.approx(inverse_cube)
    assert result.exact_spectrum_tail_bound <= result.inverse_cube_tail_bound
    assert result.closed
    assert result.status == "chapter6_isotropic_wlc_tail_bound_closed"


def test_isotropic_susceptibility_bound_dominates_direct_chain_sum():
    lengths = np.arange(1.0, 7.0)
    aggregate_densities = np.array([0.3, 0.18, 0.09, 0.04, 0.015, 0.004])
    molecular_density = float(np.dot(lengths, aggregate_densities))
    persistence_length = 6.5
    result = chapter6_isotropic_wlc_tail_bound(
        maximum_degree=4,
        molecular_density=molecular_density,
        angular_excluded_scale=0.5,
        persistence_length=persistence_length,
    )
    omega = result.diffusion_rate
    direct = float(
        2.0
        * np.sum(
            aggregate_densities
            * (
                lengths / omega
                - (1.0 - np.exp(-omega * lengths)) / omega**2
            )
        )
    )

    assert direct > 0.0
    assert direct <= result.susceptibility_upper_bound


@pytest.mark.parametrize(
    ("maximum_degree", "density", "scale", "persistence", "error"),
    [
        (True, 1.0, 0.7, 10.0, TypeError),
        (3, 1.0, 0.7, 10.0, ValueError),
        (0, 1.0, 0.7, 10.0, ValueError),
        (4, True, 0.7, 10.0, TypeError),
        (4, 0.0, 0.7, 10.0, ValueError),
        (4, np.nan, 0.7, 10.0, ValueError),
        (4, 1.0, True, 10.0, TypeError),
        (4, 1.0, -0.7, 10.0, ValueError),
        (4, 1.0, np.inf, 10.0, ValueError),
        (4, 1.0, 0.7, True, TypeError),
        (4, 1.0, 0.7, 0.0, ValueError),
        (4, 1.0, 0.7, np.nan, ValueError),
    ],
)
def test_isotropic_wlc_tail_rejects_invalid_inputs(
    maximum_degree,
    density,
    scale,
    persistence,
    error,
):
    with pytest.raises(error):
        chapter6_isotropic_wlc_tail_bound(
            maximum_degree,
            density,
            scale,
            persistence,
        )


def _direct_weighted_modes(population, terminal_length):
    propagator = population.propagator
    exponents = propagator.eigenvalues - population.lambda_effective
    projections = propagator.eigenvectors[0, :]
    transformed = np.asarray(
        [
            propagator.eigenvectors.T @ tensor @ propagator.eigenvectors
            for tensor in propagator.basis.gaunt_tensors
        ]
    )
    gaps = exponents[:, None] - exponents[None, :]
    midpoint = 0.5 * (exponents[:, None] + exponents[None, :])
    degenerate = gaps == 0.0
    direct = np.zeros(len(propagator.basis.mode_degrees))
    for length in range(1, terminal_length + 1):
        exponential = np.exp(length * exponents)
        divided = np.empty_like(gaps)
        np.divide(
            exponential[:, None] - exponential[None, :],
            gaps,
            out=divided,
            where=gaps != 0.0,
        )
        divided[degenerate] = (
            length * np.exp(length * midpoint[degenerate])
        )
        direct += length * population.amplitude * np.einsum(
            "i,j,ij,cij->c",
            projections,
            projections,
            divided,
            transformed,
            optimize=True,
        )
    return direct


def test_second_moment_marginal_matches_direct_length_sum(
    degree_two_ordered_population,
):
    result = evaluate_chapter6_second_moment_marginal(
        degree_two_ordered_population
    )
    direct = _direct_weighted_modes(
        degree_two_ordered_population,
        terminal_length=160,
    )

    assert result.weighted_harmonic_densities == pytest.approx(
        direct,
        rel=2e-11,
        abs=2e-12,
    )


def test_second_moment_marginal_reconstructs_mass_and_normalization(
    degree_two_ordered_population,
):
    population = degree_two_ordered_population
    result = evaluate_chapter6_second_moment_marginal(population)
    weights = population.propagator.basis.quadrature.weights

    assert result.source is population
    assert result.weighted_harmonic_densities[0] == pytest.approx(
        population.second_length_moment,
        rel=5e-12,
    )
    assert result.normalized_harmonic_coefficients[0] == pytest.approx(1.0)
    assert np.dot(result.quadrature_values, weights) == pytest.approx(
        1.0,
        abs=5e-12,
    )
    assert result.second_moment_reconstruction_error < 5e-10
    assert result.normalization_error < 5e-10
    assert result.minimum_density == pytest.approx(
        np.min(result.quadrature_values)
    )
    assert result.observed_density_cap == pytest.approx(
        np.max(result.quadrature_values)
    )
    assert result.algebraically_closed
    assert result.status == "chapter6_second_moment_marginal_reconstructed"
    assert not result.spectral_exponents.flags.writeable
    assert not result.weighted_harmonic_densities.flags.writeable
    assert not result.normalized_harmonic_coefficients.flags.writeable
    assert not result.quadrature_values.flags.writeable


def test_second_moment_marginal_rejects_mismatched_second_moment(
    degree_two_ordered_population,
):
    population = degree_two_ordered_population
    mismatched = replace(
        population,
        second_length_moment=1.1 * population.second_length_moment,
    )

    with pytest.raises(RuntimeError, match="constant-mode second moment"):
        evaluate_chapter6_second_moment_marginal(mismatched)


@pytest.mark.parametrize("tolerance", [True, 0.0, -1.0, np.nan, np.inf])
def test_second_moment_marginal_rejects_invalid_tolerance(
    degree_two_ordered_population,
    tolerance,
):
    error = TypeError if tolerance is True else ValueError
    with pytest.raises(error):
        evaluate_chapter6_second_moment_marginal(
            degree_two_ordered_population,
            reconstruction_tolerance=tolerance,
        )


def test_second_moment_marginal_rejects_invalid_population_source(
    degree_two_ordered_population,
):
    with pytest.raises(TypeError):
        evaluate_chapter6_second_moment_marginal(object())

    propagator = degree_two_ordered_population.propagator
    nonnormalizable = replace(
        degree_two_ordered_population,
        lambda_effective=propagator.dominant_eigenvalue - 0.1,
    )
    with pytest.raises(ValueError, match="normalizable"):
        evaluate_chapter6_second_moment_marginal(nonnormalizable)

    bad_propagator = replace(
        propagator,
        eigenvalues=np.full_like(propagator.eigenvalues, np.nan),
    )
    nonfinite = replace(
        degree_two_ordered_population,
        propagator=bad_propagator,
    )
    with pytest.raises(ValueError, match="finite"):
        evaluate_chapter6_second_moment_marginal(nonfinite)


def test_marginal_smoothing_diagnostic_preserves_continuum_boundary(
    degree_four_factorization,
):
    factorization = degree_four_factorization
    result = evaluate_chapter6_marginal_smoothing_diagnostic(factorization)

    assert result.source is factorization
    assert result.marginal.algebraically_closed
    assert result.ordered_tail.closed
    assert result.isotropic_baseline.closed
    assert result.finite_physical_margin == pytest.approx(
        factorization.finite_physical_ratio
    )
    assert result.exact_bound_to_margin > 1.0
    assert result.inverse_cube_bound_to_margin > result.exact_bound_to_margin
    assert not result.finite_tail_submargin
    assert not result.marginal.pointwise_nonnegative
    assert not result.source_continuum_certified
    assert not result.marginal_cap_continuum_certified
    assert not result.low_block_continuum_certified
    assert not result.quotient_continuum_certified
    assert not result.continuum_coercive
    assert result.status == (
        "chapter6_marginal_smoothing_finite_source_diagnostic"
    )


def test_marginal_smoothing_diagnostic_matches_pure_theorems(
    degree_four_factorization,
):
    result = evaluate_chapter6_marginal_smoothing_diagnostic(
        degree_four_factorization
    )
    phase = degree_four_factorization.source.source.reduced_hessian.source
    state = phase.state
    population = state.population
    expected_ordered = chapter6_ordered_marginal_tail_bound(
        state.basis.maximum_degree,
        state.target_molecular_density,
        state.geometry.angular_excluded_scale,
        population.second_length_moment,
        result.marginal.observed_density_cap,
    )
    expected_isotropic = chapter6_isotropic_wlc_tail_bound(
        state.basis.maximum_degree,
        state.target_molecular_density,
        state.geometry.angular_excluded_scale,
        population.propagator.persistence_length,
    )

    assert result.ordered_tail == expected_ordered
    assert result.isotropic_baseline == expected_isotropic
    assert result.exact_bound_to_margin == pytest.approx(
        expected_ordered.exact_spectrum_tail_bound
        / result.finite_physical_margin
    )
    assert result.inverse_cube_bound_to_margin == pytest.approx(
        expected_ordered.inverse_cube_tail_bound
        / result.finite_physical_margin
    )


def test_marginal_smoothing_diagnostic_rejects_invalid_factorization(
    degree_four_factorization,
):
    with pytest.raises(TypeError):
        evaluate_chapter6_marginal_smoothing_diagnostic(object())

    with pytest.raises(ValueError, match="closed"):
        evaluate_chapter6_marginal_smoothing_diagnostic(
            replace(degree_four_factorization, closed=False)
        )

    with pytest.raises(ValueError, match="densities must agree"):
        evaluate_chapter6_marginal_smoothing_diagnostic(
            replace(
                degree_four_factorization,
                molecular_density=1.01
                * degree_four_factorization.molecular_density,
            )
        )


def _replace_factorization_phase(factorization, phase):
    generalized = factorization.source
    axisymmetric = generalized.source
    reduced_hessian = axisymmetric.reduced_hessian
    return replace(
        factorization,
        source=replace(
            generalized,
            source=replace(
                axisymmetric,
                reduced_hessian=replace(reduced_hessian, source=phase),
            ),
        ),
    )


def test_marginal_smoothing_diagnostic_rejects_nonstationary_phase(
    degree_four_factorization,
):
    phase = degree_four_factorization.source.source.reduced_hessian.source
    nonstationary = replace(phase, max_abs_residual=1e-3)

    with pytest.raises(ValueError, match="stationary"):
        evaluate_chapter6_marginal_smoothing_diagnostic(
            _replace_factorization_phase(
                degree_four_factorization,
                nonstationary,
            )
        )


def test_marginal_smoothing_diagnostic_rejects_open_pressure_identity(
    degree_four_factorization,
):
    phase = degree_four_factorization.source.source.reduced_hessian.source
    open_pressure = replace(
        phase,
        state=replace(phase.state, pressure_identity_error=1e-3),
    )

    with pytest.raises(ValueError, match="pressure identity"):
        evaluate_chapter6_marginal_smoothing_diagnostic(
            _replace_factorization_phase(
                degree_four_factorization,
                open_pressure,
            )
        )


def test_marginal_smoothing_diagnostic_rejects_nonnormalizable_tail(
    degree_four_factorization,
):
    phase = degree_four_factorization.source.source.reduced_hessian.source
    population = replace(phase.state.population, tail_exponent=0.0)
    nonnormalizable = replace(
        phase,
        state=replace(phase.state, population=population),
    )

    with pytest.raises(ValueError, match="normalizable"):
        evaluate_chapter6_marginal_smoothing_diagnostic(
            _replace_factorization_phase(
                degree_four_factorization,
                nonnormalizable,
            )
        )


def _closed_checker_row(maximum_degree, pointwise_nonnegative=False):
    molecular_density = 2.0
    angular_excluded_scale = 0.7
    persistence_length = 10.0
    second_length_moment = 9.0
    density_cap = 3.0
    ordered = chapter6_ordered_marginal_tail_bound(
        maximum_degree,
        molecular_density,
        angular_excluded_scale,
        second_length_moment,
        density_cap,
    )
    isotropic = chapter6_isotropic_wlc_tail_bound(
        maximum_degree,
        molecular_density,
        angular_excluded_scale,
        persistence_length,
    )
    margin = 0.5
    exact_ratio = ordered.exact_spectrum_tail_bound / margin
    inverse_cube_ratio = ordered.inverse_cube_tail_bound / margin
    return smoothing_checker.Chapter6MarginalSmoothingRow(
        maximum_degree=maximum_degree,
        molecular_density=molecular_density,
        angular_excluded_scale=angular_excluded_scale,
        persistence_length=persistence_length,
        second_length_moment=second_length_moment,
        minimum_marginal_density=(-0.1 if not pointwise_nonnegative else 0.1),
        observed_density_cap=density_cap,
        second_moment_reconstruction_error=1e-13,
        normalization_error=2e-14,
        exact_spectrum_tail_bound=ordered.exact_spectrum_tail_bound,
        inverse_cube_tail_bound=ordered.inverse_cube_tail_bound,
        isotropic_inverse_cube_tail_bound=(
            isotropic.inverse_cube_tail_bound
        ),
        finite_physical_margin=margin,
        exact_bound_to_margin=exact_ratio,
        inverse_cube_bound_to_margin=inverse_cube_ratio,
        pointwise_nonnegative=pointwise_nonnegative,
        finite_tail_submargin=inverse_cube_ratio < 1.0,
        phase_closed=True,
        factorization_closed=True,
        marginal_closed=True,
        ordered_tail_closed=True,
        isotropic_tail_closed=True,
        finite_source_only=True,
        source_continuum_certified=False,
        marginal_cap_continuum_certified=False,
        low_block_continuum_certified=False,
        quotient_continuum_certified=False,
        continuum_coercive=False,
        status="closed",
    )


def test_marginal_smoothing_checker_uses_smoke_and_full_schedules(capsys):
    calls = []

    def evaluator(config, initial_field):
        calls.append((config.maximum_degree, initial_field))
        row = _closed_checker_row(config.maximum_degree)
        return row, np.zeros(config.maximum_degree // 2)

    assert smoothing_checker.main(
        ["--mode", "smoke"],
        row_evaluator=evaluator,
    ) == 0
    assert [degree for degree, _ in calls] == [4]
    smoke_output = capsys.readouterr().out
    assert "complete_refinement=SKIPPED/NOT RUN" in smoke_output
    assert "continuum_coercivity=OPEN/" in smoke_output

    calls.clear()
    assert smoothing_checker.main(
        ["--mode", "full"],
        row_evaluator=evaluator,
    ) == 0
    assert [degree for degree, _ in calls] == [4, 8, 12]
    assert calls[0][1] is None
    assert calls[1][1].shape == (4,)
    assert calls[2][1].shape == (6,)


def test_marginal_smoothing_checker_allows_finite_negative_ringing():
    row = _closed_checker_row(4, pointwise_nonnegative=False)

    assert smoothing_checker._failed_gate(
        row,
        expected_maximum_degree=4,
    ) is None


@pytest.mark.parametrize(
    ("changes", "expected_gate"),
    [
        ({"observed_density_cap": np.nan}, "row_finite"),
        ({"maximum_degree": 6}, "degree"),
        ({"phase_closed": False}, "phase_closed"),
        ({"factorization_closed": False}, "factorization_closed"),
        ({"marginal_closed": False}, "marginal_reconstruction"),
        ({"exact_spectrum_tail_bound": 9.0}, "ordered_tail_formula"),
        ({"inverse_cube_tail_bound": 9.0}, "ordered_tail_formula"),
        ({"isotropic_inverse_cube_tail_bound": 9.0}, "isotropic_tail_formula"),
        ({"exact_bound_to_margin": 9.0}, "ratio_identity"),
        ({"inverse_cube_bound_to_margin": 9.0}, "ratio_identity"),
        ({"finite_tail_submargin": False}, "ratio_identity"),
        ({"finite_source_only": False}, "finite_source_boundary"),
        ({"source_continuum_certified": True}, "finite_source_boundary"),
        ({"marginal_cap_continuum_certified": True}, "finite_source_boundary"),
        ({"low_block_continuum_certified": True}, "finite_source_boundary"),
        ({"quotient_continuum_certified": True}, "finite_source_boundary"),
        ({"continuum_coercive": True}, "finite_source_boundary"),
    ],
)
def test_marginal_smoothing_checker_fails_closed_by_gate(
    changes,
    expected_gate,
):
    row = replace(_closed_checker_row(4), **changes)

    assert smoothing_checker._failed_gate(
        row,
        expected_maximum_degree=4,
    ) == expected_gate


def test_marginal_smoothing_checker_reports_first_failed_gate(capsys):
    def evaluator(config, initial_field):
        return (
            replace(_closed_checker_row(config.maximum_degree), phase_closed=False),
            np.zeros(config.maximum_degree // 2),
        )

    assert smoothing_checker.main(
        ["--mode", "smoke"],
        row_evaluator=evaluator,
    ) == 1
    output = capsys.readouterr().out
    assert "first_failed_gate=phase_closed" in output
    assert "check=failed" in output
