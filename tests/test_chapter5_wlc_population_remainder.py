from dataclasses import FrozenInstanceError, fields, replace
from decimal import Decimal, localcontext
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import check_chapter5_wlc_population_remainder as remainder_checker
from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_propagator,
    even_legendre_wlc_basis,
)
from chromonic.chapter5_wlc_infinite import (
    evaluate_chapter5_wlc_spectral_population,
    spectral_geometric_divided_difference,
    spectral_geometric_moments,
)
from chromonic.chapter5_wlc_population_remainder import (
    Chapter5WLCPopulationRemainder,
    chapter5_wlc_population_kernel_r01,
    chapter5_wlc_population_kernel_r11,
    evaluate_chapter5_wlc_population_kernel_effective_powers,
    evaluate_chapter5_wlc_population_remainder,
)
from chromonic.chapter5_wlc_infinite_rigid import (
    CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
)


def _checker_refinement(
    *,
    schedule=CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
    root_converged=True,
    tails_normalizable=True,
    physical_crossings=True,
    modal_cutoff_converged=True,
    source_status="wlc_infinite_rigid_refinement_converged",
):
    points = []
    propagators = []
    for persistence_length, degrees in schedule:
        for maximum_degree in degrees:
            propagator = object()
            propagators.append(propagator)
            phase = SimpleNamespace(
                lambda_effective=2.0 + 0.01 * persistence_length,
                state=SimpleNamespace(
                    propagator=propagator,
                    spectral_population=object(),
                ),
            )
            root = SimpleNamespace(
                converged=root_converged,
                transition_direction=(
                    "isotropic_to_nematic"
                    if physical_crossings
                    else "nematic_to_isotropic"
                ),
                result=SimpleNamespace(
                    tails_normalizable=tails_normalizable,
                    nematic=SimpleNamespace(result=phase),
                ),
            )
            points.append(
                SimpleNamespace(
                    persistence_length=persistence_length,
                    maximum_degree=maximum_degree,
                    root=root,
                )
            )
    refinement = SimpleNamespace(
        schedule=schedule,
        points=tuple(points),
        modal_errors=np.array([1.0e-4, 2.0e-4]),
        modal_tolerance=5.0e-4,
        finite_roots_converged=root_converged,
        tails_normalizable=tails_normalizable,
        physical_crossings=physical_crossings,
        modal_cutoff_converged=modal_cutoff_converged,
        status=source_status,
    )
    return refinement, propagators


def _checker_diagnostics(propagators, *, near_degenerate=False):
    final = {
        propagators[2 * index + 1]: (
            0.2 / (index + 1.0),
            0.5 / (1.0 + 2.0 * index / 3.0),
        )
        for index in range(len(propagators) // 2)
    }

    def evaluate(propagator, spectral_population, lambda_effective):
        del spectral_population, lambda_effective
        tau, spacing = final[propagator]
        return SimpleNamespace(
            tail_gap=tau,
            top_two_even_spacing=spacing,
            remainder_norm=0.0125 * tau,
            triangle_bound=0.015 * tau,
            triangle_allowance=1.0e-12,
            near_degenerate_excited_subspace=near_degenerate,
            status="near_degenerate" if near_degenerate else "closed",
        )

    return evaluate


def _checker_conditional_law():
    return SimpleNamespace(
        r01_amplitude=0.46,
        r11_amplitude=0.21,
        r01_power=-0.3,
        r11_power=-0.6,
        claim_label="conditional_scalar_kernel_law",
    )


def _decimal_population_kernels(tail_gap, top_two_even_spacing):
    with localcontext() as context:
        context.prec = 100
        one = Decimal(1)
        tau = Decimal(str(tail_gap))
        spacing = Decimal(str(top_two_even_spacing))
        one_minus_tail = one - (-tau).exp()
        one_minus_spacing = one - (-spacing).exp()
        one_minus_combined = one - (-(tau + spacing)).exp()
        r01 = (
            one_minus_tail
            * one_minus_spacing
            / (spacing * one_minus_combined)
        )
        r11 = (
            (-spacing).exp()
            * (one_minus_tail / one_minus_combined) ** 2
        )
    return float(r01), float(r11)


def _decimal_endpoint_kernel_powers(
    left_persistence_length,
    right_persistence_length,
    left_tail_gap,
    right_tail_gap,
    left_top_two_even_spacing,
    right_top_two_even_spacing,
):
    with localcontext() as context:
        context.prec = 100

        def decimal(value):
            return Decimal.from_float(float(value))

        left_persistence = decimal(left_persistence_length)
        right_persistence = decimal(right_persistence_length)
        one = Decimal(1)

        def kernels(tail_gap, spacing):
            tau = decimal(tail_gap)
            gap = decimal(spacing)
            one_minus_tail = one - (-tau).exp()
            one_minus_spacing = one - (-gap).exp()
            one_minus_combined = one - (-(tau + gap)).exp()
            r01 = (
                one_minus_tail
                * one_minus_spacing
                / (gap * one_minus_combined)
            )
            r11 = (
                (-gap).exp()
                * (one_minus_tail / one_minus_combined) ** 2
            )
            return r01, r11

        left_r01, left_r11 = kernels(
            left_tail_gap,
            left_top_two_even_spacing,
        )
        right_r01, right_r11 = kernels(
            right_tail_gap,
            right_top_two_even_spacing,
        )
        persistence_span = (right_persistence / left_persistence).ln()
        r01_change = (right_r01 / left_r01).ln()
        r11_change = (right_r11 / left_r11).ln()
    return float(r01_change / persistence_span), float(
        r11_change / persistence_span
    )


@pytest.mark.parametrize(
    ("tail_gap", "top_two_even_spacing"),
    [
        (1.0e-16, 3.0e-17),
        (2.0e-24, 7.0e-25),
        (2.0e-30, 3.0e-30),
        (1.0e-8, 2.0e-12),
        (0.7, 0.2),
        (700.0, 700.0),
    ],
)
def test_m1_population_kernels_match_independent_high_precision_oracle(
    tail_gap,
    top_two_even_spacing,
):
    expected_r01, expected_r11 = _decimal_population_kernels(
        tail_gap,
        top_two_even_spacing,
    )

    assert chapter5_wlc_population_kernel_r01(
        tail_gap,
        top_two_even_spacing,
    ) == pytest.approx(expected_r01, rel=2e-15, abs=0.0)
    assert chapter5_wlc_population_kernel_r11(
        tail_gap,
        top_two_even_spacing,
    ) == pytest.approx(expected_r11, rel=2e-15, abs=0.0)


def test_m1_population_kernels_resolve_joint_small_control_limit():
    tail_gap = 2.0e-30
    top_two_even_spacing = 3.0e-30

    assert 1.0 - np.exp(-tail_gap) == 0.0
    assert 1.0 - np.exp(-top_two_even_spacing) == 0.0
    assert chapter5_wlc_population_kernel_r01(
        tail_gap,
        top_two_even_spacing,
    ) == pytest.approx(2.0 / 5.0, rel=2e-15)
    assert chapter5_wlc_population_kernel_r11(
        tail_gap,
        top_two_even_spacing,
    ) == pytest.approx(4.0 / 25.0, rel=2e-15)


@pytest.mark.parametrize("invalid", [True, "1", 1.0 + 0.0j, [1.0]])
@pytest.mark.parametrize(
    "kernel",
    [chapter5_wlc_population_kernel_r01, chapter5_wlc_population_kernel_r11],
)
def test_m1_population_kernels_reject_nonreal_scalar_controls(kernel, invalid):
    with pytest.raises(TypeError, match="real scalar"):
        kernel(invalid, 0.2)
    with pytest.raises(TypeError, match="real scalar"):
        kernel(0.1, invalid)


@pytest.mark.parametrize("invalid", [0.0, -1.0, np.inf, -np.inf, np.nan])
@pytest.mark.parametrize(
    "kernel",
    [chapter5_wlc_population_kernel_r01, chapter5_wlc_population_kernel_r11],
)
def test_m1_population_kernels_reject_nonpositive_or_nonfinite_controls(
    kernel,
    invalid,
):
    with pytest.raises(ValueError, match="finite and positive"):
        kernel(invalid, 0.2)
    with pytest.raises(ValueError, match="finite and positive"):
        kernel(0.1, invalid)


def test_effective_kernel_powers_are_log_slopes_from_actual_endpoint_controls():
    controls = {
        "left_persistence_length": 100.0,
        "right_persistence_length": 10000.0,
        "left_tail_gap": 0.2,
        "right_tail_gap": 0.03,
        "left_top_two_even_spacing": 0.5,
        "right_top_two_even_spacing": 0.18,
    }
    result = evaluate_chapter5_wlc_population_kernel_effective_powers(**controls)
    left_r01, left_r11 = _decimal_population_kernels(0.2, 0.5)
    right_r01, right_r11 = _decimal_population_kernels(0.03, 0.18)
    persistence_log_span = np.log(10000.0 / 100.0)

    assert result.left_r01 == pytest.approx(left_r01, rel=2e-15)
    assert result.right_r01 == pytest.approx(right_r01, rel=2e-15)
    assert result.left_r11 == pytest.approx(left_r11, rel=2e-15)
    assert result.right_r11 == pytest.approx(right_r11, rel=2e-15)
    assert result.tail_gap_power == pytest.approx(
        np.log(0.03 / 0.2) / persistence_log_span,
        rel=2e-15,
    )
    assert result.top_two_even_spacing_power == pytest.approx(
        np.log(0.18 / 0.5) / persistence_log_span,
        rel=2e-15,
    )
    assert result.r01_power == pytest.approx(
        np.log(right_r01 / left_r01) / persistence_log_span,
        rel=2e-15,
    )
    assert result.r11_power == pytest.approx(
        np.log(right_r11 / left_r11) / persistence_log_span,
        rel=2e-15,
    )
    assert result.evidence_label == "numerical_evidence_from_actual_endpoints"


@pytest.mark.parametrize(
    "control_name",
    [
        "left_persistence_length",
        "right_persistence_length",
        "left_tail_gap",
        "right_tail_gap",
        "left_top_two_even_spacing",
        "right_top_two_even_spacing",
    ],
)
@pytest.mark.parametrize(
    ("invalid", "error", "message"),
    [
        (True, TypeError, "real scalar"),
        ("1", TypeError, "real scalar"),
        (0.0, ValueError, "finite and positive"),
        (-1.0, ValueError, "finite and positive"),
        (np.inf, ValueError, "finite and positive"),
        (np.nan, ValueError, "finite and positive"),
    ],
)
def test_effective_kernel_powers_validate_every_endpoint_control(
    control_name,
    invalid,
    error,
    message,
):
    controls = {
        "left_persistence_length": 100.0,
        "right_persistence_length": 10000.0,
        "left_tail_gap": 0.2,
        "right_tail_gap": 0.03,
        "left_top_two_even_spacing": 0.5,
        "right_top_two_even_spacing": 0.18,
    }
    controls[control_name] = invalid

    with pytest.raises(error, match=message):
        evaluate_chapter5_wlc_population_kernel_effective_powers(**controls)


def test_effective_kernel_powers_require_increasing_persistence_endpoints():
    with pytest.raises(ValueError, match="strictly increasing"):
        evaluate_chapter5_wlc_population_kernel_effective_powers(
            left_persistence_length=100.0,
            right_persistence_length=100.0,
            left_tail_gap=0.2,
            right_tail_gap=0.03,
            left_top_two_even_spacing=0.5,
            right_top_two_even_spacing=0.18,
        )


def test_effective_kernel_powers_resolve_adjacent_huge_persistence_endpoints():
    left_persistence = 1.0e308
    right_persistence = np.nextafter(left_persistence, np.inf)

    with np.errstate(all="raise"):
        result = evaluate_chapter5_wlc_population_kernel_effective_powers(
            left_persistence_length=left_persistence,
            right_persistence_length=right_persistence,
            left_tail_gap=0.2,
            right_tail_gap=0.2,
            left_top_two_even_spacing=0.5,
            right_top_two_even_spacing=0.5,
        )

    assert result.tail_gap_power == 0.0
    assert result.top_two_even_spacing_power == 0.0
    assert result.r01_power == 0.0
    assert result.r11_power == 0.0


def test_effective_kernel_powers_use_stable_near_endpoint_log_slopes():
    left_persistence = 1.0e308
    right_persistence = np.nextafter(left_persistence, np.inf)
    left_tail_gap = 1.0
    right_tail_gap = np.nextafter(left_tail_gap, np.inf)
    expected_tail_power = np.log1p(
        (right_tail_gap - left_tail_gap) / left_tail_gap
    ) / np.log1p(
        (right_persistence - left_persistence) / left_persistence
    )
    expected_r01_power, expected_r11_power = _decimal_endpoint_kernel_powers(
        left_persistence,
        right_persistence,
        left_tail_gap,
        right_tail_gap,
        0.5,
        0.5,
    )

    result = evaluate_chapter5_wlc_population_kernel_effective_powers(
        left_persistence_length=left_persistence,
        right_persistence_length=right_persistence,
        left_tail_gap=left_tail_gap,
        right_tail_gap=right_tail_gap,
        left_top_two_even_spacing=0.5,
        right_top_two_even_spacing=0.5,
    )

    assert result.tail_gap_power == pytest.approx(expected_tail_power, rel=2e-15)
    assert expected_r01_power == pytest.approx(0.3279311517, rel=1e-10)
    assert expected_r11_power == pytest.approx(0.6558623034, rel=1e-10)
    assert result.r01_power == pytest.approx(expected_r01_power, rel=2e-14)
    assert result.r11_power == pytest.approx(expected_r11_power, rel=2e-14)


def test_effective_kernel_powers_preserve_opposed_tau_and_spacing_deltas():
    left_persistence = 1.0e308
    right_persistence = np.nextafter(left_persistence, np.inf)
    left_tail_gap = 1.0
    right_tail_gap = np.nextafter(left_tail_gap, np.inf)
    left_spacing = 0.5
    right_spacing = np.nextafter(left_spacing, 0.0)
    expected_r01_power, expected_r11_power = _decimal_endpoint_kernel_powers(
        left_persistence,
        right_persistence,
        left_tail_gap,
        right_tail_gap,
        left_spacing,
        right_spacing,
    )

    result = evaluate_chapter5_wlc_population_kernel_effective_powers(
        left_persistence_length=left_persistence,
        right_persistence_length=right_persistence,
        left_tail_gap=left_tail_gap,
        right_tail_gap=right_tail_gap,
        left_top_two_even_spacing=left_spacing,
        right_top_two_even_spacing=right_spacing,
    )

    assert result.r01_power == pytest.approx(expected_r01_power, rel=2e-14)
    assert result.r11_power == pytest.approx(expected_r11_power, rel=2e-14)


def test_effective_kernel_powers_handle_huge_finite_persistence_ratio():
    result = evaluate_chapter5_wlc_population_kernel_effective_powers(
        left_persistence_length=np.nextafter(0.0, 1.0),
        right_persistence_length=np.finfo(float).max,
        left_tail_gap=0.2,
        right_tail_gap=0.2,
        left_top_two_even_spacing=0.5,
        right_top_two_even_spacing=0.5,
    )

    assert result.tail_gap_power == 0.0
    assert result.top_two_even_spacing_power == 0.0
    assert result.r01_power == 0.0
    assert result.r11_power == 0.0


@pytest.fixture(scope="module")
def real_population_case():
    basis = even_legendre_wlc_basis(12, 96)
    propagator = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=np.array([1.0]),
        field_coefficients=np.array([-1.0, 0.08, -0.015, 0.003, 0.0, 0.0]),
        persistence_length=8.0,
    )
    population = evaluate_chapter5_wlc_spectral_population(
        propagator=propagator,
        lambda_effective=1.8,
        beta=1.0,
        stacking_energy=0.4,
    )
    return propagator, population


def _independent_blocks(propagator, population, lambda_effective):
    eigenvalues = propagator.eigenvalues
    eigenvectors = propagator.eigenvectors
    projections = eigenvectors[0, :]
    exponents = eigenvalues - lambda_effective
    _, masses, _ = spectral_geometric_moments(
        exponents,
        population.minimum_length,
    )
    divided = spectral_geometric_divided_difference(
        exponents,
        population.minimum_length,
    )
    transformed = np.array(
        [
            eigenvectors.T @ tensor @ eigenvectors
            for tensor in propagator.basis.gaunt_tensors
        ]
    )
    dominant = len(eigenvalues) - 1
    excited = np.arange(dominant)
    denominator = float(np.dot(projections**2, masses))

    dominant_coefficients = transformed[:, dominant, dominant]
    dominant_excited_cross = (
        2.0
        * projections[dominant]
        * np.einsum(
            "a,a,ka->k",
            projections[excited],
            divided[dominant, excited],
            transformed[:, dominant, excited],
            optimize=True,
        )
        / denominator
    )
    excited_diagonal = (
        np.einsum(
            "a,a,ka->k",
            projections[excited] ** 2,
            masses[excited],
            transformed[:, excited, excited] - dominant_coefficients[:, None],
            optimize=True,
        )
        / denominator
    )
    excited_excited_cross = np.zeros(len(propagator.basis.degrees))
    for left in excited:
        for right in excited:
            if left >= right:
                continue
            excited_excited_cross += (
                2.0
                * projections[left]
                * projections[right]
                * divided[left, right]
                * transformed[:, left, right]
                / denominator
            )
    return (
        dominant_coefficients,
        dominant_excited_cross,
        excited_diagonal,
        excited_excited_cross,
    )


def _independent_triangle_bound(propagator, population, lambda_effective):
    eigenvalues = propagator.eigenvalues
    eigenvectors = propagator.eigenvectors
    projections = eigenvectors[0, :]
    exponents = eigenvalues - lambda_effective
    _, masses, _ = spectral_geometric_moments(
        exponents,
        population.minimum_length,
    )
    divided = spectral_geometric_divided_difference(
        exponents,
        population.minimum_length,
    )
    transformed = np.array(
        [
            eigenvectors.T @ tensor @ eigenvectors
            for tensor in propagator.basis.gaunt_tensors
        ]
    )
    dominant = len(eigenvalues) - 1
    excited = np.arange(dominant)
    denominator = float(np.dot(projections**2, masses))

    dominant_excited = 2.0 * abs(projections[dominant]) * np.sum(
        np.abs(projections[excited] * divided[dominant, excited])
        * np.linalg.norm(transformed[:, dominant, excited], axis=0)
    )
    excited_diagonal = np.sum(
        projections[excited] ** 2
        * masses[excited]
        * np.linalg.norm(
            transformed[:, excited, excited]
            - transformed[:, dominant, dominant, None],
            axis=0,
        )
    )
    excited_excited = 0.0
    for left in excited:
        for right in range(left + 1, dominant):
            excited_excited += (
                2.0
                * abs(
                    projections[left]
                    * projections[right]
                    * divided[left, right]
                )
                * np.linalg.norm(transformed[:, left, right])
            )
    return float(
        (dominant_excited + excited_diagonal + excited_excited) / denominator
    )


def _coefficient_budget(
    propagator,
    population_coefficients,
    reconstructed,
    dominant,
):
    eps = np.finfo(float).eps
    state_count = len(propagator.eigenvalues)
    mode_count = len(propagator.basis.degrees)
    return float(
        256.0
        * eps
        * max(1, mode_count * state_count**2)
        * max(
            1.0,
            np.linalg.norm(population_coefficients),
            np.linalg.norm(reconstructed),
            np.linalg.norm(dominant),
        )
    )


def _triangle_allowance(
    propagator,
    population_coefficients,
    dominant,
    triangle_bound,
):
    eps = np.finfo(float).eps
    state_count = len(propagator.eigenvalues)
    mode_count = len(propagator.basis.degrees)
    return float(
        256.0
        * eps
        * max(1, mode_count * state_count**2)
        * max(
            1.0,
            np.linalg.norm(population_coefficients),
            np.linalg.norm(dominant),
            triangle_bound,
        )
    )


def _large_triangle_allowance_case(propagator):
    exponents = propagator.eigenvalues - 1.8
    _, masses, _ = spectral_geometric_moments(exponents, 1)
    projections = propagator.eigenvectors[0, :]
    diagonal_weights = projections[:-1] ** 2 * masses[:-1]
    left, right = np.argsort(diagonal_weights)[-2:]
    transformed_mode = np.zeros_like(propagator.generator)
    transformed_mode[left, left] = 1.0e3
    transformed_mode[right, right] = (
        -diagonal_weights[left]
        * transformed_mode[left, left]
        / diagonal_weights[right]
    )
    gaunt_tensors = propagator.basis.gaunt_tensors.copy()
    gaunt_tensors[1] = (
        propagator.eigenvectors
        @ transformed_mode
        @ propagator.eigenvectors.T
    )
    synthetic = replace(
        propagator,
        basis=replace(propagator.basis, gaunt_tensors=gaunt_tensors),
    )
    population = evaluate_chapter5_wlc_spectral_population(
        synthetic,
        lambda_effective=1.8,
        beta=1.0,
        stacking_energy=0.4,
    )
    return synthetic, population


def _assert_returned_diagnostics_are_finite(result):
    for field in fields(Chapter5WLCPopulationRemainder):
        value = getattr(result, field.name)
        if isinstance(value, np.ndarray):
            assert np.all(np.isfinite(value)), field.name
        elif isinstance(value, (float, np.floating)):
            assert np.isfinite(value), field.name


def test_exact_blocks_reconstruct_every_retained_population_mode(
    real_population_case,
):
    propagator, population = real_population_case
    result = evaluate_chapter5_wlc_population_remainder(
        propagator,
        population,
        lambda_effective=1.8,
    )
    expected = _independent_blocks(propagator, population, 1.8)

    assert isinstance(result, Chapter5WLCPopulationRemainder)
    assert np.allclose(result.dominant_coefficients, expected[0], rtol=0.0, atol=2e-15)
    assert np.allclose(result.dominant_excited_cross, expected[1], rtol=0.0, atol=2e-15)
    assert np.allclose(result.excited_diagonal, expected[2], rtol=0.0, atol=2e-15)
    assert np.allclose(result.excited_excited_cross, expected[3], rtol=0.0, atol=2e-15)
    assert np.linalg.norm(result.dominant_excited_cross) > 0.0
    assert np.linalg.norm(result.excited_diagonal) > 0.0
    assert np.linalg.norm(result.excited_excited_cross) > 0.0
    assert np.allclose(
        result.remainder_coefficients,
        expected[1] + expected[2] + expected[3],
        rtol=2e-14,
        atol=2e-15,
    )
    assert np.allclose(
        result.reconstructed_coefficients,
        population.total_segment_odf_coefficients,
        rtol=2e-13,
        atol=2e-14,
    )
    assert np.array_equal(
        result.population_coefficients,
        population.total_segment_odf_coefficients,
    )
    assert result.max_abs_reconstruction_defect < 2e-13
    assert result.status == "closed"
    _assert_returned_diagnostics_are_finite(result)


def test_euclidean_remainder_and_absolute_weight_triangle_bound_close(
    real_population_case,
):
    propagator, population = real_population_case
    result = evaluate_chapter5_wlc_population_remainder(
        propagator,
        population,
        lambda_effective=1.8,
    )
    expected_triangle_bound = _independent_triangle_bound(
        propagator,
        population,
        1.8,
    )
    signed_block_norm_sum = sum(
        np.linalg.norm(block)
        for block in (
            result.dominant_excited_cross,
            result.excited_diagonal,
            result.excited_excited_cross,
        )
    )

    assert result.remainder_norm == np.linalg.norm(result.remainder_coefficients)
    assert result.triangle_bound == pytest.approx(
        expected_triangle_bound,
        rel=2e-15,
        abs=0.0,
    )
    assert result.triangle_bound > signed_block_norm_sum
    assert result.remainder_norm <= (
        result.triangle_bound + result.triangle_allowance
    )


def test_binary64_closure_budgets_use_the_three_exact_independent_scales(
    real_population_case,
):
    propagator, population = real_population_case
    result = evaluate_chapter5_wlc_population_remainder(
        propagator,
        population,
        lambda_effective=1.8,
    )
    eps = np.finfo(float).eps
    state_count = len(propagator.eigenvalues)
    mode_count = len(propagator.basis.degrees)
    t0_norm = np.linalg.norm(propagator.basis.gaunt_tensors[0], ord=2)
    expected_t0_budget = (
        256.0
        * eps
        * max(1, state_count**3)
        * max(1.0, t0_norm)
    )
    expected_coefficient_budget = _coefficient_budget(
        propagator,
        result.population_coefficients,
        result.reconstructed_coefficients,
        result.dominant_coefficients,
    )
    expected_triangle_allowance = (
        256.0
        * eps
        * max(1, mode_count * state_count**2)
        * max(
            1.0,
            np.linalg.norm(result.population_coefficients),
            np.linalg.norm(result.dominant_coefficients),
            result.triangle_bound,
        )
    )

    assert result.t0_budget == expected_t0_budget
    assert result.coefficient_budget == expected_coefficient_budget
    assert result.triangle_allowance == expected_triangle_allowance
    assert result.reconstruction_defect_norm == np.linalg.norm(
        result.reconstruction_defects
    )
    assert result.t0_identity_defect <= result.t0_budget
    assert result.p0_coefficient_defect <= result.coefficient_budget
    assert result.reconstruction_defect_norm <= result.coefficient_budget


def test_p0_identity_and_analytic_block_cancellation_are_reported(
    real_population_case,
):
    propagator, population = real_population_case
    result = evaluate_chapter5_wlc_population_remainder(
        propagator,
        population,
        lambda_effective=1.8,
    )

    assert result.t0_identity_defect < 2e-13
    assert result.p0_coefficient_defect < 2e-13
    assert result.reconstructed_p0_defect < 2e-13
    assert abs(result.dominant_coefficients[0] - 1.0) < 2e-13
    assert abs(result.dominant_excited_cross[0]) < 2e-13
    assert abs(result.excited_diagonal[0]) < 2e-13
    assert abs(result.excited_excited_cross[0]) < 2e-13
    assert result.reconstruction_defects[0] == pytest.approx(
        result.reconstructed_coefficients[0]
        - population.total_segment_odf_coefficients[0],
        abs=1e-30,
    )


def test_t0_defect_uses_only_t0_budget_even_when_triangle_bound_is_large(
    real_population_case,
):
    propagator, population = real_population_case
    gaunt_tensors = propagator.basis.gaunt_tensors.copy()
    gaunt_tensors[0, 0, 0] += 1.0e-8
    gaunt_tensors[1] *= 1.0e12
    perturbed = replace(
        propagator,
        basis=replace(propagator.basis, gaunt_tensors=gaunt_tensors),
    )
    triangle_bound = _independent_triangle_bound(perturbed, population, 1.8)
    t0_defect = np.linalg.norm(
        gaunt_tensors[0] - np.eye(len(gaunt_tensors[0])),
        ord=2,
    )

    assert triangle_bound > 1.0e6 * t0_defect
    with pytest.raises(ValueError, match="T0.*T0_budget"):
        evaluate_chapter5_wlc_population_remainder(
            perturbed,
            population,
            lambda_effective=1.8,
        )


def test_p0_defect_rejects_triangle_allowance_budget_mutant(real_population_case):
    propagator, _ = real_population_case
    propagator, population = _large_triangle_allowance_case(propagator)
    baseline = evaluate_chapter5_wlc_population_remainder(
        propagator,
        population,
        lambda_effective=1.8,
    )
    coefficients = population.total_segment_odf_coefficients.copy()
    injected = np.sqrt(
        baseline.coefficient_budget * baseline.triangle_allowance
    )
    coefficients[0] += injected
    perturbed_population = replace(
        population,
        total_segment_odf_coefficients=coefficients,
    )
    expected_budget = _coefficient_budget(
        propagator,
        coefficients,
        baseline.reconstructed_coefficients,
        baseline.dominant_coefficients,
    )
    expected_triangle_allowance = _triangle_allowance(
        propagator,
        coefficients,
        baseline.dominant_coefficients,
        baseline.triangle_bound,
    )
    defect = abs(coefficients[0] - 1.0)

    assert expected_triangle_allowance > defect > expected_budget
    with pytest.raises(ValueError, match="P0.*coefficient_budget"):
        evaluate_chapter5_wlc_population_remainder(
            propagator,
            perturbed_population,
            lambda_effective=1.8,
        )


def test_reconstruction_rejects_triangle_allowance_budget_mutant(
    real_population_case,
):
    propagator, _ = real_population_case
    propagator, population = _large_triangle_allowance_case(propagator)
    baseline = evaluate_chapter5_wlc_population_remainder(
        propagator,
        population,
        lambda_effective=1.8,
    )
    coefficients = population.total_segment_odf_coefficients.copy()
    injected = np.sqrt(
        baseline.coefficient_budget * baseline.triangle_allowance
    )
    coefficients[2] += injected
    perturbed_population = replace(
        population,
        total_segment_odf_coefficients=coefficients,
    )
    expected_budget = _coefficient_budget(
        propagator,
        coefficients,
        baseline.reconstructed_coefficients,
        baseline.dominant_coefficients,
    )
    expected_triangle_allowance = _triangle_allowance(
        propagator,
        coefficients,
        baseline.dominant_coefficients,
        baseline.triangle_bound,
    )
    defect = np.linalg.norm(
        coefficients - baseline.reconstructed_coefficients
    )

    assert expected_triangle_allowance > defect > expected_budget
    with pytest.raises(ValueError, match="reconstruction.*coefficient_budget"):
        evaluate_chapter5_wlc_population_remainder(
            propagator,
            perturbed_population,
            lambda_effective=1.8,
        )


def test_gap_and_source_dimensions_use_the_actual_eigh_ordering(
    real_population_case,
):
    propagator, population = real_population_case
    result = evaluate_chapter5_wlc_population_remainder(
        propagator,
        population,
        lambda_effective=1.8,
    )
    excited_spacings = np.diff(propagator.eigenvalues[:-1])

    assert result.dominant_index == len(propagator.eigenvalues) - 1
    assert result.source_state_count == len(propagator.eigenvalues)
    assert result.source_mode_count == len(propagator.basis.degrees)
    assert result.tail_gap == pytest.approx(1.8 - propagator.eigenvalues[-1], rel=2e-15)
    assert result.top_two_even_spacing == pytest.approx(
        propagator.eigenvalues[-1] - propagator.eigenvalues[-2], rel=2e-15
    )
    assert result.minimum_excited_spacing == pytest.approx(
        np.min(excited_spacings), rel=2e-15
    )
    assert result.dominant_projection == pytest.approx(
        propagator.eigenvectors[0, -1], rel=2e-15
    )
    assert result.dominant_gap_tolerance == (
        64.0
        * np.finfo(float).eps
        * max(
            1.0,
            abs(propagator.eigenvalues[-1]),
            abs(propagator.eigenvalues[-2]),
        )
    )
    minimum_index = int(np.argmin(excited_spacings))
    assert result.minimum_excited_spacing_tolerance == (
        64.0
        * np.finfo(float).eps
        * max(
            1.0,
            abs(propagator.eigenvalues[minimum_index + 1]),
            abs(propagator.eigenvalues[minimum_index]),
        )
    )
    excited_tolerances = np.array(
        [
            64.0
            * np.finfo(float).eps
            * max(
                1.0,
                abs(propagator.eigenvalues[index]),
                abs(propagator.eigenvalues[index + 1]),
            )
            for index in range(len(excited_spacings))
        ]
    )
    assert result.minimum_excited_scaled_gap_ratio == pytest.approx(
        np.min(excited_spacings / excited_tolerances),
        rel=2e-15,
    )
    assert not result.near_degenerate_excited_subspace


@pytest.mark.parametrize(
    "flipped_state",
    range(7),
    ids=lambda state: f"state-{state}",
)
def test_exact_decomposition_is_invariant_under_each_single_column_sign_flip(
    real_population_case,
    flipped_state,
):
    propagator, population = real_population_case
    baseline = evaluate_chapter5_wlc_population_remainder(
        propagator,
        population,
        lambda_effective=1.8,
    )
    signs = np.ones(len(propagator.eigenvalues))
    signs[flipped_state] = -1.0
    flipped_propagator = replace(
        propagator,
        eigenvectors=propagator.eigenvectors * signs,
    )
    flipped_population = evaluate_chapter5_wlc_spectral_population(
        flipped_propagator,
        lambda_effective=1.8,
        beta=1.0,
        stacking_energy=0.4,
    )
    flipped = evaluate_chapter5_wlc_population_remainder(
        flipped_propagator,
        flipped_population,
        lambda_effective=1.8,
    )

    vector_fields = (
        "dominant_coefficients",
        "dominant_excited_cross",
        "excited_diagonal",
        "excited_excited_cross",
        "remainder_coefficients",
        "reconstructed_coefficients",
        "population_coefficients",
        "reconstruction_defects",
    )
    for field in vector_fields:
        assert np.allclose(
            getattr(flipped, field),
            getattr(baseline, field),
            rtol=0.0,
            atol=2e-15,
        )

    exact_invariant_fields = (
        "source_state_count",
        "source_mode_count",
        "dominant_index",
        "tail_gap",
        "top_two_even_spacing",
            "dominant_gap_tolerance",
            "minimum_excited_spacing",
            "minimum_excited_spacing_tolerance",
            "minimum_excited_scaled_gap_ratio",
            "near_degenerate_excited_subspace",
        "remainder_norm",
        "triangle_bound",
        "t0_budget",
        "coefficient_budget",
        "triangle_allowance",
        "reconstruction_defect_norm",
        "t0_identity_defect",
        "status",
    )
    for field in exact_invariant_fields:
        assert getattr(flipped, field) == getattr(baseline, field)

    approximate_invariant_fields = (
        "max_abs_reconstruction_defect",
        "p0_coefficient_defect",
        "reconstructed_p0_defect",
    )
    for field in approximate_invariant_fields:
        assert getattr(flipped, field) == pytest.approx(
            getattr(baseline, field),
            rel=0.0,
            abs=2e-15,
        )

    dominant_sign = -1.0 if flipped_state == baseline.dominant_index else 1.0
    assert flipped.dominant_projection == pytest.approx(
        dominant_sign * baseline.dominant_projection,
        rel=0.0,
        abs=2e-15,
    )
    covered_fields = (
        set(vector_fields)
        | set(exact_invariant_fields)
        | set(approximate_invariant_fields)
        | {"dominant_projection"}
    )
    assert covered_fields == {
        field.name for field in fields(Chapter5WLCPopulationRemainder)
    }


def test_result_state_and_vector_payloads_are_immutable(real_population_case):
    propagator, population = real_population_case
    result = evaluate_chapter5_wlc_population_remainder(
        propagator,
        population,
        lambda_effective=1.8,
    )

    with pytest.raises(FrozenInstanceError):
        result.status = "changed"
    with pytest.raises(ValueError, match="read-only"):
        result.remainder_coefficients[0] = 1.0


@pytest.mark.parametrize(
    ("propagator_override", "population_override", "lambda_effective", "message"),
    [
        (None, "valid", 1.8, "propagator"),
        ("valid", None, 1.8, "spectral_population"),
        ("valid", "valid", "1.8", "lambda_effective"),
    ],
)
def test_decomposition_rejects_invalid_public_input_types(
    real_population_case,
    propagator_override,
    population_override,
    lambda_effective,
    message,
):
    propagator, population = real_population_case
    actual_propagator = propagator if propagator_override == "valid" else None
    actual_population = population if population_override == "valid" else None

    with pytest.raises(TypeError, match=message):
        evaluate_chapter5_wlc_population_remainder(
            actual_propagator,
            actual_population,
            lambda_effective=lambda_effective,
        )


def test_decomposition_rejects_a_nonnormalizable_exponent(real_population_case):
    propagator, population = real_population_case

    with pytest.raises(ValueError, match="normalizable"):
        evaluate_chapter5_wlc_population_remainder(
            propagator,
            population,
            lambda_effective=propagator.eigenvalues[-1],
        )


def test_finite_gaunt_inputs_that_overflow_transformed_blocks_fail_closed(
    real_population_case,
):
    propagator, population = real_population_case
    gaunt_tensors = np.full_like(
        propagator.basis.gaunt_tensors,
        np.finfo(float).max,
    )
    overflow_probe = replace(
        propagator,
        basis=replace(propagator.basis, gaunt_tensors=gaunt_tensors),
    )

    assert np.all(np.isfinite(overflow_probe.basis.gaunt_tensors))
    with pytest.raises(ValueError, match="derived.*finite"):
        evaluate_chapter5_wlc_population_remainder(
            overflow_probe,
            population,
            lambda_effective=1.8,
        )


def test_decomposition_rejects_an_unresolved_dominant_gap(real_population_case):
    propagator, population = real_population_case
    eigenvalues = propagator.eigenvalues.copy()
    eigenvalues[-2] = eigenvalues[-1]
    unresolved = replace(propagator, eigenvalues=eigenvalues)

    with pytest.raises(ValueError, match="dominant.*unresolved"):
        evaluate_chapter5_wlc_population_remainder(
            unresolved,
            population,
            lambda_effective=1.8,
        )


def test_dominant_gap_tolerance_is_scale_aware(real_population_case):
    propagator, population = real_population_case
    shift = -1.0e6
    eigenvalues = propagator.eigenvalues + shift
    top = float(eigenvalues[-1])
    tolerance = 64.0 * np.finfo(float).eps * max(1.0, abs(top))
    eigenvalues[-2] = top - 0.5 * tolerance
    unresolved = replace(propagator, eigenvalues=eigenvalues)

    assert eigenvalues[-1] - eigenvalues[-2] <= tolerance
    with pytest.raises(ValueError, match="dominant.*unresolved"):
        evaluate_chapter5_wlc_population_remainder(
            unresolved,
            population,
            lambda_effective=1.8 + shift,
        )


@pytest.mark.parametrize(
    ("tolerance_factor", "expected_warning", "expected_status"),
    [
        (0.75, True, "near_degenerate"),
        (1.25, False, "closed"),
    ],
)
def test_nonzero_excited_gap_warning_transitions_at_scale_aware_tolerance(
    real_population_case,
    tolerance_factor,
    expected_warning,
    expected_status,
):
    propagator, _ = real_population_case
    shift = -1.0e6
    eigenvalues = propagator.eigenvalues + shift
    tolerance = (
        64.0
        * np.finfo(float).eps
        * max(1.0, abs(eigenvalues[0]), abs(eigenvalues[1]))
    )
    eigenvalues[1] = eigenvalues[0] + tolerance_factor * tolerance
    shifted = replace(propagator, eigenvalues=eigenvalues)
    lambda_effective = 1.8 + shift
    population = evaluate_chapter5_wlc_spectral_population(
        shifted,
        lambda_effective=lambda_effective,
        beta=1.0,
        stacking_energy=0.4,
    )
    result = evaluate_chapter5_wlc_population_remainder(
        shifted,
        population,
        lambda_effective=lambda_effective,
    )

    assert result.minimum_excited_spacing > 0.0
    if expected_warning:
        assert result.minimum_excited_spacing <= (
            result.minimum_excited_spacing_tolerance
        )
    else:
        assert result.minimum_excited_spacing > (
            result.minimum_excited_spacing_tolerance
        )
    assert (result.minimum_excited_scaled_gap_ratio <= 1.0) is expected_warning
    assert result.near_degenerate_excited_subspace is expected_warning
    assert result.status == expected_status


def test_excited_gap_warning_reports_minimum_scale_normalized_gap(
    real_population_case,
):
    propagator, _ = real_population_case
    eigenvalues = np.array(
        [
            -1.0e16,
            -1.0e16 + 128.0,
            -100.0,
            -1.0,
            -1.0 + 1.0e-10,
            0.0,
            1.0,
        ]
    )
    scaled = replace(propagator, eigenvalues=eigenvalues)
    population = evaluate_chapter5_wlc_spectral_population(
        scaled,
        lambda_effective=1.8,
        beta=1.0,
        stacking_energy=0.4,
    )
    result = evaluate_chapter5_wlc_population_remainder(
        scaled,
        population,
        lambda_effective=1.8,
    )
    spacings = np.diff(eigenvalues[:-1])
    tolerances = np.array(
        [
            64.0
            * np.finfo(float).eps
            * max(1.0, abs(eigenvalues[index]), abs(eigenvalues[index + 1]))
            for index in range(len(spacings))
        ]
    )

    assert np.argmin(spacings) != np.argmin(spacings / tolerances)
    assert result.minimum_excited_spacing > (
        result.minimum_excited_spacing_tolerance
    )
    assert result.minimum_excited_scaled_gap_ratio == pytest.approx(
        np.min(spacings / tolerances),
        rel=2e-15,
    )
    assert result.minimum_excited_scaled_gap_ratio <= 1.0
    assert result.near_degenerate_excited_subspace
    assert result.status == "near_degenerate"


def test_near_degenerate_excited_split_is_basis_sensitive_but_total_is_preserved(
    real_population_case,
):
    propagator, _ = real_population_case
    shift = -1.0e6
    eigenvalues = propagator.eigenvalues + shift
    eigenvalues[1] = eigenvalues[0]
    degenerate = replace(propagator, eigenvalues=eigenvalues)
    lambda_effective = 1.8 + shift
    population = evaluate_chapter5_wlc_spectral_population(
        degenerate,
        lambda_effective=lambda_effective,
        beta=1.0,
        stacking_energy=0.4,
    )
    result = evaluate_chapter5_wlc_population_remainder(
        degenerate,
        population,
        lambda_effective=lambda_effective,
    )

    angle = 0.37
    rotation = np.eye(len(eigenvalues))
    rotation[:2, :2] = np.array(
        [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ]
    )
    rotated = replace(
        degenerate,
        eigenvectors=degenerate.eigenvectors @ rotation,
    )
    rotated_population = evaluate_chapter5_wlc_spectral_population(
        rotated,
        lambda_effective=lambda_effective,
        beta=1.0,
        stacking_energy=0.4,
    )
    rotated_result = evaluate_chapter5_wlc_population_remainder(
        rotated,
        rotated_population,
        lambda_effective=lambda_effective,
    )

    expected_tolerance = (
        64.0
        * np.finfo(float).eps
        * max(1.0, abs(eigenvalues[0]), abs(eigenvalues[1]))
    )
    assert result.minimum_excited_spacing == 0.0
    assert result.minimum_excited_spacing_tolerance == expected_tolerance
    assert result.near_degenerate_excited_subspace
    assert rotated_result.near_degenerate_excited_subspace
    assert result.status == "near_degenerate"
    assert rotated_result.status == "near_degenerate"
    _assert_returned_diagnostics_are_finite(result)
    _assert_returned_diagnostics_are_finite(rotated_result)
    assert result.reconstruction_defect_norm <= result.coefficient_budget
    assert rotated_result.reconstruction_defect_norm <= (
        rotated_result.coefficient_budget
    )
    assert np.allclose(
        result.reconstructed_coefficients,
        rotated_result.reconstructed_coefficients,
        rtol=0.0,
        atol=max(result.coefficient_budget, rotated_result.coefficient_budget),
    )
    assert not np.allclose(
        result.excited_diagonal,
        rotated_result.excited_diagonal,
        rtol=0.0,
        atol=1.0e-15,
    )


def test_one_excited_state_has_no_excited_spacing_warning():
    basis = even_legendre_wlc_basis(2, 96)
    propagator = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=np.array([1.0]),
        field_coefficients=np.array([-1.0]),
        persistence_length=8.0,
    )
    population = evaluate_chapter5_wlc_spectral_population(
        propagator,
        lambda_effective=1.8,
        beta=1.0,
        stacking_energy=0.4,
    )
    result = evaluate_chapter5_wlc_population_remainder(
        propagator,
        population,
        lambda_effective=1.8,
    )

    assert result.source_state_count == 2
    assert result.minimum_excited_spacing is None
    assert result.minimum_excited_spacing_tolerance is None
    assert result.minimum_excited_scaled_gap_ratio is None
    assert not result.near_degenerate_excited_subspace
    assert np.array_equal(
        result.excited_excited_cross,
        np.zeros(len(basis.degrees)),
    )
    assert result.status == "closed"


def test_population_remainder_smoke_checker_truthfully_skips_full_continuation(
    capsys,
):
    status = remainder_checker.main(["--mode", "smoke"])
    output = capsys.readouterr().out

    assert status == 0
    assert "full_continuation=SKIPPED/NOT RUN" in output
    assert "check=passed: smoke validation only" in output
    assert "endpoint evidence" not in output
    assert "status=not_run" in output


def test_population_remainder_full_checker_uses_authoritative_schedule_object(
    capsys,
):
    refinement, propagators = _checker_refinement()
    seen = []

    def refinement_evaluator(schedule):
        seen.append(schedule)
        return refinement

    status = remainder_checker.main(
        ["--mode", "full"],
        refinement_evaluator=refinement_evaluator,
        remainder_evaluator=_checker_diagnostics(propagators),
        conditional_law_evaluator=_checker_conditional_law,
    )
    capsys.readouterr()

    assert status == 0
    assert seen == [CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE]
    assert seen[0] is CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE


def test_population_remainder_full_checker_rejects_returned_truncated_schedule(
    capsys,
):
    truncated = CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE[:-1]
    refinement, propagators = _checker_refinement(schedule=truncated)

    status = remainder_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        remainder_evaluator=_checker_diagnostics(propagators),
        conditional_law_evaluator=_checker_conditional_law,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 1
    assert lines[-1] == "check=failed: status=not_converged"


def test_population_remainder_full_checker_uses_each_final_endpoint_lambda(
    capsys,
):
    refinement, propagators = _checker_refinement()
    final_propagators = propagators[1::2]
    expected = [
        (propagator, 2.0 + 0.01 * persistence_length)
        for propagator, (persistence_length, _) in zip(
            final_propagators,
            CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE,
        )
    ]
    base_evaluator = _checker_diagnostics(propagators)
    seen = []

    def recording_evaluator(propagator, spectral_population, lambda_effective):
        seen.append((propagator, lambda_effective))
        return base_evaluator(
            propagator,
            spectral_population,
            lambda_effective,
        )

    status = remainder_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        remainder_evaluator=recording_evaluator,
        conditional_law_evaluator=_checker_conditional_law,
    )
    capsys.readouterr()

    assert status == 0
    assert seen == expected


def test_population_remainder_full_checker_prints_deterministic_rows_and_powers(
    capsys,
):
    refinement, propagators = _checker_refinement()

    status = remainder_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        remainder_evaluator=_checker_diagnostics(propagators),
        conditional_law_evaluator=_checker_conditional_law,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 0
    assert lines[0] == "mode=full"
    assert lines[1] == (
        "lp degree tau g_even R01 R11 leading_R01 leading_R11 "
        "remainder_norm triangle_bound triangle_allowance root_converged "
        "tail_normalizable physical_crossing modal_converged near_degenerate "
        "source_status status"
    )
    assert lines[2].startswith("10 20 0.2 0.5 ")
    assert " true true true true false " in lines[2]
    assert lines[2].endswith("wlc_infinite_rigid_refinement_converged closed")
    assert lines[3].startswith("20 24 0.1 0.3 ")
    assert sum(line[:1].isdigit() for line in lines) == len(
        CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE
    )
    assert any(
        line.startswith(
            "effective_powers=evidence_label:numerical_evidence_from_actual_endpoints "
        )
        for line in lines
    )
    assert lines[-2] == "source_status=wlc_infinite_rigid_refinement_converged"
    assert lines[-1] == "check=passed: full endpoint evidence closed"


@pytest.mark.parametrize(
    ("source_overrides", "source_status"),
    [
        (
            {"root_converged": False},
            "wlc_infinite_rigid_root_not_converged",
        ),
        (
            {"tails_normalizable": False},
            "wlc_infinite_rigid_tail_non_normalizable",
        ),
        (
            {"physical_crossings": False},
            "wlc_infinite_rigid_physical_crossing_not_found",
        ),
        (
            {"modal_cutoff_converged": False},
            "wlc_infinite_rigid_modal_cutoff_not_converged",
        ),
    ],
)
def test_population_remainder_source_failures_precede_near_degenerate_warning(
    capsys,
    source_overrides,
    source_status,
):
    refinement, propagators = _checker_refinement(
        **source_overrides,
        source_status=source_status,
    )

    status = remainder_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        remainder_evaluator=_checker_diagnostics(
            propagators,
            near_degenerate=True,
        ),
        conditional_law_evaluator=_checker_conditional_law,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 1
    assert any(line.endswith(f"{source_status} not_converged") for line in lines)
    assert lines[-2] == f"source_status={source_status}"
    assert lines[-1] == "check=failed: status=not_converged"
    assert not any("check=passed" in line for line in lines)


def test_population_remainder_near_degenerate_full_checker_fails_after_rows(
    capsys,
):
    refinement, propagators = _checker_refinement()

    status = remainder_checker.main(
        ["--mode", "full"],
        refinement_evaluator=lambda schedule: refinement,
        remainder_evaluator=_checker_diagnostics(
            propagators,
            near_degenerate=True,
        ),
        conditional_law_evaluator=_checker_conditional_law,
    )
    lines = capsys.readouterr().out.splitlines()

    assert status == 1
    row_indices = [index for index, line in enumerate(lines) if line[:1].isdigit()]
    assert row_indices
    assert all(lines[index].endswith(" near_degenerate") for index in row_indices)
    assert row_indices[-1] < len(lines) - 1
    assert lines[-1] == "check=failed: status=near_degenerate"
