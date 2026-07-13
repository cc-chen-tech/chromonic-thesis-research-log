from dataclasses import FrozenInstanceError, fields, replace

import numpy as np
import pytest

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
    evaluate_chapter5_wlc_population_remainder,
)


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
    assert result.status == "exact_population_remainder_decomposed"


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
        "near_degenerate_excited_subspace",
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
    assert not result.near_degenerate_excited_subspace
    assert np.array_equal(
        result.excited_excited_cross,
        np.zeros(len(basis.degrees)),
    )
    assert result.status == "exact_population_remainder_decomposed"
