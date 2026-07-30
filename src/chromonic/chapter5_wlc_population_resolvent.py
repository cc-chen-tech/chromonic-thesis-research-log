"""Reduced-resolvent bound for the annealed WLC population operator."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import numpy as np

from chromonic.chapter5_wlc import Chapter5WLCPropagatorState
from chromonic.chapter5_wlc_infinite import (
    Chapter5WLCSpectralPopulation,
    spectral_geometric_divided_difference,
    spectral_geometric_moments,
)
from chromonic.chapter5_wlc_population_remainder import (
    evaluate_chapter5_wlc_population_remainder,
)


@dataclass(frozen=True)
class Chapter5WLCPopulationResolventBound:
    """Exact population-density blocks and reduced-resolvent bounds."""

    source_state_count: int
    source_mode_count: int
    dominant_index: int
    tail_gap: float
    top_two_even_spacing: float
    epsilon: float
    dominant_projection_squared: float
    reduced_resolvent_constant: float
    harmonic_resolvent_constant: float
    harmonic_resolvent_ratio: float
    population_density_matrix: np.ndarray
    cross_block: np.ndarray
    excited_block: np.ndarray
    dominant_normalization_defect: float
    cross_frobenius_norm: float
    cross_frobenius_bound: float
    excited_frobenius_norm: float
    second_order_frobenius_bound: float
    total_frobenius_norm: float
    total_frobenius_bound: float
    coefficient_remainder: np.ndarray
    coefficient_remainder_norm: float
    coefficient_map_norm: float
    coefficient_remainder_bound: float
    trace_defect: float
    population_coefficient_reconstruction_defect: float
    remainder_coefficient_reconstruction_defect: float
    generator_symmetry_defect: float
    eigenvector_orthogonality_defect: float
    eigenpair_residual: float
    source_budget: float
    identity_budget: float
    coefficient_budget: float
    bound_allowance: float
    status: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def _require_finite(name: str, values: object) -> None:
    if not np.all(np.isfinite(values)):
        raise ValueError(f"derived {name} must be finite")


def _validate_sources(
    propagator: Chapter5WLCPropagatorState,
    spectral_population: Chapter5WLCSpectralPopulation,
    lambda_effective: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    int,
    float,
    float,
    float,
    float,
]:
    if not isinstance(propagator, Chapter5WLCPropagatorState):
        raise TypeError("propagator must be a Chapter5WLCPropagatorState")
    if not isinstance(spectral_population, Chapter5WLCSpectralPopulation):
        raise TypeError(
            "spectral_population must be a Chapter5WLCSpectralPopulation"
        )
    if isinstance(lambda_effective, (bool, np.bool_)) or not isinstance(
        lambda_effective,
        (Real, np.integer, np.floating),
    ):
        raise TypeError("lambda_effective must be a finite real scalar")
    multiplier = float(lambda_effective)
    if not np.isfinite(multiplier):
        raise ValueError("lambda_effective must be a finite real scalar")
    if (
        isinstance(spectral_population.minimum_length, (bool, np.bool_))
        or spectral_population.minimum_length != 1
    ):
        raise ValueError("the resolvent theorem requires minimum_length=1")

    eigenvalues = np.asarray(propagator.eigenvalues, dtype=float)
    eigenvectors = np.asarray(propagator.eigenvectors, dtype=float)
    generator = np.asarray(propagator.generator, dtype=float)
    if eigenvalues.ndim != 1 or len(eigenvalues) < 2:
        raise ValueError("propagator must contain dominant and excited states")
    state_count = len(eigenvalues)
    if eigenvectors.shape != (state_count, state_count):
        raise ValueError("propagator eigenvectors have the wrong shape")
    if generator.shape != (state_count, state_count):
        raise ValueError("propagator generator has the wrong shape")
    mode_count = len(propagator.basis.degrees)
    gaunt = np.asarray(propagator.basis.gaunt_tensors, dtype=float)
    if gaunt.shape != (mode_count, state_count, state_count):
        raise ValueError("basis Gaunt tensors have the wrong shape")
    for name, values in (
        ("eigenvalues", eigenvalues),
        ("eigenvectors", eigenvectors),
        ("generator", generator),
        ("Gaunt tensors", gaunt),
    ):
        if np.any(~np.isfinite(values)):
            raise ValueError(f"propagator {name} must be finite")
    if np.any(np.diff(eigenvalues) < 0.0):
        raise ValueError("propagator eigenvalues must use ascending eigh order")
    exponents = eigenvalues - multiplier
    if np.any(~np.isfinite(exponents)) or np.any(exponents >= 0.0):
        raise ValueError("the annealed WLC spectrum must be normalizable")
    coefficients = np.asarray(
        spectral_population.total_segment_odf_coefficients,
        dtype=float,
    )
    if coefficients.shape != (mode_count,):
        raise ValueError("spectral population coefficients have the wrong shape")
    if np.any(~np.isfinite(coefficients)):
        raise ValueError("spectral population coefficients must be finite")
    eps_machine = np.finfo(float).eps
    source_budget = float(
        256.0
        * eps_machine
        * max(1, state_count**3)
        * max(1.0, np.linalg.norm(generator, ord=2))
    )
    generator_symmetry_defect = float(
        np.linalg.norm(generator - generator.T, ord=2)
    )
    eigenvector_orthogonality_defect = float(
        np.linalg.norm(
            eigenvectors.T @ eigenvectors - np.eye(state_count),
            ord=2,
        )
    )
    eigenpair_residual = float(
        np.linalg.norm(
            generator @ eigenvectors - eigenvectors * eigenvalues[None, :],
            ord=2,
        )
    )
    for name, value in (
        ("source budget", source_budget),
        ("generator symmetry defect", generator_symmetry_defect),
        ("eigenvector orthogonality defect", eigenvector_orthogonality_defect),
        ("eigenpair residual", eigenpair_residual),
    ):
        if not np.isfinite(value):
            raise ValueError(f"derived {name} must be finite")
    if generator_symmetry_defect > source_budget:
        raise ValueError("propagator generator must be symmetric")
    if eigenvector_orthogonality_defect > source_budget:
        raise ValueError("propagator eigenvectors must be orthonormal")
    if eigenpair_residual > source_budget:
        raise ValueError("propagator eigenpair residual exceeds source_budget")
    return (
        exponents,
        eigenvectors,
        gaunt,
        state_count,
        mode_count,
        generator_symmetry_defect,
        eigenvector_orthogonality_defect,
        eigenpair_residual,
        source_budget,
    )


def chapter5_wlc_population_resolvent_evidence_status(
    result: Chapter5WLCPopulationResolventBound,
) -> str:
    """Recheck a resolvent result without trusting its stored status label."""

    if not isinstance(result, Chapter5WLCPopulationResolventBound):
        raise TypeError("result must be a Chapter5WLCPopulationResolventBound")
    scalar_fields = (
        "tail_gap",
        "top_two_even_spacing",
        "epsilon",
        "dominant_projection_squared",
        "reduced_resolvent_constant",
        "harmonic_resolvent_constant",
        "harmonic_resolvent_ratio",
        "dominant_normalization_defect",
        "cross_frobenius_norm",
        "cross_frobenius_bound",
        "excited_frobenius_norm",
        "second_order_frobenius_bound",
        "total_frobenius_norm",
        "total_frobenius_bound",
        "coefficient_remainder_norm",
        "coefficient_map_norm",
        "coefficient_remainder_bound",
        "trace_defect",
        "population_coefficient_reconstruction_defect",
        "remainder_coefficient_reconstruction_defect",
        "generator_symmetry_defect",
        "eigenvector_orthogonality_defect",
        "eigenpair_residual",
        "source_budget",
        "identity_budget",
        "coefficient_budget",
        "bound_allowance",
    )
    if any(not np.isfinite(getattr(result, field)) for field in scalar_fields):
        return "nonfinite"
    if (
        result.tail_gap <= 0.0
        or result.top_two_even_spacing <= 0.0
        or result.dominant_projection_squared <= 0.0
        or result.reduced_resolvent_constant < 0.0
        or min(
            result.source_budget,
            result.identity_budget,
            result.coefficient_budget,
            result.bound_allowance,
        )
        < 0.0
    ):
        return "nonphysical"
    state_count = result.source_state_count
    mode_count = result.source_mode_count
    density = np.asarray(result.population_density_matrix, dtype=float)
    cross = np.asarray(result.cross_block, dtype=float)
    excited = np.asarray(result.excited_block, dtype=float)
    coefficient_remainder = np.asarray(result.coefficient_remainder, dtype=float)
    if (
        state_count < 2
        or mode_count < 1
        or not 0 <= result.dominant_index < state_count
        or density.shape != (state_count, state_count)
        or cross.shape != density.shape
        or excited.shape != density.shape
        or coefficient_remainder.shape != (mode_count,)
        or any(
            np.any(~np.isfinite(values))
            for values in (density, cross, excited, coefficient_remainder)
        )
    ):
        return "returned_data_not_closed"

    expected_epsilon = result.tail_gap / result.top_two_even_spacing
    expected_harmonic = float(np.pi**2 / 6.0)
    expected_harmonic_ratio = (
        result.reduced_resolvent_constant / expected_harmonic
    )
    expected_cross_bound = float(
        np.sqrt(2.0)
        * expected_epsilon
        * np.sqrt(result.reduced_resolvent_constant)
    )
    with np.errstate(over="ignore", invalid="ignore"):
        expected_second_bound = float(
            np.exp(result.tail_gap)
            * expected_epsilon**2
            * result.reduced_resolvent_constant
        )
        expected_total_bound = float(
            np.sqrt(expected_cross_bound**2 + 2.0 * expected_second_bound**2)
        )
        expected_coefficient_bound = float(
            result.coefficient_map_norm * expected_total_bound
        )
    expected_derived = (
        expected_epsilon,
        expected_harmonic,
        expected_harmonic_ratio,
        expected_cross_bound,
        expected_second_bound,
        expected_total_bound,
        expected_coefficient_bound,
    )
    actual_derived = (
        result.epsilon,
        result.harmonic_resolvent_constant,
        result.harmonic_resolvent_ratio,
        result.cross_frobenius_bound,
        result.second_order_frobenius_bound,
        result.total_frobenius_bound,
        result.coefficient_remainder_bound,
    )
    derived_scale = max(1.0, *(abs(value) for value in expected_derived))
    derived_tolerance = float(
        1024.0
        * np.finfo(float).eps
        * max(1, mode_count * state_count**2)
        * derived_scale
    )
    if any(not np.isfinite(value) for value in expected_derived) or any(
        abs(actual - expected) > derived_tolerance
        for actual, expected in zip(actual_derived, expected_derived)
    ):
        return "derived_identity_not_closed"

    dominant = result.dominant_index
    projector = np.zeros_like(density)
    projector[dominant, dominant] = 1.0
    expected_cross = np.zeros_like(density)
    expected_cross[dominant, :dominant] = density[dominant, :dominant]
    expected_cross[:dominant, dominant] = density[:dominant, dominant]
    expected_excited = np.zeros_like(density)
    expected_excited[:dominant, :dominant] = density[:dominant, :dominant]
    with np.errstate(over="ignore", invalid="ignore"):
        returned_norms = (
            float(np.linalg.norm(density)),
            float(np.linalg.norm(cross)),
            float(np.linalg.norm(excited)),
            float(np.linalg.norm(coefficient_remainder)),
        )
    if any(not np.isfinite(value) for value in returned_norms):
        return "returned_data_not_closed"
    returned_scale = max(1.0, *returned_norms)
    returned_tolerance = float(
        1024.0
        * np.finfo(float).eps
        * max(1, mode_count * state_count**2)
        * returned_scale
    )
    with np.errstate(over="ignore", invalid="ignore"):
        returned_diagnostics = (
            float(np.linalg.norm(cross - expected_cross)),
            float(np.linalg.norm(excited - expected_excited)),
            abs(returned_norms[1] - result.cross_frobenius_norm),
            abs(returned_norms[2] - result.excited_frobenius_norm),
            abs(
                density[dominant, dominant]
                - 1.0
                - result.dominant_normalization_defect
            ),
            abs(
                np.linalg.norm(density - projector)
                - result.total_frobenius_norm
            ),
            abs(
                returned_norms[3]
                - result.coefficient_remainder_norm
            ),
            abs(abs(np.trace(density) - 1.0) - result.trace_defect),
        )
    if not np.isfinite(returned_tolerance) or any(
        not np.isfinite(value) for value in returned_diagnostics
    ):
        return "returned_data_not_closed"
    if result.status != "closed":
        return "source_not_closed"
    if (
        result.generator_symmetry_defect > result.source_budget
        or result.eigenvector_orthogonality_defect > result.source_budget
        or result.eigenpair_residual > result.source_budget
    ):
        return "source_not_closed"
    if (
        result.trace_defect > result.identity_budget
        or result.population_coefficient_reconstruction_defect
        > result.coefficient_budget
        or result.remainder_coefficient_reconstruction_defect
        > result.coefficient_budget
    ):
        return "reconstruction_not_closed"
    if (
        result.cross_frobenius_norm
        > result.cross_frobenius_bound + result.bound_allowance
        or result.excited_frobenius_norm
        > result.second_order_frobenius_bound + result.bound_allowance
        or abs(result.dominant_normalization_defect)
        > result.second_order_frobenius_bound + result.bound_allowance
        or result.total_frobenius_norm
        > result.total_frobenius_bound + result.bound_allowance
        or result.coefficient_remainder_norm
        > result.coefficient_remainder_bound + result.bound_allowance
    ):
        return "bound_not_closed"
    if any(value > returned_tolerance for value in returned_diagnostics):
        return "returned_data_not_closed"
    return "closed"


def evaluate_chapter5_wlc_population_resolvent_bound(
    propagator: Chapter5WLCPropagatorState,
    spectral_population: Chapter5WLCSpectralPopulation,
    lambda_effective: float,
) -> Chapter5WLCPopulationResolventBound:
    """Return the exact finite-modal population resolvent certificate."""

    (
        exponents,
        eigenvectors,
        gaunt,
        state_count,
        mode_count,
        generator_symmetry_defect,
        eigenvector_orthogonality_defect,
        eigenpair_residual,
        source_budget,
    ) = _validate_sources(propagator, spectral_population, lambda_effective)
    remainder = evaluate_chapter5_wlc_population_remainder(
        propagator,
        spectral_population,
        lambda_effective,
    )
    if remainder.status != "closed":
        raise ValueError("the exact population remainder source must be closed")

    eigenvalues = np.asarray(propagator.eigenvalues, dtype=float)
    projections = np.asarray(eigenvectors[0], dtype=float)
    dominant = state_count - 1
    gaps = eigenvalues[dominant] - eigenvalues[:dominant]
    spacing = float(gaps[-1])
    tail_gap = float(-exponents[dominant])
    dominant_projection_squared = float(projections[dominant] ** 2)
    for name, value in (
        ("tail gap", tail_gap),
        ("top-two spacing", spacing),
        ("dominant projection squared", dominant_projection_squared),
    ):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"derived {name} must be finite and positive")
    if np.any(~np.isfinite(gaps)) or np.any(gaps <= 0.0):
        raise ValueError("all excited states must be separated from the dominant")

    epsilon = float(tail_gap / spacing)
    reduced_constant = float(
        spacing**2
        * np.sum(projections[:dominant] ** 2 / gaps**2)
        / dominant_projection_squared
    )
    harmonic_constant = float(np.pi**2 / 6.0)
    _require_finite("epsilon", epsilon)
    _require_finite("reduced resolvent constant", reduced_constant)
    if reduced_constant < 0.0:
        raise ValueError("derived reduced resolvent constant must be nonnegative")

    _, masses, _ = spectral_geometric_moments(exponents, 1)
    divided = spectral_geometric_divided_difference(exponents, 1)
    _require_finite("spectral masses", masses)
    _require_finite("spectral divided differences", divided)
    normalization = float(np.dot(projections**2, masses))
    if not np.isfinite(normalization) or normalization <= 0.0:
        raise ValueError("derived spectral normalization must be positive")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        density = (
            projections[:, None]
            * projections[None, :]
            * divided
            / normalization
        )
    _require_finite("population density matrix", density)

    projector = np.zeros_like(density)
    projector[dominant, dominant] = 1.0
    cross = np.zeros_like(density)
    cross[dominant, :dominant] = density[dominant, :dominant]
    cross[:dominant, dominant] = density[:dominant, dominant]
    excited = np.zeros_like(density)
    excited[:dominant, :dominant] = density[:dominant, :dominant]
    dominant_defect = float(density[dominant, dominant] - 1.0)
    matrix_remainder = density - projector

    cross_norm = float(np.linalg.norm(cross))
    excited_norm = float(np.linalg.norm(excited))
    total_norm = float(np.linalg.norm(matrix_remainder))
    cross_bound = float(np.sqrt(2.0) * epsilon * np.sqrt(reduced_constant))
    with np.errstate(over="ignore", invalid="ignore"):
        second_bound = float(
            np.exp(tail_gap) * epsilon**2 * reduced_constant
        )
        total_bound = float(
            np.sqrt(cross_bound**2 + 2.0 * second_bound**2)
        )
    for name, value in (
        ("cross norm", cross_norm),
        ("excited norm", excited_norm),
        ("total norm", total_norm),
        ("cross bound", cross_bound),
        ("second-order bound", second_bound),
        ("total bound", total_bound),
    ):
        _require_finite(name, value)

    transformed = np.array(
        [eigenvectors.T @ tensor @ eigenvectors for tensor in gaunt],
        dtype=float,
    )
    _require_finite("transformed Gaunt tensors", transformed)
    coefficients = np.einsum("kij,ji->k", transformed, density, optimize=True)
    dominant_coefficients = transformed[:, dominant, dominant]
    coefficient_remainder = coefficients - dominant_coefficients
    coefficient_remainder_norm = float(np.linalg.norm(coefficient_remainder))
    try:
        coefficient_map_norm = float(
            np.linalg.norm(transformed.reshape(mode_count, -1), ord=2)
        )
    except np.linalg.LinAlgError as error:
        raise ValueError("derived coefficient map norm must be finite") from error
    coefficient_bound = float(coefficient_map_norm * total_bound)
    population_defect = float(
        np.linalg.norm(
            coefficients
            - np.asarray(
                spectral_population.total_segment_odf_coefficients,
                dtype=float,
            )
        )
    )
    remainder_defect = float(
        np.linalg.norm(
            coefficient_remainder
            - np.asarray(remainder.remainder_coefficients, dtype=float)
        )
    )
    trace_defect = float(abs(np.trace(density) - 1.0))

    eps_machine = np.finfo(float).eps
    identity_budget = float(
        256.0
        * eps_machine
        * max(1, state_count**3)
        * max(1.0, np.linalg.norm(density))
    )
    coefficient_budget = float(
        max(
            remainder.coefficient_budget,
            256.0
            * eps_machine
            * max(1, mode_count * state_count**2)
            * max(
                1.0,
                np.linalg.norm(coefficients),
                np.linalg.norm(coefficient_remainder),
            ),
        )
    )
    bound_allowance = float(
        512.0
        * eps_machine
        * max(1, mode_count * state_count**2)
        * max(
            1.0,
            cross_norm,
            excited_norm,
            total_norm,
            cross_bound,
            second_bound,
            total_bound,
            coefficient_remainder_norm,
            coefficient_bound,
        )
    )
    for name, value in (
        ("coefficient remainder norm", coefficient_remainder_norm),
        ("coefficient map norm", coefficient_map_norm),
        ("coefficient bound", coefficient_bound),
        ("population reconstruction defect", population_defect),
        ("remainder reconstruction defect", remainder_defect),
        ("trace defect", trace_defect),
        ("identity budget", identity_budget),
        ("coefficient budget", coefficient_budget),
        ("bound allowance", bound_allowance),
    ):
        _require_finite(name, value)

    if trace_defect > identity_budget:
        raise ValueError("population density trace exceeds identity_budget")
    if population_defect > coefficient_budget:
        raise ValueError("spectral population coefficient reconstruction failed")
    if remainder_defect > coefficient_budget:
        raise ValueError("population remainder coefficient reconstruction failed")
    if cross_norm > cross_bound + bound_allowance:
        raise ValueError("cross block exceeds the reduced-resolvent bound")
    if excited_norm > second_bound + bound_allowance:
        raise ValueError("excited block exceeds the second-order bound")
    if abs(dominant_defect) > second_bound + bound_allowance:
        raise ValueError("dominant normalization exceeds the second-order bound")
    if total_norm > total_bound + bound_allowance:
        raise ValueError("population matrix remainder exceeds the total bound")
    if coefficient_remainder_norm > coefficient_bound + bound_allowance:
        raise ValueError("coefficient remainder exceeds the propagated bound")

    return Chapter5WLCPopulationResolventBound(
        source_state_count=state_count,
        source_mode_count=mode_count,
        dominant_index=dominant,
        tail_gap=tail_gap,
        top_two_even_spacing=spacing,
        epsilon=epsilon,
        dominant_projection_squared=dominant_projection_squared,
        reduced_resolvent_constant=reduced_constant,
        harmonic_resolvent_constant=harmonic_constant,
        harmonic_resolvent_ratio=float(reduced_constant / harmonic_constant),
        population_density_matrix=_readonly(density),
        cross_block=_readonly(cross),
        excited_block=_readonly(excited),
        dominant_normalization_defect=dominant_defect,
        cross_frobenius_norm=cross_norm,
        cross_frobenius_bound=cross_bound,
        excited_frobenius_norm=excited_norm,
        second_order_frobenius_bound=second_bound,
        total_frobenius_norm=total_norm,
        total_frobenius_bound=total_bound,
        coefficient_remainder=_readonly(coefficient_remainder),
        coefficient_remainder_norm=coefficient_remainder_norm,
        coefficient_map_norm=coefficient_map_norm,
        coefficient_remainder_bound=coefficient_bound,
        trace_defect=trace_defect,
        population_coefficient_reconstruction_defect=population_defect,
        remainder_coefficient_reconstruction_defect=remainder_defect,
        generator_symmetry_defect=generator_symmetry_defect,
        eigenvector_orthogonality_defect=eigenvector_orthogonality_defect,
        eigenpair_residual=eigenpair_residual,
        source_budget=source_budget,
        identity_budget=identity_budget,
        coefficient_budget=coefficient_budget,
        bound_allowance=bound_allowance,
        status="closed",
    )
