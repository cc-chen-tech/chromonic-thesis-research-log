"""Principal-eigenvalue gauge and reduced-resolvent bounds for Chapter 6."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np


CHAPTER6_GAUGE_SYMMETRY_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Chapter6WLCPrincipalEigenJet:
    """Fourth-order principal eigenpair jet in the transverse gauge."""

    dimension: int
    principal_eigenvalue: float
    angular_spectral_gap: float
    direction_operator_norm: float
    eigenvalue_taylor_coefficients: tuple[float, ...]
    eigenvalue_derivatives: tuple[float, ...]
    eigenvector_coefficient_norms: tuple[float, ...]
    derivative_upper_bounds: tuple[float, ...]
    projector_derivative_norms: tuple[float, ...]
    projector_derivative_upper_bounds: tuple[float, ...]
    maximum_coefficient_residual: float
    transverse_gauge_error: float
    projector_identity_residual: float
    projector_eigen_residual: float
    coefficients_within_resolvent_bounds: bool
    projector_within_resolvent_bounds: bool
    principal_eigenjet_closed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.coefficients_within_resolvent_bounds
            and self.projector_within_resolvent_bounds
            and self.principal_eigenjet_closed
            and self.status == "chapter6_wlc_principal_eigenjet_closed"
        )


@dataclass(frozen=True)
class Chapter6WLCPrincipalGauge:
    """Uniform principal-gauge certificate on one operator-norm ball."""

    dimension: int
    lambda_effective: float
    principal_eigenvalue: float
    reduced_lambda: float
    angular_spectral_gap: float
    interaction_embedding: float
    energy_radius: float
    field_radius: float
    uniform_angular_gap_lower: float
    reduced_resolvent_norm_upper: float
    principal_derivative_upper_bounds: tuple[float, ...]
    principal_projector_derivative_upper_bounds: tuple[float, ...]
    normalized_principal_eigenvalue_error: float
    gauge_identity_error: float
    principal_gauge_identity_closed: bool
    uniform_angular_gap_positive: bool
    reduced_resolvent_bound_closed: bool
    fixed_mass_tensor_certified: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.principal_gauge_identity_closed
            and self.uniform_angular_gap_positive
            and self.reduced_resolvent_bound_closed
            and not self.fixed_mass_tensor_certified
            and not self.finite_low_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_wlc_principal_gauge_closed"
        )


@dataclass(frozen=True)
class Chapter6WLCTransverseSemigroupBound:
    """Uniform fourth-order Riesz bound for the normalized transverse semigroup."""

    dimension: int
    angular_spectral_gap: float
    interaction_embedding: float
    energy_radius: float
    field_radius: float
    uniform_angular_gap_lower: float
    analytic_fraction: float
    contour_fraction: float
    analytic_parameter_radius: float
    contour_radius: float
    resolvent_margin: float
    transient_decay_rate: float
    contour_prefactor: float
    derivative_prefactors: tuple[float, ...]
    transverse_semigroup_bound_closed: bool
    fixed_mass_tensor_certified: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.transverse_semigroup_bound_closed
            and not self.fixed_mass_tensor_certified
            and not self.finite_low_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_wlc_transverse_semigroup_bound_closed"
        )


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real scalar")
    return scalar


def _positive_real(value: object, name: str) -> float:
    scalar = _finite_real(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _open_unit_fraction(value: object, name: str) -> float:
    scalar = _finite_real(value, name)
    if not 0.0 < scalar < 1.0:
        raise ValueError(f"{name} must lie strictly between zero and one")
    return scalar


def _symmetric_matrix(value: object, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.shape[0] < 2
        or np.any(~np.isfinite(matrix))
    ):
        raise ValueError(f"{name} must be a finite square matrix of size at least two")
    scale = max(1.0, float(np.linalg.norm(matrix, ord=2)))
    defect = float(np.linalg.norm(matrix - matrix.T, ord=2))
    if defect > CHAPTER6_GAUGE_SYMMETRY_TOLERANCE * scale:
        raise ValueError(f"{name} must be symmetric")
    return np.asarray(0.5 * (matrix + matrix.T), dtype=float)


def _principal_derivative_bounds(
    direction_norm: float,
    spectral_gap: float,
) -> tuple[float, float, float, float]:
    v = direction_norm
    gap = spectral_gap
    return (
        v,
        2.0 * v**2 / gap,
        12.0 * v**3 / gap**2,
        120.0 * v**4 / gap**3,
    )


def _projector_derivative_bounds(
    direction_norm: float,
    spectral_gap: float,
) -> tuple[float, float, float, float]:
    ratio = direction_norm / spectral_gap
    return (
        2.0 * ratio,
        12.0 * ratio**2,
        120.0 * ratio**3,
        1680.0 * ratio**4,
    )


def evaluate_chapter6_wlc_principal_eigenjet(
    generator: object,
    direction: object,
) -> Chapter6WLCPrincipalEigenJet:
    """Evaluate the exact finite-modal Kato recursion through order four."""

    matrix = _symmetric_matrix(generator, "generator")
    perturbation = _symmetric_matrix(direction, "direction")
    if perturbation.shape != matrix.shape:
        raise ValueError("direction must match generator")
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    principal = float(eigenvalues[-1])
    gap = float(eigenvalues[-1] - eigenvalues[-2])
    if gap <= 0.0:
        raise ValueError("generator must have a simple principal eigenvalue")
    vector0 = np.asarray(eigenvectors[:, -1], dtype=float)
    inverse_gaps = np.zeros_like(eigenvalues)
    inverse_gaps[:-1] = 1.0 / (principal - eigenvalues[:-1])
    reduced_resolvent = (
        eigenvectors * inverse_gaps[np.newaxis, :]
    ) @ eigenvectors.T

    vector_coefficients = [vector0]
    eigenvalue_coefficients = [principal]
    residuals = []
    gauge_errors = []
    for order in range(1, 5):
        coefficient = float(
            vector0 @ perturbation @ vector_coefficients[order - 1]
        )
        eigenvalue_coefficients.append(coefficient)
        forcing = perturbation @ vector_coefficients[order - 1]
        for index in range(1, order):
            forcing -= (
                eigenvalue_coefficients[index]
                * vector_coefficients[order - index]
            )
        vector = np.asarray(reduced_resolvent @ forcing, dtype=float)
        vector_coefficients.append(vector)

        equation_residual = (
            (matrix - principal * np.eye(len(matrix))) @ vector
            + perturbation @ vector_coefficients[order - 1]
            - sum(
                eigenvalue_coefficients[index]
                * vector_coefficients[order - index]
                for index in range(1, order + 1)
            )
        )
        residuals.append(float(np.linalg.norm(equation_residual)))
        gauge_errors.append(abs(float(vector0 @ vector)))

    direction_norm = float(np.linalg.norm(perturbation, ord=2))
    derivative_bounds = _principal_derivative_bounds(direction_norm, gap)
    derivatives = tuple(
        math.factorial(order) * eigenvalue_coefficients[order]
        for order in range(1, 5)
    )
    norm_coefficients = [
        sum(
            float(vector_coefficients[index] @ vector_coefficients[order - index])
            for index in range(order + 1)
        )
        for order in range(5)
    ]
    inverse_norm_coefficients = [1.0]
    for order in range(1, 5):
        inverse_norm_coefficients.append(
            -sum(
                norm_coefficients[index]
                * inverse_norm_coefficients[order - index]
                for index in range(1, order + 1)
            )
        )
    numerator_coefficients = [
        sum(
            np.outer(
                vector_coefficients[index],
                vector_coefficients[order - index],
            )
            for index in range(order + 1)
        )
        for order in range(5)
    ]
    projector_coefficients = [
        sum(
            inverse_norm_coefficients[index]
            * numerator_coefficients[order - index]
            for index in range(order + 1)
        )
        for order in range(5)
    ]
    projector_derivative_norms = tuple(
        math.factorial(order)
        * float(np.linalg.norm(projector_coefficients[order], ord=2))
        for order in range(1, 5)
    )
    projector_bounds = _projector_derivative_bounds(direction_norm, gap)
    projector_within_bounds = bool(
        all(
            value <= math.nextafter(bound, math.inf)
            for value, bound in zip(projector_derivative_norms, projector_bounds)
        )
    )
    projector_identity_residual = max(
        float(
            np.linalg.norm(
                sum(
                    projector_coefficients[index]
                    @ projector_coefficients[order - index]
                    for index in range(order + 1)
                )
                - projector_coefficients[order],
                ord=2,
            )
        )
        for order in range(5)
    )
    projector_eigen_residual = max(
        float(
            np.linalg.norm(
                matrix @ projector_coefficients[order]
                + (
                    perturbation @ projector_coefficients[order - 1]
                    if order >= 1
                    else 0.0
                )
                - sum(
                    eigenvalue_coefficients[index]
                    * projector_coefficients[order - index]
                    for index in range(order + 1)
                ),
                ord=2,
            )
        )
        for order in range(5)
    )
    tolerance = 1e-11 * max(1.0, float(np.linalg.norm(matrix, ord=2)))
    within_bounds = bool(
        all(
            abs(derivative) <= math.nextafter(bound, math.inf)
            for derivative, bound in zip(derivatives, derivative_bounds)
        )
    )
    closed = bool(
        within_bounds
        and projector_within_bounds
        and max(residuals, default=0.0) <= tolerance
        and max(gauge_errors, default=0.0) <= tolerance
        and projector_identity_residual <= tolerance
        and projector_eigen_residual <= tolerance
    )
    return Chapter6WLCPrincipalEigenJet(
        dimension=len(matrix),
        principal_eigenvalue=principal,
        angular_spectral_gap=gap,
        direction_operator_norm=direction_norm,
        eigenvalue_taylor_coefficients=tuple(eigenvalue_coefficients),
        eigenvalue_derivatives=derivatives,
        eigenvector_coefficient_norms=tuple(
            float(np.linalg.norm(vector)) for vector in vector_coefficients
        ),
        derivative_upper_bounds=derivative_bounds,
        projector_derivative_norms=projector_derivative_norms,
        projector_derivative_upper_bounds=projector_bounds,
        maximum_coefficient_residual=max(residuals, default=0.0),
        transverse_gauge_error=max(gauge_errors, default=0.0),
        projector_identity_residual=projector_identity_residual,
        projector_eigen_residual=projector_eigen_residual,
        coefficients_within_resolvent_bounds=within_bounds,
        projector_within_resolvent_bounds=projector_within_bounds,
        principal_eigenjet_closed=closed,
        status=(
            "chapter6_wlc_principal_eigenjet_closed"
            if closed
            else "chapter6_wlc_principal_eigenjet_not_closed"
        ),
    )


def evaluate_chapter6_wlc_transverse_semigroup_bound(
    generator: object,
    interaction_embedding: float,
    energy_radius: float,
    analytic_fraction: float = 0.2,
    contour_fraction: float = 0.6,
) -> Chapter6WLCTransverseSemigroupBound:
    """Bound normalized transverse semigroup derivatives through order four.

    ``analytic_fraction`` sets the complex parameter radius in units of
    ``Delta / E``.  The Riesz contour has radius
    ``contour_fraction * Delta`` around every transverse source eigenvalue.
    The strict geometry ``2 * analytic_fraction < contour_fraction < 1``
    keeps the perturbed transverse cluster inside the contour and the
    normalized principal eigenvalue outside it.
    """

    matrix = _symmetric_matrix(generator, "generator")
    embedding = _positive_real(interaction_embedding, "interaction_embedding")
    radius = _positive_real(energy_radius, "energy_radius")
    analytic = _open_unit_fraction(analytic_fraction, "analytic_fraction")
    contour = _open_unit_fraction(contour_fraction, "contour_fraction")
    if contour <= 2.0 * analytic:
        raise ValueError(
            "contour_fraction must exceed twice analytic_fraction"
        )

    eigenvalues = np.linalg.eigvalsh(matrix)
    angular_gap = float(eigenvalues[-1] - eigenvalues[-2])
    if angular_gap <= 0.0:
        raise ValueError("generator must have a simple principal eigenvalue")
    field_radius = float(embedding * radius)
    uniform_gap = float(angular_gap - 2.0 * field_radius)
    if uniform_gap <= 0.0:
        raise ValueError("operator ball exhausts the angular spectral gap")

    analytic_radius = float(analytic * uniform_gap / embedding)
    contour_radius = float(contour * uniform_gap)
    resolvent_margin = float((contour - 2.0 * analytic) * uniform_gap)
    decay_rate = float((1.0 - contour) * uniform_gap)
    contour_prefactor = float(
        (len(matrix) - 1) * contour / (contour - 2.0 * analytic)
    )
    derivative_prefactors = tuple(
        float(
            math.factorial(order)
            * contour_prefactor
            / analytic_radius**order
        )
        for order in range(5)
    )
    diagnostics = (
        analytic_radius,
        contour_radius,
        resolvent_margin,
        decay_rate,
        contour_prefactor,
        *derivative_prefactors,
    )
    closed = bool(
        0.0 < 2.0 * analytic < contour < 1.0
        and all(math.isfinite(value) and value > 0.0 for value in diagnostics)
    )
    return Chapter6WLCTransverseSemigroupBound(
        dimension=len(matrix),
        angular_spectral_gap=angular_gap,
        interaction_embedding=embedding,
        energy_radius=radius,
        field_radius=field_radius,
        uniform_angular_gap_lower=uniform_gap,
        analytic_fraction=analytic,
        contour_fraction=contour,
        analytic_parameter_radius=analytic_radius,
        contour_radius=contour_radius,
        resolvent_margin=resolvent_margin,
        transient_decay_rate=decay_rate,
        contour_prefactor=contour_prefactor,
        derivative_prefactors=derivative_prefactors,
        transverse_semigroup_bound_closed=closed,
        fixed_mass_tensor_certified=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_transverse_semigroup_bound_closed"
            if closed
            else "chapter6_wlc_transverse_semigroup_bound_not_closed"
        ),
    )


def chapter6_transverse_semigroup_derivative_bound(
    certificate: Chapter6WLCTransverseSemigroupBound,
    chain_length: int,
    order: int,
) -> float:
    """Evaluate the certified ``S_n`` derivative bound at one chain length."""

    if not isinstance(certificate, Chapter6WLCTransverseSemigroupBound):
        raise TypeError(
            "certificate must be a Chapter6WLCTransverseSemigroupBound"
        )
    if not certificate.closed:
        raise ValueError("certificate must be closed")
    if isinstance(chain_length, bool) or not isinstance(chain_length, int):
        raise TypeError("chain_length must be a positive integer")
    if chain_length <= 0:
        raise ValueError("chain_length must be a positive integer")
    if isinstance(order, bool) or not isinstance(order, int):
        raise TypeError("order must be an integer from zero through four")
    if order < 0 or order > 4:
        raise ValueError("order must be an integer from zero through four")
    return float(
        certificate.derivative_prefactors[order]
        * math.exp(-certificate.transient_decay_rate * chain_length)
    )


def evaluate_chapter6_wlc_principal_gauge(
    generator: object,
    lambda_effective: float,
    interaction_embedding: float,
    energy_radius: float,
) -> Chapter6WLCPrincipalGauge:
    """Normalize the principal exponent and enclose its ballwise resolvent."""

    matrix = _symmetric_matrix(generator, "generator")
    multiplier = _finite_real(lambda_effective, "lambda_effective")
    embedding = _positive_real(interaction_embedding, "interaction_embedding")
    radius = _positive_real(energy_radius, "energy_radius")
    eigenvalues = np.linalg.eigvalsh(matrix)
    principal = float(eigenvalues[-1])
    angular_gap = float(eigenvalues[-1] - eigenvalues[-2])
    if angular_gap <= 0.0:
        raise ValueError("generator must have a simple principal eigenvalue")
    field_radius = float(embedding * radius)
    uniform_gap = float(angular_gap - 2.0 * field_radius)
    if uniform_gap <= 0.0:
        raise ValueError("operator ball exhausts the angular spectral gap")

    identity = np.eye(len(matrix))
    normalized = matrix - principal * identity
    reduced_lambda = float(multiplier - principal)
    original_shifted = matrix - multiplier * identity
    normalized_shifted = normalized - reduced_lambda * identity
    gauge_error = float(
        np.linalg.norm(original_shifted - normalized_shifted, ord=2)
    )
    normalized_principal_error = abs(
        float(np.linalg.eigvalsh(normalized)[-1])
    )
    scale = max(
        1.0,
        float(np.linalg.norm(original_shifted, ord=2)),
        abs(principal),
        abs(multiplier),
    )
    tolerance = 32.0 * np.finfo(float).eps * scale
    gauge_closed = bool(
        gauge_error <= tolerance and normalized_principal_error <= tolerance
    )
    resolvent_upper = float(1.0 / uniform_gap)
    derivative_bounds = _principal_derivative_bounds(embedding, uniform_gap)
    projector_bounds = _projector_derivative_bounds(embedding, uniform_gap)
    resolvent_closed = bool(
        math.isfinite(resolvent_upper)
        and resolvent_upper > 0.0
        and all(math.isfinite(value) and value > 0.0 for value in derivative_bounds)
        and all(math.isfinite(value) and value > 0.0 for value in projector_bounds)
    )
    closed = bool(gauge_closed and uniform_gap > 0.0 and resolvent_closed)
    return Chapter6WLCPrincipalGauge(
        dimension=len(matrix),
        lambda_effective=multiplier,
        principal_eigenvalue=principal,
        reduced_lambda=reduced_lambda,
        angular_spectral_gap=angular_gap,
        interaction_embedding=embedding,
        energy_radius=radius,
        field_radius=field_radius,
        uniform_angular_gap_lower=uniform_gap,
        reduced_resolvent_norm_upper=resolvent_upper,
        principal_derivative_upper_bounds=derivative_bounds,
        principal_projector_derivative_upper_bounds=projector_bounds,
        normalized_principal_eigenvalue_error=normalized_principal_error,
        gauge_identity_error=gauge_error,
        principal_gauge_identity_closed=gauge_closed,
        uniform_angular_gap_positive=uniform_gap > 0.0,
        reduced_resolvent_bound_closed=resolvent_closed,
        fixed_mass_tensor_certified=False,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_principal_gauge_closed"
            if closed
            else "chapter6_wlc_principal_gauge_not_closed"
        ),
    )
