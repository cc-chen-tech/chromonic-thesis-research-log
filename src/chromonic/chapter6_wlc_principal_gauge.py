"""Principal-eigenvalue gauge and reduced-resolvent bounds for Chapter 6."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np

from chromonic.chapter6_interaction_tail import (
    Chapter6HighModeGeneratorEmbedding,
)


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
    projector_endpoint_derivatives: tuple[float, ...]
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


@dataclass(frozen=True)
class Chapter6WLCDimensionFreeTransverseBound:
    """Dimension-free complex-disk bound for the transverse semigroup."""

    uniform_spectral_gap_lower: float
    analytic_fraction: float
    complex_operator_radius: float
    projector_contour_radius: float
    resolvent_margin: float
    projector_leakage_upper: float
    semigroup_prefactor: float
    transverse_decay_rate: float
    dimension_free_semigroup_bound_closed: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.dimension_free_semigroup_bound_closed
            and not self.fixed_mass_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_wlc_dimension_free_transverse_bound_closed"
        )


@dataclass(frozen=True)
class Chapter6WLCModalPerturbationBudget:
    """Angular-gap budget for P8--L60 and continuum generator shifts."""

    high_mode_embedding: Chapter6HighModeGeneratorEmbedding
    source_angular_gap: float
    full_interaction_embedding: float
    energy_radius: float
    finite_high_field_radius_upper: float
    continuum_high_field_radius_upper: float
    total_high_field_radius_upper: float
    full_field_radius: float
    high_uniform_angular_gap_lower: float
    full_uniform_angular_gap_lower: float
    total_high_embedding_subordinate: bool
    orthogonal_high_mode_decomposition_closed: bool
    p8_l60_generator_embedding_certified: bool
    larger_than_l60_generator_tail_certified: bool
    angular_analytic_domain_certified: bool
    finite_low_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.high_mode_embedding.closed
            and self.total_high_embedding_subordinate
            and self.orthogonal_high_mode_decomposition_closed
            and self.p8_l60_generator_embedding_certified
            and self.larger_than_l60_generator_tail_certified
            and self.angular_analytic_domain_certified
            and not self.finite_low_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_wlc_modal_perturbation_budget_closed"
        )


@dataclass(frozen=True)
class Chapter6WLCOneHighPrincipalResponse:
    """Uniform principal/projector response with one aggregate high direction."""

    high_interaction_embedding: float
    full_interaction_embedding: float
    uniform_spectral_gap_lower: float
    mixed_fourth_response_target: float
    projector_derivative_upper_bounds: tuple[float, ...]
    principal_derivative_upper_bounds: tuple[float, ...]
    projector_fourth_budget_positive: bool
    principal_fourth_budget_positive: bool
    aggregate_high_response_certified: bool
    conditional_only: bool
    fixed_mass_tensor_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            len(self.projector_derivative_upper_bounds) == 4
            and len(self.principal_derivative_upper_bounds) == 4
            and self.projector_fourth_budget_positive
            and self.principal_fourth_budget_positive
            and self.aggregate_high_response_certified
            and self.conditional_only
            and not self.fixed_mass_tensor_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_wlc_one_high_principal_response_closed"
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


def chapter6_principal_projector_multilinear_bound(
    direction_operator_norms: object,
    spectral_gap: float,
) -> float:
    """Bound a mixed principal-projector derivative by a Riesz contour.

    A circle of radius half the spectral gap has resolvent norm at most
    ``2 / gap``.  Differentiating the Riesz projector produces every
    permutation of the supplied directions, hence the sharp contour
    majorant ``k! 2^k prod_i ||V_i|| / gap^k`` for ``1 <= k <= 4``.
    """

    if isinstance(direction_operator_norms, (str, bytes)):
        raise TypeError("direction_operator_norms must be a sequence")
    try:
        raw_norms = tuple(direction_operator_norms)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(
            "direction_operator_norms must be a sequence"
        ) from error
    if not 1 <= len(raw_norms) <= 4:
        raise ValueError(
            "direction_operator_norms must contain one through four values"
        )
    norms = []
    for index, value in enumerate(raw_norms):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(
                f"direction_operator_norms[{index}] must be nonnegative"
            )
        scalar = float(value)
        if not math.isfinite(scalar) or scalar < 0.0:
            raise ValueError(
                f"direction_operator_norms[{index}] must be nonnegative"
            )
        norms.append(scalar)
    gap = _positive_real(spectral_gap, "spectral_gap")
    order = len(norms)
    return float(
        math.factorial(order)
        * 2.0**order
        * math.prod(norms)
        / gap**order
    )


def evaluate_chapter6_wlc_one_high_principal_response(
    high_interaction_embedding: float,
    full_interaction_embedding: float,
    uniform_spectral_gap_lower: float,
    mixed_fourth_response_target: float,
) -> Chapter6WLCOneHighPrincipalResponse:
    """Bound every principal channel with one P8-or-higher insertion.

    The projector bounds use the optimized half-gap Riesz contour.  For the
    third and fourth principal derivatives, ``rank(D^m P)<=2^m`` transfers
    the second and third projector derivatives through trace duality.
    """

    high = _positive_real(
        high_interaction_embedding,
        "high_interaction_embedding",
    )
    full = _positive_real(
        full_interaction_embedding,
        "full_interaction_embedding",
    )
    gap = _positive_real(
        uniform_spectral_gap_lower,
        "uniform_spectral_gap_lower",
    )
    target = _positive_real(
        mixed_fourth_response_target,
        "mixed_fourth_response_target",
    )
    if high > full:
        raise ValueError(
            "full_interaction_embedding must dominate the high embedding"
        )
    projector = tuple(
        chapter6_principal_projector_multilinear_bound(
            (high,) + (full,) * (order - 1),
            gap,
        )
        for order in range(1, 5)
    )
    principal = (
        high,
        float(2.0 * high * full / gap),
        float(4.0 * full * projector[1]),
        float(8.0 * full * projector[2]),
    )
    projector_budget = bool(projector[3] < target)
    principal_budget = bool(principal[3] < target)
    certified = bool(
        all(math.isfinite(value) and value > 0.0 for value in projector)
        and all(math.isfinite(value) and value > 0.0 for value in principal)
        and projector_budget
        and principal_budget
    )
    return Chapter6WLCOneHighPrincipalResponse(
        high_interaction_embedding=high,
        full_interaction_embedding=full,
        uniform_spectral_gap_lower=gap,
        mixed_fourth_response_target=target,
        projector_derivative_upper_bounds=projector,
        principal_derivative_upper_bounds=principal,
        projector_fourth_budget_positive=projector_budget,
        principal_fourth_budget_positive=principal_budget,
        aggregate_high_response_certified=certified,
        conditional_only=True,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_one_high_principal_response_closed"
            if certified
            else "chapter6_wlc_one_high_principal_response_not_closed"
        ),
    )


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
    return tuple(
        chapter6_principal_projector_multilinear_bound(
            (direction_norm,) * order,
            spectral_gap,
        )
        for order in range(1, 5)
    )


def evaluate_chapter6_wlc_modal_perturbation_budget(
    high_mode_embedding: Chapter6HighModeGeneratorEmbedding,
    source_angular_gap: float,
    full_interaction_embedding: float,
    energy_radius: float,
) -> Chapter6WLCModalPerturbationBudget:
    """Transfer the high-mode energy split into one uniform angular domain.

    The finite and continuum high-mode coordinates are orthogonal in the
    interaction-energy norm. Their combined generator bound is therefore the
    square root of the sum of squared embeddings already enclosed by
    ``high_mode_embedding``. Weyl's inequality then lowers a simple angular
    spectral gap by at most twice the corresponding operator radius.
    """

    if not isinstance(
        high_mode_embedding,
        Chapter6HighModeGeneratorEmbedding,
    ):
        raise TypeError(
            "high_mode_embedding must be a "
            "Chapter6HighModeGeneratorEmbedding"
        )
    if not high_mode_embedding.closed:
        raise ValueError("high_mode_embedding must be closed")
    gap = _positive_real(source_angular_gap, "source_angular_gap")
    full_embedding = _positive_real(
        full_interaction_embedding,
        "full_interaction_embedding",
    )
    radius = _positive_real(energy_radius, "energy_radius")
    high = high_mode_embedding
    allowance = float(
        1024.0
        * np.finfo(float).eps
        * max(
            1.0,
            full_embedding**2,
            high.total_embedding_squared_upper,
        )
    )
    subordinate = bool(
        high.total_embedding_squared_upper
        <= full_embedding**2 + allowance
    )
    if not subordinate:
        raise ValueError(
            "full_interaction_embedding must dominate the high-mode embedding"
        )

    finite_radius = float(radius * high.finite_embedding_upper)
    continuum_radius = float(radius * high.continuum_embedding_upper)
    total_high_radius = float(radius * high.total_embedding_upper)
    full_radius = float(radius * full_embedding)
    high_gap = float(gap - 2.0 * total_high_radius)
    full_gap = float(gap - 2.0 * full_radius)
    if full_gap <= 0.0:
        raise ValueError("full operator ball exhausts the angular spectral gap")
    orthogonal_split = bool(
        high.decomposition_closed
        and high.total_embedding_squared_upper
        >= (
            high.finite_embedding_squared_upper
            + high.continuum_embedding_squared_upper
        )
        and total_high_radius <= full_radius + allowance
        and high_gap >= full_gap - allowance
    )
    finite_certified = bool(
        orthogonal_split
        and len(high.finite_degrees) > 0
        and int(high.finite_degrees[0]) == high.low_maximum_degree + 2
        and int(high.finite_degrees[-1]) == high.finite_maximum_degree
    )
    continuum_certified = bool(
        orthogonal_split
        and high.continuum_tail.closed
        and high.continuum_tail.maximum_degree
        == high.finite_maximum_degree
    )
    analytic_domain = bool(
        subordinate
        and orthogonal_split
        and finite_certified
        and continuum_certified
        and high_gap > 0.0
        and full_gap > 0.0
    )
    return Chapter6WLCModalPerturbationBudget(
        high_mode_embedding=high,
        source_angular_gap=gap,
        full_interaction_embedding=full_embedding,
        energy_radius=radius,
        finite_high_field_radius_upper=finite_radius,
        continuum_high_field_radius_upper=continuum_radius,
        total_high_field_radius_upper=total_high_radius,
        full_field_radius=full_radius,
        high_uniform_angular_gap_lower=high_gap,
        full_uniform_angular_gap_lower=full_gap,
        total_high_embedding_subordinate=subordinate,
        orthogonal_high_mode_decomposition_closed=orthogonal_split,
        p8_l60_generator_embedding_certified=finite_certified,
        larger_than_l60_generator_tail_certified=continuum_certified,
        angular_analytic_domain_certified=analytic_domain,
        finite_low_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_modal_perturbation_budget_closed"
            if analytic_domain
            else "chapter6_wlc_modal_perturbation_budget_not_closed"
        ),
    )


def _spectral_reduced_resolvent(
    eigenvectors: np.ndarray,
    inverse_gaps: np.ndarray,
) -> np.ndarray:
    """Assemble ``V diag(inverse_gaps) V.T`` without Accelerate matmul.

    NumPy 2 on macOS Accelerate can emit a false floating-point warning for
    the equivalent matrix-multiplication expression even when both operands
    and the result are finite.  ``np.dot`` follows the warning-safe path
    already used by the Chapter 5 similarity transforms.
    """

    vectors = np.asarray(eigenvectors, dtype=float)
    weights = np.asarray(inverse_gaps, dtype=float)
    if vectors.ndim != 2 or weights.ndim != 1:
        raise ValueError("eigenvectors and inverse_gaps have incompatible ranks")
    if vectors.shape[1] != len(weights):
        raise ValueError("inverse_gaps must match the eigenvector columns")
    if not np.all(np.isfinite(vectors)) or not np.all(np.isfinite(weights)):
        raise ValueError("spectral reduced-resolvent inputs must be finite")
    result = np.dot(vectors * weights[np.newaxis, :], vectors.T)
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("spectral reduced resolvent is not finite")
    return np.asarray(result, dtype=float)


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
    reduced_resolvent = _spectral_reduced_resolvent(
        eigenvectors,
        inverse_gaps,
    )

    vector_coefficients = [vector0]
    eigenvalue_coefficients = [principal]
    residuals = []
    gauge_errors = []
    for order in range(1, 5):
        coefficient = float(
            np.dot(
                vector0,
                np.dot(perturbation, vector_coefficients[order - 1]),
            )
        )
        eigenvalue_coefficients.append(coefficient)
        forcing = np.dot(perturbation, vector_coefficients[order - 1])
        for index in range(1, order):
            forcing -= (
                eigenvalue_coefficients[index]
                * vector_coefficients[order - index]
            )
        vector = np.asarray(np.dot(reduced_resolvent, forcing), dtype=float)
        vector_coefficients.append(vector)

        equation_residual = (
            np.dot(
                matrix - principal * np.eye(len(matrix)),
                vector,
            )
            + np.dot(perturbation, vector_coefficients[order - 1])
            - sum(
                eigenvalue_coefficients[index]
                * vector_coefficients[order - index]
                for index in range(1, order + 1)
            )
        )
        residuals.append(float(np.linalg.norm(equation_residual)))
        gauge_errors.append(abs(float(np.dot(vector0, vector))))

    direction_norm = float(np.linalg.norm(perturbation, ord=2))
    derivative_bounds = _principal_derivative_bounds(direction_norm, gap)
    derivatives = tuple(
        math.factorial(order) * eigenvalue_coefficients[order]
        for order in range(1, 5)
    )
    norm_coefficients = [
        sum(
            float(
                np.dot(
                    vector_coefficients[index],
                    vector_coefficients[order - index],
                )
            )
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
    projector_endpoint_derivatives = tuple(
        math.factorial(order)
        * float(projector_coefficients[order][0, 0])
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
                    np.dot(
                        projector_coefficients[index],
                        projector_coefficients[order - index],
                    )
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
                np.dot(matrix, projector_coefficients[order])
                + (
                    np.dot(
                        perturbation,
                        projector_coefficients[order - 1],
                    )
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
        projector_endpoint_derivatives=projector_endpoint_derivatives,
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


def evaluate_chapter6_wlc_dimension_free_transverse_bound(
    *,
    uniform_spectral_gap_lower: float,
    analytic_fraction: float,
) -> Chapter6WLCDimensionFreeTransverseBound:
    """Enclose a complex transverse semigroup without a rank factor.

    Let ``G`` be self-adjoint with a simple top eigenvalue and gap ``Delta``.
    On the complex perturbation disk ``||W|| <= a Delta``, the half-gap
    Riesz contour gives

    ``||P(W)-P(0)|| <= eta = 2a/(1-2a)``.

    Every vector in ``Ran(I-P(W))`` then has source-principal leakage at most
    ``eta``.  The numerical-range estimate for ``G+W-kappa(W)`` yields the
    dimension-independent decay

    ``gamma = Delta (1-eta^2-2a)``.

    A positive ``gamma`` is required.  Mixed derivatives are obtained below
    from a multivariate Cauchy polydisk with the same total operator radius.
    """

    gap = _positive_real(
        uniform_spectral_gap_lower,
        "uniform_spectral_gap_lower",
    )
    analytic = _open_unit_fraction(
        analytic_fraction,
        "analytic_fraction",
    )
    if analytic >= 0.25:
        raise ValueError(
            "analytic_fraction must be below one quarter for projector control"
        )
    complex_radius = float(analytic * gap)
    contour_radius = float(0.5 * gap)
    resolvent_margin = float((0.5 - analytic) * gap)
    leakage = float(2.0 * analytic / (1.0 - 2.0 * analytic))
    semigroup_prefactor = float(1.0 + leakage)
    decay = float(gap * (1.0 - leakage**2 - 2.0 * analytic))
    if decay <= 0.0:
        raise ValueError(
            "analytic_fraction must leave a positive transverse decay rate"
        )
    diagnostics = (
        complex_radius,
        contour_radius,
        resolvent_margin,
        leakage,
        semigroup_prefactor,
        decay,
    )
    closed = bool(
        0.0 < analytic < 0.25
        and 0.0 <= leakage < 1.0
        and all(math.isfinite(value) and value > 0.0 for value in diagnostics)
    )
    return Chapter6WLCDimensionFreeTransverseBound(
        uniform_spectral_gap_lower=gap,
        analytic_fraction=analytic,
        complex_operator_radius=complex_radius,
        projector_contour_radius=contour_radius,
        resolvent_margin=resolvent_margin,
        projector_leakage_upper=leakage,
        semigroup_prefactor=semigroup_prefactor,
        transverse_decay_rate=decay,
        dimension_free_semigroup_bound_closed=closed,
        fixed_mass_tensor_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_dimension_free_transverse_bound_closed"
            if closed
            else "chapter6_wlc_dimension_free_transverse_bound_not_closed"
        ),
    )


def chapter6_dimension_free_transverse_mixed_derivative_prefactor(
    certificate: Chapter6WLCDimensionFreeTransverseBound,
    direction_operator_norms: object,
) -> float:
    """Return the dimension-free prefactor for one mixed derivative."""

    if not isinstance(
        certificate,
        Chapter6WLCDimensionFreeTransverseBound,
    ):
        raise TypeError(
            "certificate must be a "
            "Chapter6WLCDimensionFreeTransverseBound"
        )
    if not certificate.closed:
        raise ValueError("certificate must be closed")
    if isinstance(direction_operator_norms, (str, bytes)):
        raise TypeError("direction_operator_norms must be a sequence")
    try:
        raw_norms = tuple(direction_operator_norms)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(
            "direction_operator_norms must be a sequence"
        ) from error
    if len(raw_norms) > 4:
        raise ValueError(
            "direction_operator_norms must contain zero through four values"
        )
    norms = []
    for index, value in enumerate(raw_norms):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(
                f"direction_operator_norms[{index}] must be nonnegative"
            )
        scalar = float(value)
        if not math.isfinite(scalar) or scalar < 0.0:
            raise ValueError(
                f"direction_operator_norms[{index}] must be nonnegative"
            )
        norms.append(scalar)
    order = len(norms)
    if order == 0:
        return certificate.semigroup_prefactor
    cauchy_scale = float(
        order
        / (
            certificate.analytic_fraction
            * certificate.uniform_spectral_gap_lower
        )
    )
    return float(
        certificate.semigroup_prefactor
        * cauchy_scale**order
        * math.prod(norms)
    )


def chapter6_dimension_free_transverse_mixed_derivative_bound(
    certificate: Chapter6WLCDimensionFreeTransverseBound,
    *,
    chain_length: int,
    direction_operator_norms: object,
) -> float:
    """Bound one mixed derivative of ``exp(n C)-P``."""

    if isinstance(chain_length, bool) or not isinstance(chain_length, int):
        raise TypeError("chain_length must be a positive integer")
    if chain_length <= 0:
        raise ValueError("chain_length must be a positive integer")
    prefactor = (
        chapter6_dimension_free_transverse_mixed_derivative_prefactor(
            certificate,
            direction_operator_norms,
        )
    )
    return float(
        prefactor
        * math.exp(-certificate.transverse_decay_rate * chain_length)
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
