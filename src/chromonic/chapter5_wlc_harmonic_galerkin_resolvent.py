"""Finite even-Legendre resolvent for the spherical harmonic WLC baseline."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from chromonic.chapter5_wlc import even_legendre_wlc_basis

__all__ = [
    "Chapter5WLCContinuumHarmonicResolvent",
    "Chapter5WLCHarmonicGalerkinQuadratureComparison",
    "Chapter5WLCHarmonicGalerkinPath",
    "Chapter5WLCHarmonicGalerkinPathRow",
    "Chapter5WLCHarmonicGalerkinResolvent",
    "chapter5_wlc_harmonic_galerkin_evidence_status",
    "chapter5_wlc_continuum_harmonic_resolvent",
    "compare_chapter5_wlc_harmonic_galerkin_quadrature",
    "evaluate_chapter5_wlc_harmonic_galerkin_path",
    "evaluate_chapter5_wlc_harmonic_galerkin_resolvent",
    "harmonic_galerkin_path_degree",
]


@dataclass(frozen=True)
class Chapter5WLCContinuumHarmonicResolvent:
    """Exact radial harmonic reduced-resolvent reference."""

    reduced_resolvent_constant: float
    evidence_label: str
    status: str


@dataclass(frozen=True)
class Chapter5WLCHarmonicGalerkinResolvent:
    """Exact finite-matrix harmonic-Galerkin resolvent certificate."""

    localization_parameter: float
    maximum_degree: int
    quadrature_points: int
    source_state_count: int
    dominant_index: int
    theta_squared_matrix: np.ndarray
    generator: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    top_two_spacing: float
    dominant_projection_squared: float
    reduced_resolvent_constant: float
    harmonic_resolvent_constant: float
    harmonic_resolvent_ratio: float
    source_parseval_defect: float
    generator_symmetry_defect: float
    eigenvector_orthogonality_defect: float
    eigenpair_residual: float
    matrix_budget: float
    identity_budget: float
    evidence_label: str
    status: str


@dataclass(frozen=True)
class Chapter5WLCHarmonicGalerkinQuadratureComparison:
    """Componentwise quadrature-refinement comparison."""

    localization_parameter: float
    maximum_degree: int
    lower_quadrature_points: int
    upper_quadrature_points: int
    tolerance: float
    lower: Chapter5WLCHarmonicGalerkinResolvent
    upper: Chapter5WLCHarmonicGalerkinResolvent
    matrix_difference: float
    spacing_difference: float
    projection_difference: float
    reduced_resolvent_difference: float
    status: str


@dataclass(frozen=True)
class Chapter5WLCHarmonicGalerkinPathRow:
    """One quadrature-certified cutoff-path point."""

    path_label: str
    localization_parameter: float
    cutoff_ratio: float
    maximum_degree: int
    comparison: Chapter5WLCHarmonicGalerkinQuadratureComparison
    status: str


@dataclass(frozen=True)
class Chapter5WLCHarmonicGalerkinPath:
    """Ordered finite path evidence, without a limit claim."""

    rows: tuple[Chapter5WLCHarmonicGalerkinPathRow, ...]
    evidence_label: str
    nonlinear_wlc_status: str
    status: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite positive real scalar")
    normalized = float(value)
    if not np.isfinite(normalized) or normalized <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return normalized


def _even_degree(value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError("maximum_degree must be an even integer at least 2")
    degree = int(value)
    if degree < 2 or degree % 2:
        raise ValueError("maximum_degree must be an even integer at least 2")
    return degree


def _quadrature_order(value: object, state_count: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError("quadrature_points must be an integer above the basis size")
    order = int(value)
    if order <= state_count:
        raise ValueError("quadrature_points must be an integer above the basis size")
    return order


def chapter5_wlc_continuum_harmonic_resolvent(
) -> Chapter5WLCContinuumHarmonicResolvent:
    """Return the exact radial harmonic ladder value ``sum n^-2``."""

    return Chapter5WLCContinuumHarmonicResolvent(
        reduced_resolvent_constant=float(np.pi**2 / 6.0),
        evidence_label="continuum_harmonic_theorem",
        status="closed",
    )


def chapter5_wlc_harmonic_galerkin_evidence_status(
    result: Chapter5WLCHarmonicGalerkinResolvent,
) -> str:
    """Recompute a finite harmonic-Galerkin certificate fail-closed."""

    if not isinstance(result, Chapter5WLCHarmonicGalerkinResolvent):
        raise TypeError("result must be a Chapter5WLCHarmonicGalerkinResolvent")
    scalars = (
        result.localization_parameter,
        result.top_two_spacing,
        result.dominant_projection_squared,
        result.reduced_resolvent_constant,
        result.harmonic_resolvent_constant,
        result.harmonic_resolvent_ratio,
        result.source_parseval_defect,
        result.generator_symmetry_defect,
        result.eigenvector_orthogonality_defect,
        result.eigenpair_residual,
        result.matrix_budget,
        result.identity_budget,
    )
    if any(not np.isfinite(value) for value in scalars):
        return "nonfinite"
    state_count = result.source_state_count
    matrices = (
        np.asarray(result.theta_squared_matrix, dtype=float),
        np.asarray(result.generator, dtype=float),
        np.asarray(result.eigenvectors, dtype=float),
    )
    eigenvalues = np.asarray(result.eigenvalues, dtype=float)
    if (
        state_count < 2
        or result.maximum_degree != 2 * (state_count - 1)
        or result.dominant_index != state_count - 1
        or eigenvalues.shape != (state_count,)
        or any(values.shape != (state_count, state_count) for values in matrices)
        or np.any(~np.isfinite(eigenvalues))
        or any(np.any(~np.isfinite(values)) for values in matrices)
    ):
        return "returned_data_not_closed"
    with np.errstate(over="ignore", invalid="ignore"):
        norms = tuple(float(np.linalg.norm(values)) for values in matrices)
        eigenvalue_norm = float(np.linalg.norm(eigenvalues))
    if any(not np.isfinite(value) for value in (*norms, eigenvalue_norm)):
        return "returned_data_not_closed"

    theta_squared, generator, eigenvectors = matrices
    try:
        quadrature_order = _quadrature_order(
            result.quadrature_points,
            state_count,
        )
        reconstructed_basis = even_legendre_wlc_basis(
            result.maximum_degree,
            quadrature_order,
        )
    except (TypeError, ValueError):
        return "returned_data_not_closed"
    reconstructed_theta_squared = np.einsum(
        "ix,jx,x,x->ij",
        reconstructed_basis.basis_values,
        reconstructed_basis.basis_values,
        np.arccos(reconstructed_basis.grid.nodes) ** 2,
        reconstructed_basis.grid.weights,
        optimize=True,
    )
    quadrature_residual = float(
        np.linalg.norm(theta_squared - reconstructed_theta_squared)
    )
    quadrature_tolerance = float(
        1024.0
        * np.finfo(float).eps
        * max(1, state_count**3)
        * max(1.0, np.linalg.norm(reconstructed_theta_squared))
    )
    if not np.isfinite(quadrature_residual) or not np.isfinite(
        quadrature_tolerance
    ):
        return "returned_data_not_closed"
    if quadrature_residual > quadrature_tolerance:
        return "derived_identity_not_closed"
    dominant = result.dominant_index
    gaps = eigenvalues[dominant] - eigenvalues[:dominant]
    projections = eigenvectors[0]
    if np.any(gaps <= 0.0) or projections[dominant] == 0.0:
        return "nonphysical"
    expected_spacing = float(gaps[-1])
    expected_projection = float(projections[dominant] ** 2)
    expected_kappa = float(
        expected_spacing**2
        * np.sum(projections[:dominant] ** 2 / gaps**2)
        / expected_projection
    )
    expected_harmonic = float(np.pi**2 / 6.0)
    expected_generator = np.diag(
        -0.5
        * np.arange(0, result.maximum_degree + 1, 2)
        * (np.arange(0, result.maximum_degree + 1, 2) + 1.0)
    ) - 0.5 * result.localization_parameter**2 * theta_squared
    actual_parseval_defect = float(abs(np.sum(projections**2) - 1.0))
    actual_symmetry_defect = float(
        np.linalg.norm(generator - generator.T, ord=2)
    )
    actual_orthogonality_defect = float(
        np.linalg.norm(
            np.einsum(
                "ki,kj->ij",
                eigenvectors,
                eigenvectors,
                optimize=False,
            )
            - np.eye(state_count),
            ord=2,
        )
    )
    actual_eigenpair_residual = float(
        np.linalg.norm(
            np.einsum(
                "ij,jk->ik",
                generator,
                eigenvectors,
                optimize=False,
            )
            - eigenvectors * eigenvalues[None, :],
            ord=2,
        )
    )
    actual_generator_residual = float(
        np.linalg.norm(generator - expected_generator)
    )
    base_tolerance = float(
        1024.0 * np.finfo(float).eps * max(1, state_count**3)
    )
    spacing_tolerance = base_tolerance * max(1.0, abs(expected_spacing))
    scalar_tolerance = base_tolerance * max(
        1.0,
        abs(expected_projection),
        abs(expected_kappa),
        abs(expected_harmonic),
    )
    matrix_tolerance = base_tolerance * max(1.0, norms[1], eigenvalue_norm)
    with np.errstate(over="ignore", invalid="ignore"):
        spacing_diagnostic = abs(result.top_two_spacing - expected_spacing)
        scalar_diagnostics = (
            abs(result.dominant_projection_squared - expected_projection),
            abs(result.reduced_resolvent_constant - expected_kappa),
            abs(result.harmonic_resolvent_constant - expected_harmonic),
            abs(
                result.harmonic_resolvent_ratio
                - expected_kappa / expected_harmonic
            ),
            abs(result.source_parseval_defect - actual_parseval_defect),
            abs(
                result.eigenvector_orthogonality_defect
                - actual_orthogonality_defect
            ),
        )
        matrix_diagnostics = (
            abs(result.generator_symmetry_defect - actual_symmetry_defect),
            abs(result.eigenpair_residual - actual_eigenpair_residual),
            actual_generator_residual,
        )
    tolerances = (base_tolerance, spacing_tolerance, scalar_tolerance, matrix_tolerance)
    diagnostics = (spacing_diagnostic, *scalar_diagnostics, *matrix_diagnostics)
    if any(not np.isfinite(value) for value in (*tolerances, *diagnostics)):
        return "returned_data_not_closed"
    if (
        spacing_diagnostic > spacing_tolerance
        or any(value > scalar_tolerance for value in scalar_diagnostics)
        or any(value > matrix_tolerance for value in matrix_diagnostics)
    ):
        return "derived_identity_not_closed"
    if result.status != "closed" or result.evidence_label != "finite_galerkin_certificate":
        return "source_not_closed"
    recomputed_matrix_budget = float(
        256.0
        * np.finfo(float).eps
        * max(1, state_count**3)
        * max(1.0, np.linalg.norm(generator, ord=2))
    )
    recomputed_identity_budget = float(
        256.0 * np.finfo(float).eps * max(1, state_count**3)
    )
    budget_tolerance = base_tolerance * max(
        1.0,
        recomputed_matrix_budget,
        recomputed_identity_budget,
    )
    if (
        abs(result.matrix_budget - recomputed_matrix_budget) > budget_tolerance
        or abs(result.identity_budget - recomputed_identity_budget)
        > budget_tolerance
    ):
        return "derived_identity_not_closed"
    if (
        actual_parseval_defect > recomputed_identity_budget
        or max(
            actual_symmetry_defect,
            actual_orthogonality_defect,
            actual_eigenpair_residual,
            actual_generator_residual,
        )
        > recomputed_matrix_budget
    ):
        return "source_not_closed"
    return "closed"


def compare_chapter5_wlc_harmonic_galerkin_quadrature(
    localization_parameter: float,
    maximum_degree: int,
    lower_quadrature_points: int,
    upper_quadrature_points: int,
    tolerance: float,
) -> Chapter5WLCHarmonicGalerkinQuadratureComparison:
    """Compare two quadrature orders component by component."""

    threshold = _positive_real(tolerance, "tolerance")
    if (
        isinstance(lower_quadrature_points, (bool, np.bool_))
        or isinstance(upper_quadrature_points, (bool, np.bool_))
        or not isinstance(lower_quadrature_points, Integral)
        or not isinstance(upper_quadrature_points, Integral)
        or int(upper_quadrature_points) <= int(lower_quadrature_points)
    ):
        raise ValueError("quadrature orders must be increasing integers")
    lower = evaluate_chapter5_wlc_harmonic_galerkin_resolvent(
        localization_parameter,
        maximum_degree,
        int(lower_quadrature_points),
    )
    upper = evaluate_chapter5_wlc_harmonic_galerkin_resolvent(
        localization_parameter,
        maximum_degree,
        int(upper_quadrature_points),
    )
    differences = (
        float(np.linalg.norm(lower.theta_squared_matrix - upper.theta_squared_matrix)),
        abs(lower.top_two_spacing - upper.top_two_spacing),
        abs(
            lower.dominant_projection_squared
            - upper.dominant_projection_squared
        ),
        abs(
            lower.reduced_resolvent_constant
            - upper.reduced_resolvent_constant
        ),
    )
    if any(not np.isfinite(value) for value in differences):
        status = "unresolved"
    else:
        status = "closed" if all(value <= threshold for value in differences) else "unresolved"
    return Chapter5WLCHarmonicGalerkinQuadratureComparison(
        localization_parameter=lower.localization_parameter,
        maximum_degree=lower.maximum_degree,
        lower_quadrature_points=lower.quadrature_points,
        upper_quadrature_points=upper.quadrature_points,
        tolerance=threshold,
        lower=lower,
        upper=upper,
        matrix_difference=differences[0],
        spacing_difference=differences[1],
        projection_difference=differences[2],
        reduced_resolvent_difference=differences[3],
        status=status,
    )


def harmonic_galerkin_path_degree(
    localization_parameter: float,
    cutoff_ratio: float,
) -> int:
    """Return the smallest even degree at least ``C sqrt(alpha)``."""

    alpha = _positive_real(localization_parameter, "localization_parameter")
    ratio = _positive_real(cutoff_ratio, "cutoff_ratio")
    return max(2, 2 * int(np.ceil(ratio * np.sqrt(alpha) / 2.0)))


def evaluate_chapter5_wlc_harmonic_galerkin_path(
    *,
    localization_parameters: tuple[float, ...],
    fixed_ratios: tuple[float, ...],
    include_growing_path: bool,
    quadrature_tolerance: float,
) -> Chapter5WLCHarmonicGalerkinPath:
    """Evaluate deterministic fixed and slowly growing cutoff paths."""

    if not localization_parameters or not fixed_ratios:
        raise ValueError("path controls must be nonempty")
    if not isinstance(include_growing_path, (bool, np.bool_)):
        raise TypeError("include_growing_path must be boolean")
    alphas = tuple(
        _positive_real(value, "localization_parameter")
        for value in localization_parameters
    )
    ratios = tuple(_positive_real(value, "cutoff_ratio") for value in fixed_ratios)
    threshold = _positive_real(quadrature_tolerance, "quadrature_tolerance")
    rows = []

    def append(label: str, alpha: float, ratio: float) -> None:
        degree = harmonic_galerkin_path_degree(alpha, ratio)
        lower_order = max(64, 2 * (degree + 1))
        comparison = compare_chapter5_wlc_harmonic_galerkin_quadrature(
            alpha,
            degree,
            lower_order,
            2 * lower_order,
            threshold,
        )
        rows.append(
            Chapter5WLCHarmonicGalerkinPathRow(
                path_label=label,
                localization_parameter=alpha,
                cutoff_ratio=ratio,
                maximum_degree=degree,
                comparison=comparison,
                status=comparison.status,
            )
        )

    for ratio in ratios:
        for alpha in alphas:
            append(f"fixed_C={ratio:g}", alpha, ratio)
    if include_growing_path:
        for alpha in alphas:
            ratio = float(np.sqrt(np.log(alpha)))
            append("growing_C=sqrt(log(alpha))", alpha, ratio)
    status = (
        "path_evidence_closed"
        if all(row.status == "closed" for row in rows)
        else "path_evidence_unresolved"
    )
    return Chapter5WLCHarmonicGalerkinPath(
        rows=tuple(rows),
        evidence_label="path_evidence",
        nonlinear_wlc_status="nonlinear_wlc_comparison_open",
        status=status,
    )


def evaluate_chapter5_wlc_harmonic_galerkin_resolvent(
    localization_parameter: float,
    maximum_degree: int,
    quadrature_points: int = 256,
) -> Chapter5WLCHarmonicGalerkinResolvent:
    """Evaluate one finite spherical harmonic-Galerkin certificate."""

    alpha = _positive_real(localization_parameter, "localization_parameter")
    degree = _even_degree(maximum_degree)
    state_count = degree // 2 + 1
    order = _quadrature_order(quadrature_points, state_count)
    basis = even_legendre_wlc_basis(degree, order)
    theta_squared = np.arccos(basis.grid.nodes) ** 2
    projected_theta_squared = np.einsum(
        "ix,jx,x,x->ij",
        basis.basis_values,
        basis.basis_values,
        theta_squared,
        basis.grid.weights,
        optimize=True,
    )
    diffusion = np.diag(-0.5 * basis.degrees * (basis.degrees + 1.0))
    generator = diffusion - 0.5 * alpha**2 * projected_theta_squared
    generator = 0.5 * (generator + generator.T)
    if any(
        np.any(~np.isfinite(values))
        for values in (projected_theta_squared, generator)
    ):
        raise ValueError("derived harmonic Galerkin matrices must be finite")

    try:
        eigenvalues, eigenvectors = np.linalg.eigh(generator)
    except np.linalg.LinAlgError as error:
        raise ValueError("harmonic Galerkin eigensystem did not converge") from error
    if np.any(~np.isfinite(eigenvalues)) or np.any(~np.isfinite(eigenvectors)):
        raise ValueError("derived harmonic Galerkin eigensystem must be finite")
    dominant = state_count - 1
    gaps = eigenvalues[dominant] - eigenvalues[:dominant]
    spacing = float(gaps[-1])
    projections = eigenvectors[0]
    dominant_projection_squared = float(projections[dominant] ** 2)
    if np.any(gaps <= 0.0) or spacing <= 0.0:
        raise ValueError("harmonic Galerkin dominant state must be spectrally isolated")
    if dominant_projection_squared <= 0.0:
        raise ValueError("harmonic Galerkin dominant source projection must be positive")

    reduced_constant = float(
        spacing**2
        * np.sum(projections[:dominant] ** 2 / gaps**2)
        / dominant_projection_squared
    )
    harmonic_constant = float(np.pi**2 / 6.0)
    source_parseval_defect = float(abs(np.sum(projections**2) - 1.0))
    generator_symmetry_defect = float(
        np.linalg.norm(generator - generator.T, ord=2)
    )
    eigenvector_orthogonality_defect = float(
        np.linalg.norm(
            np.einsum(
                "ki,kj->ij",
                eigenvectors,
                eigenvectors,
                optimize=False,
            )
            - np.eye(state_count),
            ord=2,
        )
    )
    eigenpair_residual = float(
        np.linalg.norm(
            np.einsum(
                "ij,jk->ik",
                generator,
                eigenvectors,
                optimize=False,
            )
            - eigenvectors * eigenvalues[None, :],
            ord=2,
        )
    )
    eps = np.finfo(float).eps
    matrix_budget = float(
        256.0
        * eps
        * max(1, state_count**3)
        * max(1.0, np.linalg.norm(generator, ord=2))
    )
    identity_budget = float(256.0 * eps * max(1, state_count**3))
    diagnostics = (
        reduced_constant,
        source_parseval_defect,
        generator_symmetry_defect,
        eigenvector_orthogonality_defect,
        eigenpair_residual,
        matrix_budget,
        identity_budget,
    )
    if any(not np.isfinite(value) for value in diagnostics):
        raise ValueError("derived harmonic Galerkin diagnostics must be finite")
    if source_parseval_defect > identity_budget:
        raise ValueError("harmonic Galerkin source Parseval identity did not close")
    if max(
        generator_symmetry_defect,
        eigenvector_orthogonality_defect,
        eigenpair_residual,
    ) > matrix_budget:
        raise ValueError("harmonic Galerkin matrix identities did not close")

    return Chapter5WLCHarmonicGalerkinResolvent(
        localization_parameter=alpha,
        maximum_degree=degree,
        quadrature_points=order,
        source_state_count=state_count,
        dominant_index=dominant,
        theta_squared_matrix=_readonly(projected_theta_squared),
        generator=_readonly(generator),
        eigenvalues=_readonly(eigenvalues),
        eigenvectors=_readonly(eigenvectors),
        top_two_spacing=spacing,
        dominant_projection_squared=dominant_projection_squared,
        reduced_resolvent_constant=reduced_constant,
        harmonic_resolvent_constant=harmonic_constant,
        harmonic_resolvent_ratio=float(reduced_constant / harmonic_constant),
        source_parseval_defect=source_parseval_defect,
        generator_symmetry_defect=generator_symmetry_defect,
        eigenvector_orthogonality_defect=eigenvector_orthogonality_defect,
        eigenpair_residual=eigenpair_residual,
        matrix_budget=matrix_budget,
        identity_budget=identity_budget,
        evidence_label="finite_galerkin_certificate",
        status="closed",
    )
