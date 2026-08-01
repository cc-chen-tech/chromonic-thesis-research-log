"""Stability diagnostics for simultaneous Onsager and Maier--Saupe order."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCBasis,
    Chapter6SphericalWLCGeometry,
    Chapter6SphericalWLCPhaseResidual,
    evaluate_chapter6_spherical_wlc_isotropic_state,
    evaluate_chapter6_spherical_wlc_reduced_hessian,
)


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=float, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class CombinedInteractionControls:
    """Independent strengths of the two orientational mechanisms."""

    onsager_scale: float
    maier_saupe_strength: float

    def __post_init__(self) -> None:
        values = (float(self.onsager_scale), float(self.maier_saupe_strength))
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ValueError("interaction controls must be finite and nonnegative")
        object.__setattr__(self, "onsager_scale", values[0])
        object.__setattr__(self, "maier_saupe_strength", values[1])


@dataclass(frozen=True)
class MechanismSoftening:
    """Isotropic P2 curvature shifts obtained by paired ablations."""

    onsager_softening: float
    maier_saupe_softening: float
    maier_saupe_fraction: float


@dataclass(frozen=True)
class CombinedIsotropicStability:
    """Fixed-mass isotropic curvature diagnostics for one control point."""

    controls: CombinedInteractionControls
    molecular_density: float
    degrees: tuple[int, ...]
    minimum_curvatures: np.ndarray
    p2_curvature: float
    higher_degree_minimum: float
    hessian_step_difference: float
    hessian_step_sign_consistent: bool
    softening: MechanismSoftening
    locally_stable: bool
    source: Chapter6SphericalWLCPhaseResidual


@dataclass(frozen=True)
class CombinedSpinodalBracket:
    """First sampled positive-to-nonpositive isotropic P2 crossing."""

    controls: CombinedInteractionControls
    lower_density: float
    upper_density: float
    lower_curvature: float
    upper_curvature: float
    bracket_found: bool


def evaluate_mechanism_softening(
    combined_curvature: float,
    onsager_ablated_curvature: float,
    maier_saupe_ablated_curvature: float,
) -> MechanismSoftening:
    """Normalize the two signed softenings when both are nonnegative."""

    combined = float(combined_curvature)
    no_onsager = float(onsager_ablated_curvature)
    no_meanfield = float(maier_saupe_ablated_curvature)
    if any(not math.isfinite(value) for value in (combined, no_onsager, no_meanfield)):
        raise ValueError("curvatures must be finite")
    onsager = no_onsager - combined
    meanfield = no_meanfield - combined
    total = onsager + meanfield
    fraction = (
        meanfield / total
        if onsager >= 0.0 and meanfield >= 0.0 and total > 0.0
        else float("nan")
    )
    return MechanismSoftening(
        onsager_softening=onsager,
        maier_saupe_softening=meanfield,
        maier_saupe_fraction=fraction,
    )


def _isotropic_hessian_by_degree(
    basis: Chapter6SphericalWLCBasis,
    molecular_density: float,
    controls: CombinedInteractionControls,
    perturbation_size: float,
    beta: float,
    stacking_energy: float,
    persistence_length: float,
) -> tuple[Chapter6SphericalWLCPhaseResidual, tuple[int, ...], np.ndarray]:
    source = evaluate_chapter6_spherical_wlc_isotropic_state(
        basis=basis,
        molecular_density=molecular_density,
        beta=beta,
        stacking_energy=stacking_energy,
        geometry=Chapter6SphericalWLCGeometry(
            0.0,
            0.0,
            controls.onsager_scale,
        ),
        persistence_length=persistence_length,
        maier_saupe_strength=controls.maier_saupe_strength,
    )
    certificate = evaluate_chapter6_spherical_wlc_reduced_hessian(
        source,
        perturbation_size=perturbation_size,
    )
    mode_degrees = np.asarray(basis.mode_degrees[1:], dtype=int)
    degrees = tuple(int(value) for value in sorted(set(mode_degrees.tolist())))
    minima = np.array(
        [
            np.min(
                np.linalg.eigvalsh(
                    certificate.reduced_hessian[
                        np.ix_(mode_degrees == degree, mode_degrees == degree)
                    ]
                )
            )
            for degree in degrees
        ],
        dtype=float,
    )
    return source, degrees, minima


def evaluate_combined_isotropic_stability(
    basis: Chapter6SphericalWLCBasis,
    molecular_density: float,
    controls: CombinedInteractionControls,
    beta: float = 1.0,
    stacking_energy: float = 0.3,
    persistence_length: float = 10.0,
    perturbation_sizes: tuple[float, float] = (2e-4, 1e-4),
    curvature_tolerance: float = 2e-4,
) -> CombinedIsotropicStability:
    """Evaluate all retained isotropic even-degree curvature blocks."""

    if not isinstance(controls, CombinedInteractionControls):
        raise TypeError("controls must be CombinedInteractionControls")
    if len(perturbation_sizes) != 2:
        raise ValueError("perturbation_sizes must contain coarse and fine steps")
    coarse_step, fine_step = (float(value) for value in perturbation_sizes)
    if any(not math.isfinite(value) or value <= 0.0 for value in (coarse_step, fine_step)):
        raise ValueError("perturbation steps must be finite and positive")
    tolerance = float(curvature_tolerance)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("curvature_tolerance must be finite and nonnegative")

    _, coarse_degrees, coarse = _isotropic_hessian_by_degree(
        basis,
        molecular_density,
        controls,
        coarse_step,
        beta,
        stacking_energy,
        persistence_length,
    )
    source, degrees, fine = _isotropic_hessian_by_degree(
        basis,
        molecular_density,
        controls,
        fine_step,
        beta,
        stacking_energy,
        persistence_length,
    )
    if degrees != coarse_degrees or 2 not in degrees:
        raise ValueError("isotropic basis must contain a consistent degree-two block")
    p2_index = degrees.index(2)
    _, _, no_onsager = _isotropic_hessian_by_degree(
        basis,
        molecular_density,
        CombinedInteractionControls(0.0, controls.maier_saupe_strength),
        fine_step,
        beta,
        stacking_energy,
        persistence_length,
    )
    _, _, no_meanfield = _isotropic_hessian_by_degree(
        basis,
        molecular_density,
        CombinedInteractionControls(controls.onsager_scale, 0.0),
        fine_step,
        beta,
        stacking_energy,
        persistence_length,
    )
    softening = evaluate_mechanism_softening(
        combined_curvature=fine[p2_index],
        onsager_ablated_curvature=no_onsager[p2_index],
        maier_saupe_ablated_curvature=no_meanfield[p2_index],
    )
    stable_coarse = coarse >= -tolerance
    stable_fine = fine >= -tolerance
    sign_consistent = bool(np.array_equal(stable_coarse, stable_fine))
    higher = np.delete(fine, p2_index)
    return CombinedIsotropicStability(
        controls=controls,
        molecular_density=float(molecular_density),
        degrees=degrees,
        minimum_curvatures=_readonly(fine),
        p2_curvature=float(fine[p2_index]),
        higher_degree_minimum=float(np.min(higher)) if len(higher) else math.inf,
        hessian_step_difference=float(np.max(np.abs(coarse - fine))),
        hessian_step_sign_consistent=sign_consistent,
        softening=softening,
        locally_stable=bool(sign_consistent and np.all(stable_fine)),
        source=source,
    )


def scan_combined_isotropic_spinodal(
    basis: Chapter6SphericalWLCBasis,
    molecular_densities: np.ndarray,
    controls: CombinedInteractionControls,
    beta: float = 1.0,
    stacking_energy: float = 0.3,
    persistence_length: float = 10.0,
) -> CombinedSpinodalBracket:
    """Find the first adjacent sampled loss of isotropic P2 stability."""

    densities = np.asarray(molecular_densities, dtype=float)
    if (
        densities.ndim != 1
        or len(densities) < 2
        or np.any(~np.isfinite(densities))
        or np.any(densities <= 0.0)
        or np.any(np.diff(densities) <= 0.0)
    ):
        raise ValueError(
            "molecular_densities must be strictly increasing positive values"
        )
    curvatures = np.array(
        [
            evaluate_combined_isotropic_stability(
                basis=basis,
                molecular_density=float(density),
                controls=controls,
                beta=beta,
                stacking_energy=stacking_energy,
                persistence_length=persistence_length,
            ).p2_curvature
            for density in densities
        ],
        dtype=float,
    )
    for index in range(len(densities) - 1):
        if curvatures[index] > 0.0 and curvatures[index + 1] <= 0.0:
            return CombinedSpinodalBracket(
                controls=controls,
                lower_density=float(densities[index]),
                upper_density=float(densities[index + 1]),
                lower_curvature=float(curvatures[index]),
                upper_curvature=float(curvatures[index + 1]),
                bracket_found=True,
            )
    return CombinedSpinodalBracket(
        controls=controls,
        lower_density=math.nan,
        upper_density=math.nan,
        lower_curvature=math.nan,
        upper_curvature=math.nan,
        bracket_found=False,
    )
