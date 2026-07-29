#!/usr/bin/env python3
"""Certify the baseline L12 finite full-sphere WLC response atlas."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from chromonic.chapter5_wlc_arb_full_sphere_response import (
    Chapter5WLCArbFullSphereFiniteAtlas,
    evaluate_chapter5_wlc_arb_full_sphere_finite_atlas,
)
from chromonic.chapter5_wlc_degree_resolved_tail import (
    chapter5_wlc_degree_shell_quadrature_requirements,
)
from chromonic.chapter6_spherical_entropy import (
    chapter6_full_sphere_quadrature,
)
from chromonic.chapter6_spherical_wlc import (
    Chapter6SphericalWLCGeometry,
    chapter6_real_apolar_wlc_basis,
    evaluate_chapter6_spherical_wlc_reduced_state,
)
try:
    from scripts.run_chapter5_wlc_quartic_directions_l400 import (
        DEFAULT_SOURCE_CACHE,
        _load_source_cache,
        _source_signature,
    )
except ModuleNotFoundError:
    from run_chapter5_wlc_quartic_directions_l400 import (
        DEFAULT_SOURCE_CACHE,
        _load_source_cache,
        _source_signature,
    )


CHAPTER5_ARB_FULL_SPHERE_MAXIMUM_DEGREE = 12
CHAPTER5_ARB_FULL_SPHERE_POLAR_QUADRATURE_ORDER = 32
CHAPTER5_ARB_FULL_SPHERE_AZIMUTHAL_QUADRATURE_ORDER = 96
CHAPTER5_ARB_FULL_SPHERE_TRIAL_LOWER_RATIO = 0.4
CHAPTER5_ARB_FULL_SPHERE_PRECISION_BITS = 128


@dataclass(frozen=True)
class Chapter5WLCArbFiniteEvaluationProvenance:
    """Auditable finite-atlas evaluator configuration."""

    source_cache_signature: str
    source_maximum_degree: int
    requested_maximum_degree: int
    represented_maximum_degree: int
    polar_quadrature_order: int
    azimuthal_quadrature_order: int
    precision_bits: int
    signed_orders: tuple[int, ...]
    minimum_polar_quadrature_order: int
    minimum_azimuthal_quadrature_order: int
    quadrature_schedule_sufficient: bool
    evaluator_signature: str
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            len(self.source_cache_signature) == 64
            and self.source_maximum_degree >= self.represented_maximum_degree
            and self.requested_maximum_degree == self.represented_maximum_degree
            and self.polar_quadrature_order
            >= self.minimum_polar_quadrature_order
            and self.azimuthal_quadrature_order
            >= self.minimum_azimuthal_quadrature_order
            and self.quadrature_schedule_sufficient
            and self.signed_orders
            == tuple(
                range(
                    -self.represented_maximum_degree,
                    self.represented_maximum_degree + 1,
                )
            )
            and self.precision_bits >= 64
            and len(self.evaluator_signature) == 64
            and self.status
            == "chapter5_wlc_arb_finite_evaluation_provenance_closed"
        )


@dataclass(frozen=True)
class Chapter5WLCArbFiniteSource:
    atlas: Chapter5WLCArbFullSphereFiniteAtlas | Any
    provenance: Chapter5WLCArbFiniteEvaluationProvenance
    mode_degrees: np.ndarray | Any
    source_cache_signature: str
    source_maximum_degree: int
    activity_closed: bool
    activity_residual: float
    projected_field_residual: float
    molecular_density: float
    spectral_gap_lower: float

    @property
    def closed(self) -> bool:
        degrees = np.asarray(self.mode_degrees, dtype=int)
        return bool(
            self.provenance.closed
            and self.provenance.source_cache_signature
            == self.source_cache_signature
            and self.provenance.source_maximum_degree
            == self.source_maximum_degree
            and self.provenance.represented_maximum_degree
            == self.atlas.maximum_degree
            and self.provenance.signed_orders == self.atlas.signed_orders
            and degrees.ndim == 1
            and len(degrees) >= 2
            and int(np.max(degrees)) == self.atlas.maximum_degree
            and isinstance(self.source_cache_signature, str)
            and len(self.source_cache_signature) == 64
            and self.source_maximum_degree == 400
            and self.activity_closed
            and math.isfinite(self.activity_residual)
            and 0.0 <= self.activity_residual < 1e-10
            and math.isfinite(self.projected_field_residual)
            and 0.0 <= self.projected_field_residual < 1e-5
            and math.isfinite(self.molecular_density)
            and self.molecular_density > 0.0
            and math.isfinite(self.spectral_gap_lower)
            and self.spectral_gap_lower > 0.0
            and self.atlas.closed
        )


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a positive integer")
    integer = int(value)
    if integer <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def evaluate_chapter5_wlc_arb_finite_provenance(
    *,
    source_cache_signature: str,
    source_maximum_degree: int,
    requested_maximum_degree: int,
    represented_maximum_degree: int,
    polar_quadrature_order: int,
    azimuthal_quadrature_order: int,
    precision_bits: int,
    signed_orders: Sequence[int],
) -> Chapter5WLCArbFiniteEvaluationProvenance:
    """Bind the finite full-sphere evaluator to one exact configuration."""

    if (
        not isinstance(source_cache_signature, str)
        or len(source_cache_signature) != 64
        or any(character not in "0123456789abcdef" for character in source_cache_signature)
    ):
        raise ValueError("source_cache_signature must be a lowercase SHA-256")
    source_degree = _positive_integer(
        source_maximum_degree,
        "source_maximum_degree",
    )
    requested = _positive_integer(
        requested_maximum_degree,
        "requested_maximum_degree",
    )
    represented = _positive_integer(
        represented_maximum_degree,
        "represented_maximum_degree",
    )
    if requested % 2 or represented % 2:
        raise ValueError("requested and represented maximum degrees must be even")
    if represented != requested:
        raise ValueError(
            "represented maximum degree must equal the requested maximum degree"
        )
    if source_degree < represented:
        raise ValueError(
            "source maximum degree must not be below the represented degree"
        )
    polar = _positive_integer(
        polar_quadrature_order,
        "polar_quadrature_order",
    )
    azimuthal = _positive_integer(
        azimuthal_quadrature_order,
        "azimuthal_quadrature_order",
    )
    precision = _positive_integer(precision_bits, "precision_bits")
    if precision < 64:
        raise ValueError("precision_bits must be at least 64")
    try:
        orders = tuple(int(value) for value in signed_orders)
    except (TypeError, ValueError) as error:
        raise TypeError("signed_orders must be an integer sequence") from error
    expected_orders = tuple(range(-represented, represented + 1))
    if orders != expected_orders:
        raise ValueError(
            "signed_orders must contain each represented order exactly once"
        )

    minimum_polar, minimum_azimuthal = (
        chapter5_wlc_degree_shell_quadrature_requirements(represented)
    )
    quadrature_sufficient = bool(
        polar >= minimum_polar and azimuthal >= minimum_azimuthal
    )
    if not quadrature_sufficient:
        raise ValueError(
            "quadrature schedule is insufficient for the represented degree"
        )

    payload = {
        "source_cache_signature": source_cache_signature,
        "source_maximum_degree": source_degree,
        "requested_maximum_degree": requested,
        "represented_maximum_degree": represented,
        "polar_quadrature_order": polar,
        "azimuthal_quadrature_order": azimuthal,
        "precision_bits": precision,
        "signed_orders": orders,
        "minimum_polar_quadrature_order": minimum_polar,
        "minimum_azimuthal_quadrature_order": minimum_azimuthal,
    }
    signature = hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    ).hexdigest()
    return Chapter5WLCArbFiniteEvaluationProvenance(
        source_cache_signature=source_cache_signature,
        source_maximum_degree=source_degree,
        requested_maximum_degree=requested,
        represented_maximum_degree=represented,
        polar_quadrature_order=polar,
        azimuthal_quadrature_order=azimuthal,
        precision_bits=precision,
        signed_orders=orders,
        minimum_polar_quadrature_order=minimum_polar,
        minimum_azimuthal_quadrature_order=minimum_azimuthal,
        quadrature_schedule_sufficient=quadrature_sufficient,
        evaluator_signature=signature,
        status="chapter5_wlc_arb_finite_evaluation_provenance_closed",
    )


def evaluate_chapter5_wlc_arb_finite_source_configuration(
    *,
    maximum_degree: int,
    polar_quadrature_order: int,
    azimuthal_quadrature_order: int,
    precision_bits: int,
) -> Chapter5WLCArbFiniteSource:
    """Evaluate one explicitly requested full-sphere finite configuration."""

    maximum = _positive_integer(maximum_degree, "maximum_degree")
    polar = _positive_integer(
        polar_quadrature_order,
        "polar_quadrature_order",
    )
    azimuthal = _positive_integer(
        azimuthal_quadrature_order,
        "azimuthal_quadrature_order",
    )
    precision = _positive_integer(precision_bits, "precision_bits")
    if maximum % 2:
        raise ValueError("maximum_degree must be even")
    if precision < 64:
        raise ValueError("precision_bits must be at least 64")
    cached = _load_source_cache(Path(DEFAULT_SOURCE_CACHE))
    source_maximum_degree = 2 * (cached.generator.shape[0] - 1)
    if source_maximum_degree != 400:
        raise ValueError("authoritative source cache must resolve degree 400")
    sphere = chapter6_full_sphere_quadrature(
        polar,
        azimuthal,
    )
    basis = chapter6_real_apolar_wlc_basis(maximum, sphere)
    field = np.zeros(len(basis.mode_degrees) - 1)
    field[basis.axisymmetric_indices[1:] - 1] = (
        -cached.generator[0, 1 : maximum // 2 + 1]
    )
    reduced = evaluate_chapter6_spherical_wlc_reduced_state(
        basis=basis,
        molecular_density=cached.molecular_density,
        field_coefficients=field,
        beta=1.0,
        stacking_energy=0.0,
        geometry=Chapter6SphericalWLCGeometry(0.0, 0.0, 1.0),
        persistence_length=10.0,
        maier_saupe_strength=0.0,
        activity_tolerance=1e-13,
    )
    residual = reduced.result
    density = float(residual.state.target_molecular_density)
    weights = -2.0 * density * basis.onsager_eigenvalues[1:]
    exact_gap = float(
        residual.state.lambda_effective
        - residual.state.propagator.dominant_eigenvalue
    )
    spectral_gap_lower = math.nextafter(0.99 * exact_gap, -math.inf)
    atlas = evaluate_chapter5_wlc_arb_full_sphere_finite_atlas(
        generator=residual.state.propagator.generator,
        gaunt_tensors=basis.gaunt_tensors,
        mode_degrees=basis.mode_degrees,
        mode_orders=basis.mode_orders,
        field_coefficients=residual.state.field_coefficients,
        interaction_weights=weights,
        lambda_effective=residual.state.lambda_effective,
        activity_prefactor=residual.state.population.amplitude,
        target_molecular_density=density,
        spectral_gap_lower=spectral_gap_lower,
        trial_lower_ratio=CHAPTER5_ARB_FULL_SPHERE_TRIAL_LOWER_RATIO,
        length_cutoff=1,
        precision_bits=precision,
        exact_infinite_length=True,
    )
    source_signature = _source_signature(cached)
    provenance = evaluate_chapter5_wlc_arb_finite_provenance(
        source_cache_signature=source_signature,
        source_maximum_degree=source_maximum_degree,
        requested_maximum_degree=maximum,
        represented_maximum_degree=atlas.maximum_degree,
        polar_quadrature_order=polar,
        azimuthal_quadrature_order=azimuthal,
        precision_bits=precision,
        signed_orders=atlas.signed_orders,
    )
    mode_degrees = np.asarray(basis.mode_degrees, dtype=int).copy()
    mode_degrees.setflags(write=False)
    return Chapter5WLCArbFiniteSource(
        atlas=atlas,
        provenance=provenance,
        mode_degrees=mode_degrees,
        source_cache_signature=source_signature,
        source_maximum_degree=source_maximum_degree,
        activity_closed=bool(reduced.activity_closed),
        activity_residual=float(abs(residual.activity_residual)),
        projected_field_residual=float(
            np.max(np.abs(residual.field_residuals))
        ),
        molecular_density=density,
        spectral_gap_lower=spectral_gap_lower,
    )


def _evaluate_authoritative_source() -> Chapter5WLCArbFiniteSource:
    return evaluate_chapter5_wlc_arb_finite_source_configuration(
        maximum_degree=CHAPTER5_ARB_FULL_SPHERE_MAXIMUM_DEGREE,
        polar_quadrature_order=(
            CHAPTER5_ARB_FULL_SPHERE_POLAR_QUADRATURE_ORDER
        ),
        azimuthal_quadrature_order=(
            CHAPTER5_ARB_FULL_SPHERE_AZIMUTHAL_QUADRATURE_ORDER
        ),
        precision_bits=CHAPTER5_ARB_FULL_SPHERE_PRECISION_BITS,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    source_evaluator: Callable[[], Chapter5WLCArbFiniteSource] = (
        _evaluate_authoritative_source
    ),
) -> int:
    argparse.ArgumentParser().parse_args(argv)
    try:
        source = source_evaluator()
        atlas = source.atlas
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print("first_failed_gate=finite_atlas_evaluation")
        print("check=failed: finite full-sphere Arb atlas could not be evaluated")
        return 1

    for block, curvature in zip(
        atlas.response_blocks,
        atlas.curvature_certificates,
    ):
        selection_defect = max(
            block.generator_cross_order_defect,
            block.first_insertion_selection_defect,
        )
        proof = (
            "goldstone_trace_rayleigh"
            if abs(block.signed_order) == 1
            else "interval_ldlt"
        )
        print(
            f"m={block.signed_order:+d} "
            f"dimension={len(block.field_indices):d} "
            f"directions={block.direction_count:d} "
            f"interval_radius={block.maximum_interval_radius:.12g} "
            f"selection_defect={selection_defect:.12g} "
            "rotation_reduced_lower="
            f"{curvature.rotation_reduced_curvature_lower_bound:.12g} "
            f"proof={proof} "
            f"closed={str(curvature.closed).lower()}"
        )
    finite_source_closed = source.closed
    finite_atlas_closed = bool(
        atlas.closed
        and atlas.finite_center_rotation_reduced_atlas_certified
        and atlas.trial_lower_ratio
        == CHAPTER5_ARB_FULL_SPHERE_TRIAL_LOWER_RATIO
    )
    claim_boundary_closed = bool(
        not atlas.exact_stationary_source_transferred
        and not atlas.exact_continuum_gaunt_transferred
        and not atlas.continuum_high_tail_enclosed
        and not atlas.continuum_coercivity
    )
    print(f"maximum_degree={atlas.maximum_degree:d}")
    print(
        "requested_maximum_degree="
        f"{source.provenance.requested_maximum_degree:d}"
    )
    print(
        "represented_maximum_degree="
        f"{source.provenance.represented_maximum_degree:d}"
    )
    print(
        "polar_quadrature_order="
        f"{source.provenance.polar_quadrature_order:d}"
    )
    print(
        "azimuthal_quadrature_order="
        f"{source.provenance.azimuthal_quadrature_order:d}"
    )
    print(f"precision_bits={source.provenance.precision_bits:d}")
    print(
        "signed_orders="
        + ",".join(str(value) for value in source.provenance.signed_orders)
    )
    print(f"evaluator_signature={source.provenance.evaluator_signature}")
    print(f"signed_order_count={atlas.signed_order_count:d}")
    print(f"total_direction_count={atlas.total_direction_count:d}")
    print(f"source_cache_signature={source.source_cache_signature}")
    print(f"source_maximum_degree={source.source_maximum_degree:d}")
    print(f"activity_residual={source.activity_residual:.12g}")
    print(
        f"projected_field_residual={source.projected_field_residual:.12g}"
    )
    print(f"molecular_density={source.molecular_density:.12g}")
    print(f"spectral_gap_lower={source.spectral_gap_lower:.12g}")
    print(f"trial_rotation_reduced_lower={atlas.trial_lower_ratio:.12g}")
    print(f"maximum_interval_radius={atlas.maximum_interval_radius:.12g}")
    print(f"maximum_selection_defect={atlas.maximum_selection_defect:.12g}")
    print(
        "finite_center_rotation_reduced_atlas_certified="
        f"{str(atlas.finite_center_rotation_reduced_atlas_certified).lower()}"
    )
    print(
        "exact_stationary_source_transferred="
        f"{str(atlas.exact_stationary_source_transferred).lower()}"
    )
    print(
        "exact_continuum_gaunt_transferred="
        f"{str(atlas.exact_continuum_gaunt_transferred).lower()}"
    )
    print(
        "continuum_high_tail_enclosed="
        f"{str(atlas.continuum_high_tail_enclosed).lower()}"
    )
    print(f"continuum_coercivity={str(atlas.continuum_coercivity).lower()}")
    if not finite_source_closed:
        print("first_failed_gate=finite_source")
        print("check=failed: finite full-sphere source did not close")
        return 1
    if not finite_atlas_closed:
        print("first_failed_gate=finite_signed_order_atlas")
        print("check=failed: at least one finite signed-order block stayed open")
        return 1
    if not claim_boundary_closed:
        print("first_failed_gate=claim_boundary")
        print("check=failed: finite atlas was promoted beyond its evidence")
        return 1
    print("check=passed: finite full-sphere Arb atlas certified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
