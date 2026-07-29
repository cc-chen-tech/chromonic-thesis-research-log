#!/usr/bin/env python3
"""Transfer the baseline finite full-sphere atlas to exact retained Gaunts."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from chromonic.chapter5_wlc_arb_full_sphere_response import (
    evaluate_chapter5_wlc_arb_full_sphere_finite_atlas,
)
from chromonic.chapter5_wlc_exact_full_sphere import (
    Chapter5WLCExactRealGauntAtlas,
    Chapter5WLCExactRetainedAxialOperator,
    evaluate_chapter5_wlc_exact_real_gaunt_atlas,
    evaluate_chapter5_wlc_exact_retained_axial_operator,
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


CHAPTER5_EXACT_GAUNT_MAXIMUM_DEGREE = 12
CHAPTER5_EXACT_GAUNT_TRIAL_LOWER_RATIO = 0.4
CHAPTER5_EXACT_GAUNT_PRECISION_BITS = 128
CHAPTER5_EXACT_GAUNT_INPUT_ULPS = 1


@dataclass(frozen=True)
class Chapter5WLCArbExactGauntSource:
    """One exact-retained-coefficient response source and its provenance."""

    atlas: Any
    exact_gaunt_atlas: Chapter5WLCExactRealGauntAtlas | Any
    exact_operator: Chapter5WLCExactRetainedAxialOperator | Any
    field_coefficients: np.ndarray | Any
    lambda_effective: float
    activity_prefactor: float
    source_cache_signature: str
    source_maximum_degree: int
    activity_closed: bool
    activity_residual: float
    projected_field_residual: float
    quadrature_gaunt_maximum_defect: float
    molecular_density: float
    spectral_gap_lower: float


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a positive integer")
    integer = int(value)
    if integer <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def evaluate_chapter5_wlc_arb_exact_gaunt_source_configuration(
    *,
    maximum_degree: int,
    polar_quadrature_order: int,
    azimuthal_quadrature_order: int,
    precision_bits: int,
) -> Chapter5WLCArbExactGauntSource:
    """Evaluate one exact-Gaunt finite source at an explicit configuration."""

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
    minimum_polar, minimum_azimuthal = (
        chapter5_wlc_degree_shell_quadrature_requirements(maximum)
    )
    if polar < minimum_polar or azimuthal < minimum_azimuthal:
        raise ValueError(
            "quadrature schedule is insufficient for the represented degree"
        )
    cached = _load_source_cache(Path(DEFAULT_SOURCE_CACHE))
    source_maximum_degree = 2 * (cached.generator.shape[0] - 1)
    if source_maximum_degree != 400:
        raise ValueError("authoritative source cache must resolve degree 400")
    sphere = chapter6_full_sphere_quadrature(polar, azimuthal)
    quadrature_basis = chapter6_real_apolar_wlc_basis(
        maximum,
        sphere,
    )
    exact_gaunt = evaluate_chapter5_wlc_exact_real_gaunt_atlas(
        mode_degrees=quadrature_basis.mode_degrees,
        mode_orders=quadrature_basis.mode_orders,
        precision_bits=precision,
        input_ulps=CHAPTER5_EXACT_GAUNT_INPUT_ULPS,
    )
    exact_basis = replace(
        quadrature_basis,
        gaunt_tensors=exact_gaunt.midpoint_tensors,
    )
    field = np.zeros(len(exact_basis.mode_degrees) - 1)
    field[exact_basis.axisymmetric_indices[1:] - 1] = (
        -cached.generator[0, 1 : maximum // 2 + 1]
    )
    reduced = evaluate_chapter6_spherical_wlc_reduced_state(
        basis=exact_basis,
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
    exact_operator = evaluate_chapter5_wlc_exact_retained_axial_operator(
        mode_degrees=exact_basis.mode_degrees,
        mode_orders=exact_basis.mode_orders,
        field_coefficients=residual.state.field_coefficients,
        molecular_density=density,
        persistence_length=10.0,
        gaunt_atlas=exact_gaunt,
        precision_bits=precision,
        input_ulps=CHAPTER5_EXACT_GAUNT_INPUT_ULPS,
    )
    exact_dominant = float(
        np.linalg.eigvalsh(exact_operator.generator_midpoint)[-1]
    )
    exact_gap = float(residual.state.lambda_effective - exact_dominant)
    spectral_gap_lower = math.nextafter(0.99 * exact_gap, -math.inf)
    atlas = evaluate_chapter5_wlc_arb_full_sphere_finite_atlas(
        generator=exact_operator.generator_midpoint,
        gaunt_tensors=exact_gaunt.midpoint_tensors,
        mode_degrees=exact_basis.mode_degrees,
        mode_orders=exact_basis.mode_orders,
        field_coefficients=residual.state.field_coefficients,
        interaction_weights=exact_operator.interaction_weight_midpoints,
        lambda_effective=residual.state.lambda_effective,
        activity_prefactor=residual.state.population.amplitude,
        target_molecular_density=density,
        spectral_gap_lower=spectral_gap_lower,
        trial_lower_ratio=CHAPTER5_EXACT_GAUNT_TRIAL_LOWER_RATIO,
        length_cutoff=1,
        precision_bits=precision,
        exact_infinite_length=True,
    )
    source_field = np.asarray(
        residual.state.field_coefficients,
        dtype=float,
    ).copy()
    source_field.setflags(write=False)
    return Chapter5WLCArbExactGauntSource(
        atlas=atlas,
        exact_gaunt_atlas=exact_gaunt,
        exact_operator=exact_operator,
        field_coefficients=source_field,
        lambda_effective=float(residual.state.lambda_effective),
        activity_prefactor=float(residual.state.population.amplitude),
        source_cache_signature=_source_signature(cached),
        source_maximum_degree=source_maximum_degree,
        activity_closed=bool(reduced.activity_closed),
        activity_residual=float(abs(residual.activity_residual)),
        projected_field_residual=float(
            np.max(np.abs(residual.field_residuals))
        ),
        quadrature_gaunt_maximum_defect=float(
            np.max(
                np.abs(
                    exact_gaunt.midpoint_tensors
                    - quadrature_basis.gaunt_tensors
                )
            )
        ),
        molecular_density=density,
        spectral_gap_lower=spectral_gap_lower,
    )


def _evaluate_authoritative_source() -> Chapter5WLCArbExactGauntSource:
    return evaluate_chapter5_wlc_arb_exact_gaunt_source_configuration(
        maximum_degree=CHAPTER5_EXACT_GAUNT_MAXIMUM_DEGREE,
        polar_quadrature_order=32,
        azimuthal_quadrature_order=96,
        precision_bits=CHAPTER5_EXACT_GAUNT_PRECISION_BITS,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    source_evaluator: Callable[[], Chapter5WLCArbExactGauntSource] = (
        _evaluate_authoritative_source
    ),
) -> int:
    argparse.ArgumentParser().parse_args(argv)
    try:
        source = source_evaluator()
        atlas = source.atlas
        gaunt = source.exact_gaunt_atlas
        operator = source.exact_operator
    except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
        print(f"source_error={type(error).__name__}")
        print("first_failed_gate=exact_retained_source_evaluation")
        print("check=failed: exact retained full-sphere source unavailable")
        return 1

    for block, curvature in zip(
        atlas.response_blocks,
        atlas.curvature_certificates,
    ):
        selection_defect = max(
            block.generator_cross_order_defect,
            block.first_insertion_selection_defect,
        )
        print(
            f"m={block.signed_order:+d} "
            f"dimension={len(block.field_indices):d} "
            f"directions={block.direction_count:d} "
            f"interval_radius={block.maximum_interval_radius:.12g} "
            f"selection_defect={selection_defect:.12g} "
            "rotation_reduced_lower="
            f"{curvature.rotation_reduced_curvature_lower_bound:.12g} "
            f"closed={str(curvature.closed).lower()}"
        )

    source_closed = bool(
        isinstance(source.source_cache_signature, str)
        and len(source.source_cache_signature) == 64
        and source.source_maximum_degree == 400
        and np.asarray(source.field_coefficients, dtype=float).shape == (90,)
        and np.all(
            np.isfinite(
                np.asarray(source.field_coefficients, dtype=float)
            )
        )
        and math.isfinite(source.lambda_effective)
        and math.isfinite(source.activity_prefactor)
        and source.activity_prefactor > 0.0
        and source.activity_closed
        and math.isfinite(source.activity_residual)
        and 0.0 <= source.activity_residual < 1e-10
        and math.isfinite(source.projected_field_residual)
        and 0.0 <= source.projected_field_residual < 1e-5
        and math.isfinite(source.quadrature_gaunt_maximum_defect)
        and 0.0 <= source.quadrature_gaunt_maximum_defect < 1e-11
        and math.isfinite(source.molecular_density)
        and source.molecular_density > 0.0
        and math.isfinite(source.spectral_gap_lower)
        and source.spectral_gap_lower > 0.0
        and atlas.closed
        and atlas.finite_center_rotation_reduced_atlas_certified
        and atlas.trial_lower_ratio
        == CHAPTER5_EXACT_GAUNT_TRIAL_LOWER_RATIO
    )
    exact_gaunt_closed = bool(
        gaunt.closed
        and gaunt.maximum_degree == CHAPTER5_EXACT_GAUNT_MAXIMUM_DEGREE
        and gaunt.dimension == 91
        and gaunt.unique_coefficient_count == 129766
        and gaunt.every_exact_coefficient_enclosed
        and gaunt.exact_retained_gaunt_transferred
        and operator.closed
        and operator.every_generator_entry_enclosed
        and operator.every_interaction_weight_enclosed
        and operator.exact_retained_operator_transferred
    )
    claim_boundary_closed = bool(
        not atlas.exact_stationary_source_transferred
        and not atlas.exact_continuum_gaunt_transferred
        and not atlas.continuum_high_tail_enclosed
        and not atlas.continuum_coercivity
        and not operator.exact_stationary_source_transferred
        and not operator.continuum_high_tail_enclosed
        and not operator.continuum_coercivity
    )

    print(f"source_cache_signature={source.source_cache_signature}")
    print(f"source_maximum_degree={source.source_maximum_degree:d}")
    print(f"retained_maximum_degree={gaunt.maximum_degree:d}")
    print(f"retained_dimension={gaunt.dimension:d}")
    print(f"unique_gaunt_coefficients={gaunt.unique_coefficient_count:d}")
    print(
        "maximum_exact_gaunt_radius="
        f"{gaunt.maximum_exact_interval_radius:.12g}"
    )
    print(
        "maximum_gaunt_input_radius="
        f"{gaunt.maximum_binary64_input_radius:.12g}"
    )
    print(
        "quadrature_gaunt_maximum_defect="
        f"{source.quadrature_gaunt_maximum_defect:.12g}"
    )
    print(
        "maximum_generator_exact_radius="
        f"{operator.maximum_generator_exact_radius:.12g}"
    )
    print(
        "maximum_generator_input_radius="
        f"{operator.maximum_generator_input_radius:.12g}"
    )
    print(
        "maximum_weight_exact_radius="
        f"{operator.maximum_weight_exact_radius:.12g}"
    )
    print(
        "maximum_weight_input_radius="
        f"{operator.maximum_weight_input_radius:.12g}"
    )
    print(f"activity_residual={source.activity_residual:.12g}")
    print(f"lambda_effective={source.lambda_effective:.12g}")
    print(f"activity_prefactor={source.activity_prefactor:.12g}")
    print(
        f"projected_field_residual={source.projected_field_residual:.12g}"
    )
    print(f"spectral_gap_lower={source.spectral_gap_lower:.12g}")
    print(
        "finite_center_rotation_reduced_atlas_certified="
        f"{str(atlas.finite_center_rotation_reduced_atlas_certified).lower()}"
    )
    print(
        "exact_retained_gaunt_transferred="
        f"{str(gaunt.exact_retained_gaunt_transferred).lower()}"
    )
    print(
        "exact_retained_operator_transferred="
        f"{str(operator.exact_retained_operator_transferred).lower()}"
    )
    print(
        "exact_stationary_source_transferred="
        f"{str(operator.exact_stationary_source_transferred).lower()}"
    )
    print(
        "continuum_high_tail_enclosed="
        f"{str(operator.continuum_high_tail_enclosed).lower()}"
    )
    print(
        f"continuum_coercivity={str(operator.continuum_coercivity).lower()}"
    )
    if not source_closed:
        print("first_failed_gate=finite_response_atlas")
        print("check=failed: exact retained response atlas stayed open")
        return 1
    if not claim_boundary_closed:
        print("first_failed_gate=claim_boundary")
        print("check=failed: exact retained result exceeded its evidence")
        return 1
    if not exact_gaunt_closed:
        print("first_failed_gate=exact_retained_gaunt")
        print("check=failed: exact retained Gaunt transfer stayed open")
        return 1
    print("check=passed: exact retained full-sphere Gaunt transfer")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
