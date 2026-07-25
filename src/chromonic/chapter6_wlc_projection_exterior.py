"""Marked block-norm majorants for Chapter 6 angular projection errors."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Any

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_correlated_response import (
    evaluate_chapter6_arb_correlated_one_high_jet,
)
from chromonic.chapter6_wlc_arb_symmetric_cubic import (
    Chapter6SymmetricCubicFrame,
)


@dataclass(frozen=True)
class Chapter6ArbProjectionExteriorOneHighJet:
    """One-high correlated response from paths that visit the omitted block."""

    precision_bits: int
    projected_spectral_upper: float
    exterior_spectral_upper: float
    base_cross_norm_upper: float
    marked_majorant_spectral_upper: float
    marked_majorant_gap_lower: float
    exterior_response_ball: Any
    exterior_response_upper: float
    marked_path_majorant_enclosed: bool
    finite_projection_error_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.marked_majorant_gap_lower > 0.0
            and self.exterior_response_upper >= 0.0
            and self.marked_path_majorant_enclosed
            and self.finite_projection_error_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_projection_exterior_one_high_jet_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbProjectionExteriorOneHighTensor:
    """Cubic reconstruction bound for one omitted angular block."""

    direction_count: int
    precision_bits: int
    directional_jets: tuple[Chapter6ArbProjectionExteriorOneHighJet, ...]
    fixed_slot_cubic_frobenius_upper: float
    embedded_fourth_frobenius_upper: float
    maximum_directional_exterior_upper: float
    every_directional_majorant_enclosed: bool
    finite_projection_error_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.direction_count == len(self.directional_jets)
            and self.fixed_slot_cubic_frobenius_upper >= 0.0
            and self.embedded_fourth_frobenius_upper
            >= 2.0 * self.fixed_slot_cubic_frobenius_upper
            and self.every_directional_majorant_enclosed
            and self.finite_projection_error_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_projection_exterior_one_high_tensor_closed"
        )


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real scalar")
    return scalar


def _nonnegative_real(value: object, name: str) -> float:
    scalar = _finite_real(value, name)
    if scalar < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return scalar


def _block_norm_matrix(value: object, name: str) -> tuple[float, ...]:
    try:
        rows = tuple(tuple(row) for row in value)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(f"{name} must be a two-by-two matrix") from error
    if len(rows) != 2 or any(len(row) != 2 for row in rows):
        raise ValueError(f"{name} must be a two-by-two matrix")
    return tuple(
        _nonnegative_real(entry, f"{name}[{row}][{column}]")
        for row, values in enumerate(rows)
        for column, entry in enumerate(values)
    )


def _marked_matrix(
    pp: Any,
    pq: Any,
    qp: Any,
    qq: Any,
    arb_mat: Any,
) -> Any:
    """Lift P/Q block bounds and remember whether a path has visited Q."""

    result = arb_mat(3, 3)
    result[0, 0] = pp
    result[1, 0] = qp
    result[1, 1] = qq
    result[1, 2] = qp
    result[2, 1] = pq
    result[2, 2] = pp
    return result


def evaluate_chapter6_arb_projection_exterior_one_high_jet(
    *,
    projected_spectral_upper: float,
    exterior_spectral_upper: float,
    base_cross_norm_upper: float,
    common_taylor_block_norms: object,
    high_block_norms: object,
    activity_prefactor: float,
    molecular_density: float,
    precision_bits: int = 128,
) -> Chapter6ArbProjectionExteriorOneHighJet:
    """Bound correlated paths that leave one finite angular projection.

    The base generator is split into projected and exterior blocks. The
    three-state comparison system represents projected paths before visiting
    the exterior block, exterior paths, and projected paths after a visit.
    Its ``(visited projected, unvisited projected)`` entry therefore contains
    every contribution that crosses the angular cutoff at least once.

    ``common_taylor_block_norms`` contains the block-norm matrices for Taylor
    orders one through three. These are coefficient bounds, not derivative
    bounds.
    """

    projected = _finite_real(
        projected_spectral_upper,
        "projected_spectral_upper",
    )
    exterior = _finite_real(
        exterior_spectral_upper,
        "exterior_spectral_upper",
    )
    cross = _nonnegative_real(
        base_cross_norm_upper,
        "base_cross_norm_upper",
    )
    activity = _nonnegative_real(activity_prefactor, "activity_prefactor")
    density = _finite_real(molecular_density, "molecular_density")
    if activity <= 0.0 or density <= 0.0:
        raise ValueError("activity_prefactor and molecular_density must be positive")
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    try:
        raw_common = tuple(common_taylor_block_norms)
    except TypeError as error:
        raise TypeError(
            "common_taylor_block_norms must contain three matrices"
        ) from error
    if len(raw_common) != 3:
        raise ValueError(
            "common_taylor_block_norms must contain orders one through three"
        )
    common = tuple(
        _block_norm_matrix(value, f"common_taylor_block_norms[{index}]")
        for index, value in enumerate(raw_common)
    )
    high = _block_norm_matrix(high_block_norms, "high_block_norms")

    discriminant = math.sqrt(
        (projected - exterior) ** 2 + 4.0 * cross**2
    )
    spectral_upper = math.nextafter(
        0.5 * (projected + exterior + discriminant),
        math.inf,
    )
    if spectral_upper >= 0.0:
        raise ValueError("the marked comparison semigroup must decay")
    gap = math.nextafter(-spectral_upper, 0.0)
    if gap <= 0.0:
        raise ValueError("the marked comparison gap must be positive")

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)
        base = _marked_matrix(
            chapter6_enclose_binary64(projected),
            chapter6_enclose_binary64(cross),
            chapter6_enclose_binary64(cross),
            chapter6_enclose_binary64(exterior),
            arb_mat,
        )
        common_blocks = [base]
        for pp, pq, qp, qq in common:
            common_blocks.append(
                _marked_matrix(
                    chapter6_enclose_binary64(pp),
                    chapter6_enclose_binary64(pq),
                    chapter6_enclose_binary64(qp),
                    chapter6_enclose_binary64(qq),
                    arb_mat,
                )
            )
        high_direction = _marked_matrix(
            *(chapter6_enclose_binary64(value) for value in high),
            arb_mat,
        )
        result = evaluate_chapter6_arb_correlated_one_high_jet(
            generator_coefficient_blocks=tuple(common_blocks),
            high_direction_ball=high_direction,
            activity_ball=chapter6_enclose_binary64(activity),
            molecular_density_ball=chapter6_enclose_binary64(density),
            spectral_gap_lower=gap,
            precision_bits=precision_bits,
            output_row=2,
            output_column=0,
        )
        response = result.normalized_one_high_third_derivative_ball
        upper = math.nextafter(float(abs(response).upper()), math.inf)
    finally:
        ctx.prec = previous

    enclosed = bool(
        result.closed
        and response.is_finite()
        and math.isfinite(upper)
        and upper >= 0.0
    )
    return Chapter6ArbProjectionExteriorOneHighJet(
        precision_bits=int(precision_bits),
        projected_spectral_upper=projected,
        exterior_spectral_upper=exterior,
        base_cross_norm_upper=cross,
        marked_majorant_spectral_upper=spectral_upper,
        marked_majorant_gap_lower=gap,
        exterior_response_ball=response,
        exterior_response_upper=upper,
        marked_path_majorant_enclosed=enclosed,
        finite_projection_error_certified=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_projection_exterior_one_high_jet_closed"
            if enclosed
            else "chapter6_arb_projection_exterior_one_high_jet_not_closed"
        ),
    )


def evaluate_chapter6_arb_projection_exterior_one_high_tensor(
    *,
    projected_spectral_upper: float,
    exterior_spectral_upper: float,
    base_cross_norm_upper: float,
    common_taylor_block_norm_families: object,
    high_block_norms: object,
    activity_prefactor: float,
    molecular_density: float,
    frame: Chapter6SymmetricCubicFrame,
    precision_bits: int = 128,
) -> Chapter6ArbProjectionExteriorOneHighTensor:
    """Reconstruct a cubic error tensor from marked directional bounds."""

    if not isinstance(frame, Chapter6SymmetricCubicFrame):
        raise TypeError("frame must be a Chapter6SymmetricCubicFrame")
    if not frame.exact_frame_certified:
        raise ValueError("frame must be exact")
    try:
        common_families = tuple(common_taylor_block_norm_families)
    except TypeError as error:
        raise TypeError(
            "common_taylor_block_norm_families must be a sequence"
        ) from error
    if len(common_families) != frame.component_count:
        raise ValueError(
            "common_taylor_block_norm_families must match the cubic frame"
        )

    jets = tuple(
        evaluate_chapter6_arb_projection_exterior_one_high_jet(
            projected_spectral_upper=projected_spectral_upper,
            exterior_spectral_upper=exterior_spectral_upper,
            base_cross_norm_upper=base_cross_norm_upper,
            common_taylor_block_norms=common,
            high_block_norms=high_block_norms,
            activity_prefactor=activity_prefactor,
            molecular_density=molecular_density,
            precision_bits=precision_bits,
        )
        for common in common_families
    )
    every_jet = bool(
        len(jets) == frame.component_count and all(jet.closed for jet in jets)
    )

    arb, _, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)
        homogeneous_uppers = tuple(
            chapter6_enclose_binary64(jet.exterior_response_upper)
            * arb(sum(entry * entry for entry in direction)).sqrt() ** 3
            for jet, direction in zip(jets, frame.directions)
        )
        component_uppers = []
        for inverse_row in frame.reconstruction_inverse:
            upper = arb(0)
            for coefficient, directional in zip(
                inverse_row,
                homogeneous_uppers,
            ):
                if coefficient.numerator:
                    upper += (
                        arb(abs(coefficient.numerator))
                        / arb(coefficient.denominator)
                        * directional
                    )
            component_uppers.append(upper)
        frobenius_squared = arb(0)
        for alpha, component in zip(
            frame.multi_indices,
            component_uppers,
        ):
            multiplicity = math.factorial(3) // math.prod(
                math.factorial(entry) for entry in alpha
            )
            frobenius_squared += multiplicity * component**2
        frobenius = math.nextafter(
            float(frobenius_squared.sqrt().upper()),
            math.inf,
        )
    finally:
        ctx.prec = previous

    embedded = math.nextafter(2.0 * frobenius, math.inf)
    maximum = math.nextafter(
        max(jet.exterior_response_upper for jet in jets),
        math.inf,
    )
    enclosed = bool(
        every_jet
        and math.isfinite(frobenius)
        and frobenius >= 0.0
        and math.isfinite(embedded)
        and embedded >= 2.0 * frobenius
        and math.isfinite(maximum)
        and maximum >= 0.0
    )
    return Chapter6ArbProjectionExteriorOneHighTensor(
        direction_count=frame.component_count,
        precision_bits=int(precision_bits),
        directional_jets=jets,
        fixed_slot_cubic_frobenius_upper=frobenius,
        embedded_fourth_frobenius_upper=embedded,
        maximum_directional_exterior_upper=maximum,
        every_directional_majorant_enclosed=every_jet,
        finite_projection_error_certified=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_projection_exterior_one_high_tensor_closed"
            if enclosed
            else "chapter6_arb_projection_exterior_one_high_tensor_not_closed"
        ),
    )
