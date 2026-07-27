"""Orthogonal one-high sector ledgers for the Chapter 6 WLC closure."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real


CHAPTER6_P12_PLUS_FINITE_DEGREES = tuple(range(12, 122, 2))


@dataclass(frozen=True)
class Chapter6P12PlusOneHighSector:
    finite_degrees: tuple[int, ...]
    finite_band_frobenius_upper: float
    insertion_degree_tail_frobenius_upper: float
    complete_frobenius_upper: float
    mixed_fourth_target: float
    target_margin_factor: float
    finite_degree_band_enclosed: bool
    insertion_degree_tail_enclosed: bool
    p12_plus_one_high_sector_enclosed: bool
    nonzero_high_base_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    full_sphere_enclosed: bool
    status: str


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _finite_degrees(values: object) -> tuple[int, ...]:
    try:
        raw = tuple(values)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError("finite_degrees must be a sequence") from error
    if any(
        isinstance(value, bool) or not isinstance(value, Integral)
        for value in raw
    ):
        raise TypeError("finite degrees must be even integers")
    degrees = tuple(int(value) for value in raw)
    if degrees != CHAPTER6_P12_PLUS_FINITE_DEGREES:
        raise ValueError(
            "finite degrees must contain every even degree P12 through P120"
        )
    return degrees


def _outward_l2_norm(values: tuple[float, ...]) -> float:
    squared = tuple(
        math.nextafter(value * value, math.inf)
        for value in values
    )
    total = math.nextafter(math.fsum(squared), math.inf)
    return math.nextafter(math.sqrt(total), math.inf)


def evaluate_chapter6_p12_plus_one_high_sector(
    *,
    finite_degrees: object,
    matched_finite_band_frobenius_uppers: object,
    insertion_degree_tail_frobenius_upper: float,
    mixed_fourth_target: float,
    every_finite_degree_enclosed: bool,
    insertion_degree_tail_enclosed: bool,
) -> Chapter6P12PlusOneHighSector:
    """Combine P12--P120 and P122+ insertion degrees in orthogonal norm."""

    degrees = _finite_degrees(finite_degrees)
    try:
        raw_uppers = tuple(
            matched_finite_band_frobenius_uppers  # type: ignore[arg-type]
        )
    except TypeError as error:
        raise TypeError(
            "matched finite-band bounds must be a sequence"
        ) from error
    if len(raw_uppers) != len(degrees):
        raise ValueError("finite-band bounds must match the finite degrees")
    uppers = tuple(
        _positive_real(value, "matched finite-band bound")
        for value in raw_uppers
    )
    tail = _positive_real(
        insertion_degree_tail_frobenius_upper,
        "insertion_degree_tail_frobenius_upper",
    )
    target = _positive_real(mixed_fourth_target, "mixed_fourth_target")
    if not isinstance(every_finite_degree_enclosed, bool):
        raise TypeError("every_finite_degree_enclosed must be boolean")
    if not isinstance(insertion_degree_tail_enclosed, bool):
        raise TypeError("insertion_degree_tail_enclosed must be boolean")

    finite_norm = _outward_l2_norm(uppers)
    complete = _outward_l2_norm((finite_norm, tail))
    enclosed = bool(
        every_finite_degree_enclosed
        and insertion_degree_tail_enclosed
        and complete < target
    )
    return Chapter6P12PlusOneHighSector(
        finite_degrees=degrees,
        finite_band_frobenius_upper=finite_norm,
        insertion_degree_tail_frobenius_upper=tail,
        complete_frobenius_upper=complete,
        mixed_fourth_target=target,
        target_margin_factor=target / complete,
        finite_degree_band_enclosed=every_finite_degree_enclosed,
        insertion_degree_tail_enclosed=insertion_degree_tail_enclosed,
        p12_plus_one_high_sector_enclosed=enclosed,
        nonzero_high_base_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        full_sphere_enclosed=False,
        status=(
            "chapter6_p12_plus_one_high_sector_closed"
            if enclosed
            else "chapter6_p12_plus_one_high_sector_open"
        ),
    )

