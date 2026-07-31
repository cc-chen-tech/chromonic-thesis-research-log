"""Taylor transport of the Chapter 6 finite-band low-high cross block."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
import math
from numbers import Real

from chromonic.chapter6_wlc_finite_band_source_response import (
    CHAPTER6_FINITE_BAND_DEGREES,
)


CHAPTER6_FINITE_BAND_TAYLOR_GROUPS = (
    (10,),
    (12,),
    (14,),
    (16,),
    (18, 20),
    tuple(range(22, 32, 2)),
    tuple(range(32, 62, 2)),
    tuple(range(62, 122, 2)),
    tuple(range(122, 242, 2)),
)


@dataclass(frozen=True)
class Chapter6WLCFiniteBandCrossTaylor:
    """Uniform finite-band cross bound on the certified low-mode box."""

    support_groups: tuple[tuple[int, ...], ...]
    center_cross_upper: float
    third_tensor_upper: float
    fourth_tensor_upper: float
    low_box_euclidean_radius: float
    linear_increment_upper: float
    quadratic_remainder_upper: float
    taylor_cross_upper: float
    exact_finite_band_group_cover: bool
    center_cross_certified: bool
    third_tensor_certified: bool
    fourth_tensor_certified: bool
    authoritative_source_evaluated: bool
    finite_band_cross_taylor_certified: bool
    nonzero_high_correction_base: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.exact_finite_band_group_cover
            and self.center_cross_certified
            and self.third_tensor_certified
            and self.fourth_tensor_certified
            and self.authoritative_source_evaluated
            and self.finite_band_cross_taylor_certified
            and not self.nonzero_high_correction_base
            and not self.continuum_source
            and not self.continuum_coercivity
            and not self.full_sphere
            and self.status
            == "chapter6_finite_band_cross_taylor_closed"
        )


def _nonnegative_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite nonnegative real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real scalar")
    return scalar


def _positive_real(value: object, name: str) -> float:
    scalar = _nonnegative_real(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _boolean(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be boolean")
    return value


def _validated_groups(
    support_groups: object,
) -> tuple[tuple[int, ...], ...]:
    if isinstance(support_groups, (str, bytes)):
        raise TypeError("support_groups must be a sequence of sequences")
    try:
        raw_groups = tuple(support_groups)  # type: ignore[arg-type]
        groups = tuple(tuple(group) for group in raw_groups)
    except TypeError as error:
        raise TypeError(
            "support_groups must be a sequence of sequences"
        ) from error
    if not groups or any(not group for group in groups):
        raise ValueError("support_groups must be nonempty")
    flattened = tuple(degree for group in groups for degree in group)
    if flattened != CHAPTER6_FINITE_BAND_DEGREES:
        raise ValueError(
            "support groups must cover P10 through P240 exactly"
        )
    return groups


def _float_upper(value: Decimal) -> float:
    result = float(value)
    if Decimal.from_float(result) < value:
        result = math.nextafter(result, math.inf)
    return result


def evaluate_chapter6_wlc_finite_band_cross_taylor(
    *,
    support_groups: object,
    center_cross_upper: float,
    third_tensor_upper: float,
    fourth_tensor_upper: float,
    low_box_euclidean_radius: float,
    center_cross_certified: bool,
    third_tensor_certified: bool,
    fourth_tensor_certified: bool,
    authoritative_source_evaluated: bool,
) -> Chapter6WLCFiniteBandCrossTaylor:
    """Evaluate ``B(0) + ||D B|| R + ||D2 B|| R2 / 2`` outwardly."""

    groups = _validated_groups(support_groups)
    center = _nonnegative_real(center_cross_upper, "center_cross_upper")
    third = _nonnegative_real(third_tensor_upper, "third_tensor_upper")
    fourth = _nonnegative_real(fourth_tensor_upper, "fourth_tensor_upper")
    radius = _positive_real(
        low_box_euclidean_radius,
        "low_box_euclidean_radius",
    )
    center_closed = _boolean(
        center_cross_certified,
        "center_cross_certified",
    )
    third_closed = _boolean(
        third_tensor_certified,
        "third_tensor_certified",
    )
    fourth_closed = _boolean(
        fourth_tensor_certified,
        "fourth_tensor_certified",
    )
    authoritative = _boolean(
        authoritative_source_evaluated,
        "authoritative_source_evaluated",
    )

    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_CEILING
        center_decimal = Decimal.from_float(center)
        third_decimal = Decimal.from_float(third)
        fourth_decimal = Decimal.from_float(fourth)
        radius_decimal = Decimal.from_float(radius)
        linear = third_decimal * radius_decimal
        quadratic = (
            fourth_decimal * radius_decimal * radius_decimal / Decimal(2)
        )
        taylor = center_decimal + linear + quadratic
    linear_upper = _float_upper(linear)
    quadratic_upper = _float_upper(quadratic)
    taylor_upper = _float_upper(taylor)
    certified = bool(
        center_closed
        and third_closed
        and fourth_closed
        and authoritative
        and math.isfinite(taylor_upper)
    )
    return Chapter6WLCFiniteBandCrossTaylor(
        support_groups=groups,
        center_cross_upper=center,
        third_tensor_upper=third,
        fourth_tensor_upper=fourth,
        low_box_euclidean_radius=radius,
        linear_increment_upper=linear_upper,
        quadratic_remainder_upper=quadratic_upper,
        taylor_cross_upper=taylor_upper,
        exact_finite_band_group_cover=True,
        center_cross_certified=center_closed,
        third_tensor_certified=third_closed,
        fourth_tensor_certified=fourth_closed,
        authoritative_source_evaluated=authoritative,
        finite_band_cross_taylor_certified=certified,
        nonzero_high_correction_base=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        status=(
            "chapter6_finite_band_cross_taylor_closed"
            if certified
            else "chapter6_finite_band_cross_taylor_open"
        ),
    )
