"""Rigorous source second-jet norms for the Chapter 6 Schur quartet."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Any, Sequence

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_symmetric_quadratic import (
    Chapter6SymmetricQuadraticFrame,
    evaluate_chapter6_arb_symmetric_quadratic_tensor_nd,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    _outward_float_upper,
)


@dataclass(frozen=True)
class Chapter6ArbScalarSecondJetNorm:
    """One scalar second jet in the exponential symmetric-jet norm."""

    dimension: int
    direction_count: int
    jet_radius: float
    constant_absolute_upper: float
    gradient_l2_upper: float
    hessian_frobenius_upper: float
    jet_norm_upper: float
    series_inverted: bool
    reference_series_subtracted: bool
    common_constant_intersection_enclosed: bool
    coordinate_gradient_enclosed: bool
    symmetric_hessian_enclosed: bool
    scalar_second_jet_norm_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.dimension > 0
            and self.direction_count >= self.dimension
            and self.jet_radius > 0.0
            and self.constant_absolute_upper >= 0.0
            and self.gradient_l2_upper >= 0.0
            and self.hessian_frobenius_upper >= 0.0
            and self.jet_norm_upper >= 0.0
            and self.common_constant_intersection_enclosed
            and self.coordinate_gradient_enclosed
            and self.symmetric_hessian_enclosed
            and self.scalar_second_jet_norm_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_arb_scalar_second_jet_norm_closed"
        )


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _inverse_scalar_series(
    coefficients: tuple[Any, Any, Any],
    arb: Any,
) -> tuple[Any, Any, Any]:
    if coefficients[0].contains(0):
        raise RuntimeError("scalar series constant term must exclude zero")
    inverse = [arb(1) / coefficients[0]]
    for order in range(1, 3):
        known = sum(
            (
                coefficients[index] * inverse[order - index]
                for index in range(1, order + 1)
            ),
            arb(0),
        )
        inverse.append(-known / coefficients[0])
    return tuple(inverse)


def _coordinate_axis_indices(
    frame: Chapter6SymmetricQuadraticFrame,
) -> tuple[tuple[int, int], ...]:
    result = []
    for axis in range(frame.dimension):
        matches = []
        for index, direction in enumerate(frame.directions):
            if (
                direction[axis] != 0
                and all(
                    coordinate == 0
                    for position, coordinate in enumerate(direction)
                    if position != axis
                )
            ):
                matches.append((index, 1 if direction[axis] > 0 else -1))
        if len(matches) != 1:
            raise ValueError(
                "quadratic frame must contain one pure direction per axis"
            )
        result.append(matches[0])
    return tuple(result)


def evaluate_chapter6_arb_scalar_second_jet_norm(
    directional_series: Sequence[Sequence[Any]],
    *,
    frame: Chapter6SymmetricQuadraticFrame,
    jet_radius: float,
    invert_series: bool = False,
    reference_directional_series: Sequence[Sequence[Any]] | None = None,
) -> Chapter6ArbScalarSecondJetNorm:
    """Reconstruct ``|J0| + tau |J1| + tau^2 |J2|/2`` from a frame."""

    if not isinstance(frame, Chapter6SymmetricQuadraticFrame):
        raise TypeError("frame must be a Chapter6SymmetricQuadraticFrame")
    if not frame.exact_frame_certified:
        raise ValueError("frame must be exact")
    if not isinstance(invert_series, bool):
        raise TypeError("invert_series must be a boolean")
    if invert_series and reference_directional_series is not None:
        raise ValueError(
            "series inversion and reference subtraction are separate modes"
        )
    tau = _positive_real(jet_radius, "jet_radius")
    arb, _, _ = _load_flint()
    raw = tuple(tuple(series) for series in directional_series)
    if len(raw) != frame.component_count or any(
        len(series) != 3 for series in raw
    ):
        raise ValueError(
            "directional_series must contain one order-two series per "
            "quadratic frame direction"
        )
    if any(
        not isinstance(value, arb) or not value.is_finite()
        for series in raw
        for value in series
    ):
        raise ValueError("every scalar series coefficient must be finite Arb")
    series = tuple(
        _inverse_scalar_series(values, arb) if invert_series else values
        for values in raw
    )
    reference_subtracted = reference_directional_series is not None
    if reference_subtracted:
        reference = tuple(
            tuple(values) for values in reference_directional_series
        )
        if len(reference) != frame.component_count or any(
            len(values) != 3 for values in reference
        ):
            raise ValueError(
                "reference_directional_series must match the quadratic frame"
            )
        if any(
            not isinstance(value, arb) or not value.is_finite()
            for values in reference
            for value in values
        ):
            raise ValueError(
                "every reference series coefficient must be finite Arb"
            )
        series = tuple(
            tuple(value - source for value, source in zip(values, source_values))
            for values, source_values in zip(series, reference)
        )

    constant = series[0][0]
    constants_intersect = True
    for values in series[1:]:
        constants_intersect = bool(
            constants_intersect and constant.overlaps(values[0])
        )
        if not constants_intersect:
            raise RuntimeError(
                "directional scalar-series constants do not overlap"
            )
        constant = constant.intersection(values[0])
    constant_upper_ball = arb(abs(constant).upper())
    constant_upper = _outward_float_upper(constant_upper_ball)

    gradient_squared = arb(0)
    for index, sign in _coordinate_axis_indices(frame):
        component = sign * series[index][1]
        component_upper = arb(abs(component).upper())
        gradient_squared += component_upper * component_upper
    gradient_upper_ball = gradient_squared.sqrt()
    gradient_upper = _outward_float_upper(gradient_upper_ball)

    hessian = evaluate_chapter6_arb_symmetric_quadratic_tensor_nd(
        tuple(2 * values[2] for values in series),
        frame=frame,
    )
    hessian_upper = hessian.frobenius_norm_upper_bound
    tau_ball = chapter6_enclose_binary64(tau)
    hessian_upper_ball = chapter6_enclose_binary64(hessian_upper)
    jet_upper_ball = (
        constant_upper_ball
        + tau_ball * gradient_upper_ball
        + tau_ball * tau_ball * hessian_upper_ball / 2
    )
    jet_upper = _outward_float_upper(jet_upper_ball)
    enclosed = bool(
        constants_intersect
        and hessian.closed
        and all(
            math.isfinite(value) and value >= 0.0
            for value in (
                constant_upper,
                gradient_upper,
                hessian_upper,
                jet_upper,
            )
        )
    )
    return Chapter6ArbScalarSecondJetNorm(
        dimension=frame.dimension,
        direction_count=frame.component_count,
        jet_radius=tau,
        constant_absolute_upper=constant_upper,
        gradient_l2_upper=gradient_upper,
        hessian_frobenius_upper=hessian_upper,
        jet_norm_upper=jet_upper,
        series_inverted=invert_series,
        reference_series_subtracted=reference_subtracted,
        common_constant_intersection_enclosed=constants_intersect,
        coordinate_gradient_enclosed=True,
        symmetric_hessian_enclosed=hessian.closed,
        scalar_second_jet_norm_enclosed=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_scalar_second_jet_norm_closed"
            if enclosed
            else "chapter6_arb_scalar_second_jet_norm_open"
        ),
    )
