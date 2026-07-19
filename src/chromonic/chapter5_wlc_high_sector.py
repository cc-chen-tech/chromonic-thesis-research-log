"""Retained-cutoff high-sector response bounds for Chapter 5."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
import math
from numbers import Integral

import numpy as np

from chromonic.chapter6_wlc_continuum_occupation import (
    Chapter6ContinuumOccupationBound,
)


@dataclass(frozen=True)
class Chapter5WLCHighSectorResponseBound:
    """Rescale one occupation cap to a declared retained angular cutoff."""

    occupation: Chapter6ContinuumOccupationBound
    source_maximum_degree: int
    retained_maximum_degree: int
    first_high_degree: int
    source_first_omitted_degree: int
    onsager_rescaling_exact_numerator: int
    onsager_rescaling_exact_denominator: int
    onsager_rescaling_upper: float
    response_bound: float
    reference_transfer_enclosed: bool
    high_sector_bound_closed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str


def evaluate_chapter5_wlc_high_sector_response(
    occupation: Chapter6ContinuumOccupationBound,
    *,
    retained_maximum_degree: int,
) -> Chapter5WLCHighSectorResponseBound:
    """Bound modes above ``retained_maximum_degree`` at the same source.

    The occupation calculation already bounds the common length-weighted
    marginal.  Only the largest Onsager eigenvalue in the high sector changes
    when the response split is moved, so the original contraction ratio can
    be rescaled without altering or truncating the stationary source.
    """

    if not isinstance(occupation, Chapter6ContinuumOccupationBound):
        raise TypeError("occupation has the wrong type")
    if isinstance(retained_maximum_degree, (bool, np.bool_)) or not isinstance(
        retained_maximum_degree,
        (Integral, np.integer),
    ):
        raise TypeError("retained_maximum_degree must be an even integer")
    retained = int(retained_maximum_degree)
    source_maximum = int(occupation.barta.source_maximum_degree)
    if retained < 2 or retained % 2 or retained > source_maximum:
        raise ValueError(
            "retained_maximum_degree must be even and inside the source basis"
        )
    first_high = retained + 2
    source_first = source_maximum + 2
    retained_index = first_high // 2
    source_index = source_first // 2
    exact_scale = Fraction(1, 1)
    for index in range(retained_index, source_index):
        recurrence = Fraction(
            4 * index * index - 1,
            4 * (index + 1) * (index + 2),
        )
        exact_scale /= recurrence
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        scale_decimal = Decimal(exact_scale.numerator) / Decimal(
            exact_scale.denominator
        )
        response_decimal = (
            Decimal.from_float(float(occupation.contraction_ratio))
            * scale_decimal
        )
    scale = math.nextafter(float(scale_decimal), math.inf)
    response = math.nextafter(float(response_decimal), math.inf)
    transfer_closed = bool(occupation.reference_transfer_enclosed)
    closed = bool(
        transfer_closed
        and math.isfinite(scale)
        and scale > 0.0
        and math.isfinite(response)
        and response > 0.0
    )
    return Chapter5WLCHighSectorResponseBound(
        occupation=occupation,
        source_maximum_degree=source_maximum,
        retained_maximum_degree=retained,
        first_high_degree=first_high,
        source_first_omitted_degree=source_first,
        onsager_rescaling_exact_numerator=exact_scale.numerator,
        onsager_rescaling_exact_denominator=exact_scale.denominator,
        onsager_rescaling_upper=scale,
        response_bound=response,
        reference_transfer_enclosed=transfer_closed,
        high_sector_bound_closed=closed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_high_sector_bound_closed"
            if closed
            else "chapter5_wlc_high_sector_bound_open"
        ),
    )
