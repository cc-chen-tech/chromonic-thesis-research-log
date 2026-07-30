"""Diffusion-weighted high-sector resolvent bounds for the Chapter 6 WLC."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_source_tail import (
    Chapter6ProjectedGeneratorIsolation,
    _axisymmetric_generator,
)


@dataclass(frozen=True)
class Chapter6ArbSymmetricSpectralUpper:
    """Arb enclosure of the largest eigenvalue of a binary64 matrix."""

    dimension: int
    precision_bits: int
    eigenvalue_count: int
    maximum_eigenvalue_upper_bound: float
    binary64_inputs_enclosed: bool
    every_eigenvalue_enclosed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.dimension > 0
            and self.eigenvalue_count == self.dimension
            and math.isfinite(self.maximum_eigenvalue_upper_bound)
            and self.binary64_inputs_enclosed
            and self.every_eigenvalue_enclosed
            and self.status
            == "chapter6_arb_symmetric_spectral_upper_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbSymmetricTopTwoEnclosure:
    """Arb enclosure separating the principal eigenvalue from the rest."""

    dimension: int
    precision_bits: int
    eigenvalue_count: int
    principal_eigenvalue_lower_bound: float
    principal_eigenvalue_upper_bound: float
    second_eigenvalue_upper_bound: float
    principal_separation_lower_bound: float
    binary64_inputs_enclosed: bool
    every_eigenvalue_enclosed: bool
    principal_eigenvalue_isolated: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.dimension >= 2
            and self.eigenvalue_count == self.dimension
            and self.principal_eigenvalue_lower_bound
            <= self.principal_eigenvalue_upper_bound
            and self.principal_separation_lower_bound > 0.0
            and self.binary64_inputs_enclosed
            and self.every_eigenvalue_enclosed
            and self.principal_eigenvalue_isolated
            and self.status
            == "chapter6_arb_symmetric_top_two_enclosure_closed"
        )


@dataclass(frozen=True)
class Chapter6WLCHighResolventBound:
    """Conditional Riesz-resolvent bound above one Legendre cutoff."""

    maximum_degree: int
    next_even_degree: int
    persistence_length: float
    diffusion_floor: float
    exact_gap_lower: float
    operator_ball_radius: float
    uniform_gap_lower: float
    contour_fraction: float
    contour_radius: float
    principal_eigenvalue_lower: float
    high_block_spectral_upper: float
    high_block_margin_lower: float
    low_high_coupling_norm_upper: float
    full_resolvent_norm_upper: float
    bare_high_resolvent_norm_upper: float
    high_row_resolvent_norm_upper: float
    high_projector_row_norm_upper: float
    diffusion_dominated: bool
    operator_ball_enclosed: bool
    high_block_resolvent_closed: bool
    conditional_only: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str
    finite_high_spectral_method: str
    finite_high_spectral_upper_certified: bool
    sharp_source_gap_consumed: bool = False

    @property
    def closed(self) -> bool:
        return bool(
            self.diffusion_dominated
            and self.operator_ball_enclosed
            and self.high_block_resolvent_closed
            and self.finite_high_spectral_upper_certified
            and self.conditional_only
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_wlc_high_resolvent_conditional"
        )


@dataclass(frozen=True)
class Chapter6WLCSharpSourceGap:
    """Sharp infinite-generator gap from a finite block and diffusion tail."""

    source_maximum_degree: int
    tail_split_degree: int
    finite_dimension: int
    persistence_length: float
    finite_principal_eigenvalue_lower_bound: float
    finite_second_eigenvalue_upper_bound: float
    tail_block_spectral_upper_bound: float
    finite_tail_cross_norm_upper: float
    known_source_second_eigenvalue_upper_bound: float
    known_source_gap_lower_bound: float
    source_potential_uncertainty: float
    exact_source_gap_lower_bound: float
    operator_ball_radius: float
    uniform_ball_gap_lower_bound: float
    finite_spectrum_certified: bool
    tail_block_enclosed: bool
    quadratic_cross_penalty_used: bool
    conditional_only: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.finite_spectrum_certified
            and self.tail_block_enclosed
            and self.quadratic_cross_penalty_used
            and self.known_source_gap_lower_bound > 0.0
            and self.exact_source_gap_lower_bound > 0.0
            and self.uniform_ball_gap_lower_bound > 0.0
            and self.conditional_only
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status == "chapter6_wlc_sharp_source_gap_conditional"
        )


def _contour_fraction(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("contour_fraction must be a finite real scalar")
    fraction = float(value)
    if not math.isfinite(fraction) or not 0.0 < fraction <= 0.5:
        raise ValueError("contour_fraction must lie in (0, 1/2]")
    return fraction


def _nonnegative_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite nonnegative real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real scalar")
    return scalar


def _even_degree(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a positive even integer")
    degree = int(value)
    if degree < 2 or degree % 2:
        raise ValueError(f"{name} must be a positive even integer")
    return degree


def _outward_rounding_allowance(values: np.ndarray) -> float:
    matrix = np.asarray(values, dtype=float)
    return float(
        4096.0
        * np.finfo(float).eps
        * max(1, matrix.size)
        * max(1.0, float(np.max(np.abs(matrix), initial=0.0)))
    )


def _gershgorin_spectral_upper(values: np.ndarray) -> float:
    matrix = np.asarray(values, dtype=float)
    diagonal = np.diag(matrix)
    rows = diagonal + np.sum(np.abs(matrix), axis=1) - np.abs(diagonal)
    upper = float(np.max(rows) + _outward_rounding_allowance(matrix))
    return math.nextafter(upper, math.inf)


def evaluate_chapter6_arb_symmetric_spectral_upper(
    values: object,
    precision_bits: int = 128,
) -> Chapter6ArbSymmetricSpectralUpper:
    """Enclose every eigenvalue and return the largest real upper endpoint."""

    matrix = np.asarray(values, dtype=float)
    if (
        matrix.ndim != 2
        or matrix.shape[0] == 0
        or matrix.shape[0] != matrix.shape[1]
        or np.any(~np.isfinite(matrix))
    ):
        raise ValueError("values must be a finite nonempty square matrix")
    if not np.array_equal(matrix, matrix.T):
        raise ValueError("values must be symmetric")
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, Integral)
        or int(precision_bits) < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    precision = int(precision_bits)
    _, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = precision
        enclosed = arb_mat(matrix.shape[0], matrix.shape[1])
        inputs_enclosed = True
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                ball = chapter6_enclose_binary64(matrix[row, column])
                enclosed[row, column] = ball
                inputs_enclosed = bool(
                    inputs_enclosed
                    and ball.contains(float(matrix[row, column]))
                )
        try:
            eigenvalues = tuple(enclosed.eig(multiple=True))
        except ValueError:
            # A repeated or tightly clustered eigenvalue need not be
            # individually isolatable. Interval Gershgorin rows still
            # enclose every real eigenvalue of every matrix in the input
            # balls and are decisive for the requested upper bound.
            row_uppers = []
            for row in range(matrix.shape[0]):
                disc = enclosed[row, row]
                for column in range(matrix.shape[1]):
                    if column != row:
                        disc += abs(enclosed[row, column])
                row_uppers.append(float(disc.upper()))
            eigenvalues = ()
            every_eigenvalue = bool(
                len(row_uppers) == matrix.shape[0]
                and all(math.isfinite(value) for value in row_uppers)
            )
            upper = math.nextafter(max(row_uppers), math.inf)
        else:
            every_eigenvalue = bool(
                len(eigenvalues) == matrix.shape[0]
                and all(
                    value.real.is_finite()
                    and value.imag.is_finite()
                    and value.imag.contains(0)
                    for value in eigenvalues
                )
            )
            if not every_eigenvalue:
                raise RuntimeError(
                    "Arb did not enclose every symmetric eigenvalue"
                )
            upper = max(float(value.real.upper()) for value in eigenvalues)
            upper = math.nextafter(upper, math.inf)
    finally:
        ctx.prec = previous
    closed = bool(inputs_enclosed and every_eigenvalue)
    return Chapter6ArbSymmetricSpectralUpper(
        dimension=matrix.shape[0],
        precision_bits=precision,
        eigenvalue_count=(
            len(eigenvalues) if eigenvalues else matrix.shape[0]
        ),
        maximum_eigenvalue_upper_bound=upper,
        binary64_inputs_enclosed=inputs_enclosed,
        every_eigenvalue_enclosed=every_eigenvalue,
        status=(
            "chapter6_arb_symmetric_spectral_upper_closed"
            if closed
            else "chapter6_arb_symmetric_spectral_upper_not_closed"
        ),
    )


def evaluate_chapter6_arb_symmetric_top_two_enclosure(
    values: object,
    precision_bits: int = 128,
) -> Chapter6ArbSymmetricTopTwoEnclosure:
    """Enclose the principal eigenvalue and the rest of a symmetric matrix."""

    matrix = np.asarray(values, dtype=float)
    if (
        matrix.ndim != 2
        or matrix.shape[0] < 2
        or matrix.shape[0] != matrix.shape[1]
        or np.any(~np.isfinite(matrix))
    ):
        raise ValueError(
            "values must be a finite square matrix of size at least two"
        )
    if not np.array_equal(matrix, matrix.T):
        raise ValueError("values must be symmetric")
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, Integral)
        or int(precision_bits) < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    precision = int(precision_bits)
    _, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = precision
        enclosed = arb_mat(matrix.shape[0], matrix.shape[1])
        inputs_enclosed = True
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                ball = chapter6_enclose_binary64(matrix[row, column])
                enclosed[row, column] = ball
                inputs_enclosed = bool(
                    inputs_enclosed
                    and ball.contains(float(matrix[row, column]))
                )
        eigenvalues = tuple(enclosed.eig())
        every_eigenvalue = bool(
            len(eigenvalues) == matrix.shape[0]
            and all(
                value.real.is_finite()
                and value.imag.is_finite()
                and value.imag.contains(0)
                for value in eigenvalues
            )
        )
        if not every_eigenvalue:
            raise RuntimeError("Arb did not enclose every symmetric eigenvalue")
        intervals = tuple(
            (
                math.nextafter(float(value.real.lower()), -math.inf),
                math.nextafter(float(value.real.upper()), math.inf),
            )
            for value in eigenvalues
        )
    finally:
        ctx.prec = previous

    principal_index = max(
        range(len(intervals)),
        key=lambda index: intervals[index][0],
    )
    principal_lower, principal_upper = intervals[principal_index]
    second_upper = max(
        upper
        for index, (_, upper) in enumerate(intervals)
        if index != principal_index
    )
    separation = math.nextafter(
        principal_lower - second_upper,
        -math.inf,
    )
    isolated = bool(separation > 0.0)
    closed = bool(
        inputs_enclosed
        and every_eigenvalue
        and isolated
    )
    return Chapter6ArbSymmetricTopTwoEnclosure(
        dimension=matrix.shape[0],
        precision_bits=precision,
        eigenvalue_count=len(eigenvalues),
        principal_eigenvalue_lower_bound=principal_lower,
        principal_eigenvalue_upper_bound=principal_upper,
        second_eigenvalue_upper_bound=second_upper,
        principal_separation_lower_bound=separation,
        binary64_inputs_enclosed=inputs_enclosed,
        every_eigenvalue_enclosed=every_eigenvalue,
        principal_eigenvalue_isolated=isolated,
        status=(
            "chapter6_arb_symmetric_top_two_enclosure_closed"
            if closed
            else "chapter6_arb_symmetric_top_two_enclosure_not_closed"
        ),
    )


def _induced_two_norm_upper(values: np.ndarray) -> float:
    matrix = np.asarray(values, dtype=float)
    if matrix.size == 0:
        return 0.0
    one = float(np.max(np.sum(np.abs(matrix), axis=0), initial=0.0))
    infinity = float(
        np.max(np.sum(np.abs(matrix), axis=1), initial=0.0)
    )
    upper = float(
        math.sqrt(one * infinity) + _outward_rounding_allowance(matrix)
    )
    return math.nextafter(upper, math.inf)


def evaluate_chapter6_wlc_sharp_source_gap(
    source_isolation: Chapter6ProjectedGeneratorIsolation,
    field_coefficients: object,
    tail_split_degree: int,
    operator_ball_radius: float = 0.0,
    precision_bits: int = 128,
) -> Chapter6WLCSharpSourceGap:
    """Replace the linear cross-block gap loss by a min-max block bound.

    For ``H=[[A,B*],[B,C]]`` with ``C<=c`` and second eigenvalue ``a2`` of
    ``A``, restrict the finite component to the orthogonal complement of the
    principal eigenvector of ``A``.  The min-max principle then gives

    ``lambda_2(H) <= lambda_max([[a2, ||B||], [||B||, c]])``.
    """

    if not isinstance(
        source_isolation,
        Chapter6ProjectedGeneratorIsolation,
    ):
        raise TypeError(
            "source_isolation must be a Chapter6ProjectedGeneratorIsolation"
        )
    if not source_isolation.closed:
        raise ValueError("source_isolation must be closed")
    source_degree = int(source_isolation.maximum_degree)
    split = _even_degree(tail_split_degree, "tail_split_degree")
    if split < source_degree:
        raise ValueError(
            "tail_split_degree must not be below the source cutoff"
        )
    ball_radius = _nonnegative_real(
        operator_ball_radius,
        "operator_ball_radius",
    )
    field = np.asarray(field_coefficients, dtype=float)
    if (
        field.shape != source_isolation.field_coefficients.shape
        or np.any(~np.isfinite(field))
        or not np.array_equal(field, source_isolation.field_coefficients)
    ):
        raise ValueError(
            "field_coefficients must exactly match the projected source"
        )

    extended_degree = split + source_degree
    extended_field = np.zeros(extended_degree // 2)
    extended_field[: len(field)] = field
    _, generator = _axisymmetric_generator(
        extended_degree,
        extended_field,
        source_isolation.persistence_length,
    )
    split_dimension = split // 2 + 1
    finite_block = generator[:split_dimension, :split_dimension]
    finite_spectrum = evaluate_chapter6_arb_symmetric_top_two_enclosure(
        finite_block,
        precision_bits=precision_bits,
    )
    if not finite_spectrum.closed:
        raise RuntimeError("finite source spectrum did not separate")
    tail_cross = generator[split_dimension:, :split_dimension]
    cross_norm = _induced_two_norm_upper(tail_cross)
    next_degree = split + 2
    tail_upper = math.nextafter(
        -next_degree
        * (next_degree + 1.0)
        / (2.0 * source_isolation.persistence_length)
        + source_isolation.projected_field_linf_bound,
        math.inf,
    )
    second_finite = (
        finite_spectrum.second_eigenvalue_upper_bound
    )
    second_infinite = math.nextafter(
        0.5
        * (
            second_finite
            + tail_upper
            + math.sqrt(
                (second_finite - tail_upper) ** 2
                + 4.0 * cross_norm**2
            )
        ),
        math.inf,
    )
    principal_lower = (
        finite_spectrum.principal_eigenvalue_lower_bound
    )
    known_gap = math.nextafter(
        principal_lower - second_infinite,
        -math.inf,
    )
    uncertainty = float(source_isolation.total_potential_uncertainty)
    exact_gap = math.nextafter(
        known_gap - 2.0 * uncertainty,
        -math.inf,
    )
    uniform_gap = math.nextafter(
        exact_gap - 2.0 * ball_radius,
        -math.inf,
    )
    tail_enclosed = bool(
        extended_degree >= split + source_degree
        and math.isfinite(tail_upper)
        and math.isfinite(cross_norm)
        and tail_upper < second_finite
    )
    quadratic = bool(
        second_infinite
        >= max(second_finite, tail_upper)
        and second_infinite
        <= max(second_finite, tail_upper) + cross_norm
    )
    closed = bool(
        finite_spectrum.closed
        and tail_enclosed
        and quadratic
        and known_gap > 0.0
        and exact_gap > 0.0
        and uniform_gap > 0.0
    )
    return Chapter6WLCSharpSourceGap(
        source_maximum_degree=source_degree,
        tail_split_degree=split,
        finite_dimension=split_dimension,
        persistence_length=float(source_isolation.persistence_length),
        finite_principal_eigenvalue_lower_bound=principal_lower,
        finite_second_eigenvalue_upper_bound=second_finite,
        tail_block_spectral_upper_bound=tail_upper,
        finite_tail_cross_norm_upper=cross_norm,
        known_source_second_eigenvalue_upper_bound=second_infinite,
        known_source_gap_lower_bound=known_gap,
        source_potential_uncertainty=uncertainty,
        exact_source_gap_lower_bound=exact_gap,
        operator_ball_radius=ball_radius,
        uniform_ball_gap_lower_bound=uniform_gap,
        finite_spectrum_certified=finite_spectrum.closed,
        tail_block_enclosed=tail_enclosed,
        quadratic_cross_penalty_used=quadratic,
        conditional_only=True,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_wlc_sharp_source_gap_conditional"
            if closed
            else "chapter6_wlc_sharp_source_gap_not_closed"
        ),
    )


def evaluate_chapter6_wlc_high_resolvent_bound(
    isolation: Chapter6ProjectedGeneratorIsolation,
    contour_fraction: float = 0.5,
    operator_ball_radius: float = 0.0,
) -> Chapter6WLCHighResolventBound:
    """Exploit rotational diffusion in the omitted angular sector.

    Write the exact transfer generator in low/high Legendre blocks at degree
    ``L``.  On the high block, rotational diffusion is at most

    ``-(L+2)(L+3)/(2 l_p)``.

    The projected field and the supplied source uncertainty then give an
    upper spectral bound for ``QGQ``.  On a Riesz circle around the exact
    principal eigenvalue, the high row of the full resolvent follows from

    ``Q R(z) = (z-QGQ)^(-1) [Q + QGP P R(z)]``.

    This is a conditional generator theorem: it consumes the source-tail and
    gap assumptions already recorded by ``isolation``.  It does not promote
    the nonlinear continuum source or its free-energy Hessian to certified
    status.
    """

    if not isinstance(isolation, Chapter6ProjectedGeneratorIsolation):
        raise TypeError(
            "isolation must be a Chapter6ProjectedGeneratorIsolation"
        )
    if not isolation.closed:
        raise ValueError("isolation must be closed")
    if not isolation.conditional_gap_positive:
        raise ValueError("isolation must have a positive conditional gap")
    fraction = _contour_fraction(contour_fraction)
    ball_radius = _nonnegative_real(
        operator_ball_radius,
        "operator_ball_radius",
    )

    maximum = int(isolation.maximum_degree)
    next_degree = maximum + 2
    persistence = float(isolation.persistence_length)
    diffusion_floor = float(
        next_degree * (next_degree + 1.0) / (2.0 * persistence)
    )
    exact_gap = float(isolation.conditional_exact_gap_lower_bound)
    uniform_gap = float(exact_gap - 2.0 * ball_radius)
    if uniform_gap <= 0.0:
        raise ValueError("operator ball exhausts the conditional spectral gap")
    radius = float(fraction * uniform_gap)
    spectral_distance = float(min(radius, uniform_gap - radius))
    if spectral_distance <= 0.0:
        raise ValueError("Riesz contour must remain inside the exact gap")

    uncertainty = float(isolation.total_potential_uncertainty)
    principal_lower = float(
        isolation.projected_top_eigenvalue - uncertainty - ball_radius
    )
    high_upper = float(
        isolation.high_block_upper_bound + uncertainty + ball_radius
    )
    high_margin = float(principal_lower - radius - high_upper)
    if not math.isfinite(high_margin) or high_margin <= 0.0:
        raise ValueError("the high-block margin must be positive")

    coupling = float(
        isolation.cross_block_operator_norm + uncertainty + ball_radius
    )
    full_resolvent = float(1.0 / spectral_distance)
    bare_high_resolvent = float(1.0 / high_margin)
    high_row_resolvent = float(
        bare_high_resolvent * (1.0 + coupling * full_resolvent)
    )
    high_projector_row = float(radius * high_row_resolvent)
    derived = (
        diffusion_floor,
        exact_gap,
        uniform_gap,
        ball_radius,
        radius,
        principal_lower,
        high_upper,
        high_margin,
        coupling,
        full_resolvent,
        bare_high_resolvent,
        high_row_resolvent,
        high_projector_row,
    )
    if any(not math.isfinite(value) for value in derived):
        raise ValueError("derived high-resolvent bounds must be finite")

    diffusion_dominated = bool(
        math.isclose(
            isolation.high_block_upper_bound,
            -diffusion_floor + isolation.projected_field_linf_bound,
            rel_tol=5e-14,
            abs_tol=5e-14,
        )
        and high_margin > 0.0
    )
    ball_enclosed = bool(
        uniform_gap > 0.0
        and math.isclose(
            uniform_gap,
            exact_gap - 2.0 * ball_radius,
            rel_tol=5e-15,
            abs_tol=5e-15,
        )
    )
    high_closed = bool(
        isolation.source_tail.closed
        and isolation.conditional_gap_positive
        and uniform_gap > radius > 0.0
        and spectral_distance > 0.0
        and coupling >= uncertainty >= 0.0
        and high_row_resolvent >= bare_high_resolvent
        and high_projector_row == radius * high_row_resolvent
    )
    status = (
        "chapter6_wlc_high_resolvent_conditional"
        if diffusion_dominated and high_closed
        else "chapter6_wlc_high_resolvent_not_closed"
    )
    return Chapter6WLCHighResolventBound(
        maximum_degree=maximum,
        next_even_degree=next_degree,
        persistence_length=persistence,
        diffusion_floor=diffusion_floor,
        exact_gap_lower=exact_gap,
        operator_ball_radius=ball_radius,
        uniform_gap_lower=uniform_gap,
        contour_fraction=fraction,
        contour_radius=radius,
        principal_eigenvalue_lower=principal_lower,
        high_block_spectral_upper=high_upper,
        high_block_margin_lower=high_margin,
        low_high_coupling_norm_upper=coupling,
        full_resolvent_norm_upper=full_resolvent,
        bare_high_resolvent_norm_upper=bare_high_resolvent,
        high_row_resolvent_norm_upper=high_row_resolvent,
        high_projector_row_norm_upper=high_projector_row,
        diffusion_dominated=diffusion_dominated,
        operator_ball_enclosed=ball_enclosed,
        high_block_resolvent_closed=high_closed,
        conditional_only=True,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=status,
        finite_high_spectral_method="diffusion",
        finite_high_spectral_upper_certified=True,
    )


def evaluate_chapter6_wlc_nested_high_resolvent_bound(
    source_isolation: Chapter6ProjectedGeneratorIsolation,
    low_maximum_degree: int,
    field_coefficients: object,
    tail_split_degree: int,
    contour_fraction: float = 0.5,
    operator_ball_radius: float = 0.0,
    finite_high_spectral_method: str = "gershgorin",
    sharp_source_gap: Chapter6WLCSharpSourceGap | None = None,
) -> Chapter6WLCHighResolventBound:
    """Keep known source modes exact inside a lower angular split.

    ``source_isolation`` encloses an infinite source around a finite field of
    degree ``F``.  For a lower projector ``P_J``, this routine retains the
    complete known field in a finite high block through degree ``K`` and only
    applies the diffusion tail bound above ``K``.  The requirement
    ``K>=F+J`` ensures that the exact low/high coupling has finite harmonic
    support.  A second extension through ``K+F`` captures the complete
    finite-high/tail coupling.

    The finite high block can be enclosed either by Gershgorin or by an Arb
    symmetric eigensolve; induced matrix-norm bounds control the remaining
    couplings.  The unknown source tail and the operator ball are then added
    in norm exactly as in ``evaluate_chapter6_wlc_high_resolvent_bound``.
    """

    if not isinstance(
        source_isolation,
        Chapter6ProjectedGeneratorIsolation,
    ):
        raise TypeError(
            "source_isolation must be a Chapter6ProjectedGeneratorIsolation"
        )
    if not source_isolation.closed:
        raise ValueError("source_isolation must be closed")
    if not source_isolation.conditional_gap_positive:
        raise ValueError(
            "source_isolation must have a positive conditional gap"
        )
    source_degree = int(source_isolation.maximum_degree)
    low = _even_degree(low_maximum_degree, "low_maximum_degree")
    if low >= source_degree:
        raise ValueError(
            "low_maximum_degree must be below the source cutoff"
        )
    split = _even_degree(tail_split_degree, "tail_split_degree")
    if split < source_degree + low:
        raise ValueError(
            "tail_split_degree must cover source plus low harmonic support"
        )
    field = np.asarray(field_coefficients, dtype=float)
    if (
        field.shape != (source_degree // 2,)
        or np.any(~np.isfinite(field))
    ):
        raise ValueError(
            "field_coefficients must match the source cutoff"
        )
    fraction = _contour_fraction(contour_fraction)
    ball_radius = _nonnegative_real(
        operator_ball_radius,
        "operator_ball_radius",
    )
    if sharp_source_gap is not None:
        if not isinstance(sharp_source_gap, Chapter6WLCSharpSourceGap):
            raise TypeError(
                "sharp_source_gap must be a Chapter6WLCSharpSourceGap"
            )
        if not sharp_source_gap.closed:
            raise ValueError("sharp_source_gap must be closed")
        if (
            sharp_source_gap.source_maximum_degree != source_degree
            or not math.isclose(
                sharp_source_gap.persistence_length,
                source_isolation.persistence_length,
                rel_tol=0.0,
                abs_tol=1e-15,
            )
            or not math.isclose(
                sharp_source_gap.source_potential_uncertainty,
                source_isolation.total_potential_uncertainty,
                rel_tol=1e-12,
                abs_tol=1e-15,
            )
            or not math.isclose(
                sharp_source_gap.operator_ball_radius,
                ball_radius,
                rel_tol=0.0,
                abs_tol=1e-15,
            )
        ):
            raise ValueError(
                "sharp_source_gap does not match the source and operator ball"
            )
        if (
            sharp_source_gap.exact_source_gap_lower_bound
            + 1e-12
            < source_isolation.conditional_exact_gap_lower_bound
        ):
            raise ValueError(
                "sharp_source_gap must not weaken the source gap"
            )
    if not isinstance(finite_high_spectral_method, str):
        raise TypeError("finite_high_spectral_method must be a string")
    spectral_method = finite_high_spectral_method.strip().lower()
    if spectral_method not in {"gershgorin", "arb"}:
        raise ValueError(
            "finite_high_spectral_method must be gershgorin or arb"
        )

    extended_degree = split + source_degree
    extended_field = np.zeros(extended_degree // 2)
    extended_field[: len(field)] = field
    _, generator = _axisymmetric_generator(
        extended_degree,
        extended_field,
        source_isolation.persistence_length,
    )
    low_dimension = low // 2 + 1
    split_dimension = split // 2 + 1
    finite_high = generator[
        low_dimension:split_dimension,
        low_dimension:split_dimension,
    ]
    if spectral_method == "arb":
        spectral_certificate = (
            evaluate_chapter6_arb_symmetric_spectral_upper(finite_high)
        )
        if not spectral_certificate.closed:
            raise RuntimeError("finite-high Arb spectrum did not close")
        finite_upper = (
            spectral_certificate.maximum_eigenvalue_upper_bound
        )
        finite_spectral_certified = True
    else:
        finite_upper = _gershgorin_spectral_upper(finite_high)
        finite_spectral_certified = True
    tail_cross = generator[
        split_dimension:,
        low_dimension:split_dimension,
    ]
    tail_cross_norm = _induced_two_norm_upper(tail_cross)
    next_tail_degree = split + 2
    tail_upper = float(
        -next_tail_degree
        * (next_tail_degree + 1.0)
        / (2.0 * source_isolation.persistence_length)
        + source_isolation.projected_field_linf_bound
    )
    high_upper_base = float(
        0.5
        * (
            finite_upper
            + tail_upper
            + math.sqrt(
                (finite_upper - tail_upper) ** 2
                + 4.0 * tail_cross_norm**2
            )
        )
    )
    low_high_cross = generator[low_dimension:, :low_dimension]
    low_high_cross_norm = _induced_two_norm_upper(low_high_cross)

    source_gap = float(
        sharp_source_gap.exact_source_gap_lower_bound
        if sharp_source_gap is not None
        else source_isolation.conditional_exact_gap_lower_bound
    )
    uniform_gap = float(
        sharp_source_gap.uniform_ball_gap_lower_bound
        if sharp_source_gap is not None
        else source_gap - 2.0 * ball_radius
    )
    if uniform_gap <= 0.0:
        raise ValueError("operator ball exhausts the conditional spectral gap")
    radius = float(fraction * uniform_gap)
    spectral_distance = float(min(radius, uniform_gap - radius))
    if spectral_distance <= 0.0:
        raise ValueError("Riesz contour must remain inside the exact gap")
    uncertainty = float(source_isolation.total_potential_uncertainty)
    principal_lower = float(
        (
            sharp_source_gap.finite_principal_eigenvalue_lower_bound
            if sharp_source_gap is not None
            else source_isolation.projected_top_eigenvalue
        )
        - uncertainty
        - ball_radius
    )
    high_upper = float(high_upper_base + uncertainty + ball_radius)
    high_margin = float(principal_lower - radius - high_upper)
    if not math.isfinite(high_margin) or high_margin <= 0.0:
        raise ValueError("the nested high-block margin must be positive")
    coupling = float(low_high_cross_norm + uncertainty + ball_radius)
    full_resolvent = float(1.0 / spectral_distance)
    bare_high_resolvent = float(1.0 / high_margin)
    high_row_resolvent = float(
        bare_high_resolvent * (1.0 + coupling * full_resolvent)
    )
    high_projector_row = float(radius * high_row_resolvent)
    diffusion_floor = float(
        (low + 2)
        * (low + 3.0)
        / (2.0 * source_isolation.persistence_length)
    )
    field_upper = float(source_isolation.projected_field_linf_bound)
    allowance = _outward_rounding_allowance(generator)
    diffusion_dominated = bool(
        split >= source_degree + low
        and high_upper_base
        <= -diffusion_floor + field_upper + allowance
    )
    ball_enclosed = bool(
        uniform_gap > 0.0
        and math.isclose(
            uniform_gap,
            source_gap - 2.0 * ball_radius,
            rel_tol=5e-15,
            abs_tol=5e-15,
        )
    )
    high_closed = bool(
        source_isolation.source_tail.closed
        and diffusion_dominated
        and ball_enclosed
        and uniform_gap > radius > 0.0
        and high_margin > 0.0
        and coupling >= uncertainty >= 0.0
        and high_row_resolvent >= bare_high_resolvent
        and high_projector_row == radius * high_row_resolvent
    )
    status = (
        "chapter6_wlc_high_resolvent_conditional"
        if high_closed
        else "chapter6_wlc_high_resolvent_not_closed"
    )
    return Chapter6WLCHighResolventBound(
        maximum_degree=low,
        next_even_degree=low + 2,
        persistence_length=float(source_isolation.persistence_length),
        diffusion_floor=diffusion_floor,
        exact_gap_lower=source_gap,
        operator_ball_radius=ball_radius,
        uniform_gap_lower=uniform_gap,
        contour_fraction=fraction,
        contour_radius=radius,
        principal_eigenvalue_lower=principal_lower,
        high_block_spectral_upper=high_upper,
        high_block_margin_lower=high_margin,
        low_high_coupling_norm_upper=coupling,
        full_resolvent_norm_upper=full_resolvent,
        bare_high_resolvent_norm_upper=bare_high_resolvent,
        high_row_resolvent_norm_upper=high_row_resolvent,
        high_projector_row_norm_upper=high_projector_row,
        diffusion_dominated=diffusion_dominated,
        operator_ball_enclosed=ball_enclosed,
        high_block_resolvent_closed=high_closed,
        conditional_only=True,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=status,
        finite_high_spectral_method=spectral_method,
        finite_high_spectral_upper_certified=finite_spectral_certified,
        sharp_source_gap_consumed=sharp_source_gap is not None,
    )
