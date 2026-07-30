"""Continuum transfer and occupation bounds for the Chapter 6 WLC source."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter5_wlc_infinite import Chapter5WLCInfinitePhaseRoot
from chromonic.odf import onsager_legendre_eigenvalue


@dataclass(frozen=True)
class Chapter6BartaEigenvalueBound:
    """Continuum principal-eigenvalue upper bound from a positive trial."""

    source: Chapter5WLCInfinitePhaseRoot
    source_maximum_degree: int
    trial_parameter: float
    grid_points: int
    decimal_precision: int
    grid_nodes: np.ndarray
    trial_quotient_values: np.ndarray
    sampled_maximum: float
    field_absolute_bound: float
    field_derivative_bound: float
    trial_derivative_bound: float
    total_derivative_bound: float
    grid_lipschitz_allowance: float
    arithmetic_allowance: float
    eigenvalue_upper_bound: float
    closed: bool
    status: str


@dataclass(frozen=True)
class Chapter6HeatTraceBound:
    """Axisymmetric rotational heat-trace upper bound."""

    persistence_length: float
    smoothing_time: float
    terminal_degree: int
    decimal_precision: int
    summed_degrees: np.ndarray
    summands: np.ndarray
    partial_sum: float
    remainder_bound: float
    arithmetic_allowance: float
    trace_upper_bound: float
    closed: bool
    status: str


@dataclass(frozen=True)
class Chapter6ContinuumOccupationBound:
    """All-length continuum occupation cap for one shifted reference field."""

    source: Chapter5WLCInfinitePhaseRoot
    barta: Chapter6BartaEigenvalueBound
    heat_trace: Chapter6HeatTraceBound
    field_error_bound: float
    angular_excluded_scale: float
    activity_prefactor: float
    shifted_lambda_effective: float
    shifted_spectral_margin: float
    potential_upper_exponent: float
    smoothing_prefactor: float
    decay_prefactor: float
    switch_time: float
    tail_start_length: int
    finite_convolution_integrals: np.ndarray
    convolution_tail_constant: float
    geometric_first_moment: float
    geometric_second_moment: float
    finite_length_contribution: float
    infinite_tail_contribution: float
    arithmetic_allowance: float
    raw_occupation_cap: float
    molecular_density_lower_bound: float
    p2_density_cap: float
    contraction_threshold: float
    contraction_ratio: float
    reference_transfer_enclosed: bool
    low_projection_certified: bool
    source_specific_p2_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    closed: bool
    status: str

    @property
    def spectral_decay_rate(self) -> float:
        return self.shifted_spectral_margin


@dataclass(frozen=True)
class Chapter6ContinuumOccupationRadius:
    """Conditional low-field radius from the continuum occupation cap."""

    source: Chapter5WLCInfinitePhaseRoot
    source_tail_linf_bound: float
    angular_excluded_scale: float
    maximum_low_mode_error: float
    radius_tolerance: float
    normalizability_radius: float
    radius_lower_bound: float
    radius_upper_bound: float
    lower_contraction: float
    upper_contraction: float
    base_bound: Chapter6ContinuumOccupationBound
    lower_bound: Chapter6ContinuumOccupationBound
    upper_bound: Chapter6ContinuumOccupationBound
    reference_transfer_enclosed: bool
    low_projection_certified: bool
    source_specific_p2_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    radius_closed: bool
    status: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values).copy()
    result.setflags(write=False)
    return result


def _positive_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite positive real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return scalar


def _nonnegative_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite nonnegative real scalar")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative real scalar")
    return scalar


def _integer_at_least(value: object, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Integral, np.integer),
    ):
        raise TypeError(f"{name} must be an integer at least {minimum}")
    integer = int(value)
    if integer < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}")
    return integer


def _even_degree(value: object, name: str, minimum: int = 2) -> int:
    degree = _integer_at_least(value, name, minimum)
    if degree % 2:
        raise ValueError(f"{name} must be an even integer at least {minimum}")
    return degree


def _precision(value: object) -> int:
    return _integer_at_least(value, "decimal_precision", 30)


def _upper_float(value: Decimal) -> float:
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError("decimal upper bound could not be represented")
    return math.nextafter(scalar, math.inf)


def _lower_float(value: Decimal) -> float:
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError("decimal lower bound could not be represented")
    return math.nextafter(scalar, -math.inf)


def evaluate_chapter6_barta_eigenvalue_bound(
    root: Chapter5WLCInfinitePhaseRoot,
    trial_parameter: float = 4.5,
    grid_points: int = 20001,
    decimal_precision: int = 50,
) -> Chapter6BartaEigenvalueBound:
    """Enclose the continuum reference-generator principal eigenvalue."""

    if not isinstance(root, Chapter5WLCInfinitePhaseRoot):
        raise TypeError("root must be a Chapter5WLCInfinitePhaseRoot")
    if not root.converged:
        raise ValueError("root must be converged")
    trial_value = _positive_real(trial_parameter, "trial_parameter")
    point_count = _integer_at_least(grid_points, "grid_points", 3)
    precision = _precision(decimal_precision)
    state = root.result.state
    persistence = _positive_real(
        state.propagator.persistence_length,
        "persistence_length",
    )
    degrees = np.asarray(state.basis.degrees[1:], dtype=int)
    field = np.asarray(state.field_coefficients, dtype=float)
    if field.shape != degrees.shape or np.any(~np.isfinite(field)):
        raise ValueError("source field and basis degrees must agree")
    maximum_degree = int(state.basis.maximum_degree)
    nodes = np.linspace(0.0, 1.0, point_count)
    values = np.empty(point_count)

    with localcontext() as context:
        context.prec = precision
        one = Decimal(1)
        two = Decimal(2)
        trial = Decimal.from_float(trial_value)
        persistence_decimal = Decimal.from_float(persistence)
        field_decimal = tuple(Decimal.from_float(float(value)) for value in field)
        normalized = tuple(
            Decimal(2 * int(degree) + 1).sqrt() for degree in degrees
        )
        denominator = Decimal(point_count - 1)
        sampled_maximum: Decimal | None = None
        for index in range(point_count):
            mu = Decimal(index) / denominator
            p_previous = one
            p_current = mu
            field_value = Decimal(0)
            field_index = 0
            for degree in range(1, maximum_degree):
                next_degree = degree + 1
                p_next = (
                    Decimal(2 * degree + 1) * mu * p_current
                    - Decimal(degree) * p_previous
                ) / Decimal(next_degree)
                if next_degree % 2 == 0:
                    field_value += (
                        field_decimal[field_index]
                        * normalized[field_index]
                        * p_next
                    )
                    field_index += 1
                p_previous, p_current = p_current, p_next
            mu_squared = mu * mu
            trial_quotient = (
                two * trial
                + (Decimal(4) * trial * trial - Decimal(6) * trial)
                * mu_squared
                - Decimal(4) * trial * trial * mu_squared * mu_squared
            ) / (two * persistence_decimal)
            quotient = trial_quotient - field_value
            values[index] = float(quotient)
            if sampled_maximum is None or quotient > sampled_maximum:
                sampled_maximum = quotient
        if sampled_maximum is None:
            raise RuntimeError("Barta grid did not contain any points")

        field_absolute = sum(
            abs(coefficient) * scale
            for coefficient, scale in zip(field_decimal, normalized)
        )
        field_derivative = sum(
            abs(coefficient)
            * scale
            * Decimal(int(degree) * (int(degree) + 1))
            / two
            for coefficient, scale, degree in zip(
                field_decimal,
                normalized,
                degrees,
            )
        )
        trial_derivative = (
            abs(Decimal(2) * (Decimal(4) * trial * trial - Decimal(6) * trial))
            + Decimal(16) * trial * trial
        ) / (two * persistence_decimal)
        total_derivative = field_derivative + trial_derivative
        grid_allowance = total_derivative / (
            two * Decimal(point_count - 1)
        )
        arithmetic_scale = max(
            one,
            abs(sampled_maximum),
            field_absolute,
            field_derivative,
            trial_derivative,
        )
        arithmetic_allowance = (
            Decimal(10) ** Decimal(-precision + 10)
        ) * arithmetic_scale
        eigenvalue_upper = (
            sampled_maximum + grid_allowance + arithmetic_allowance
        )

        sampled_float = float(sampled_maximum)
        field_absolute_float = _upper_float(field_absolute)
        field_derivative_float = _upper_float(field_derivative)
        trial_derivative_float = _upper_float(trial_derivative)
        total_derivative_float = _upper_float(total_derivative)
        grid_allowance_float = _upper_float(grid_allowance)
        arithmetic_allowance_float = _upper_float(arithmetic_allowance)
        eigenvalue_upper_float = _upper_float(eigenvalue_upper)

    diagnostics = (
        sampled_float,
        field_absolute_float,
        field_derivative_float,
        trial_derivative_float,
        total_derivative_float,
        grid_allowance_float,
        arithmetic_allowance_float,
        eigenvalue_upper_float,
    )
    closed = bool(
        all(math.isfinite(value) and value >= 0.0 for value in diagnostics[1:])
        and math.isfinite(sampled_float)
        and eigenvalue_upper_float > sampled_float
        and total_derivative_float
        >= field_derivative_float + trial_derivative_float - 1e-12
    )
    return Chapter6BartaEigenvalueBound(
        source=root,
        source_maximum_degree=maximum_degree,
        trial_parameter=trial_value,
        grid_points=point_count,
        decimal_precision=precision,
        grid_nodes=_readonly(nodes),
        trial_quotient_values=_readonly(values),
        sampled_maximum=sampled_float,
        field_absolute_bound=field_absolute_float,
        field_derivative_bound=field_derivative_float,
        trial_derivative_bound=trial_derivative_float,
        total_derivative_bound=total_derivative_float,
        grid_lipschitz_allowance=grid_allowance_float,
        arithmetic_allowance=arithmetic_allowance_float,
        eigenvalue_upper_bound=eigenvalue_upper_float,
        closed=closed,
        status=(
            "chapter6_barta_eigenvalue_bound_closed"
            if closed
            else "chapter6_barta_eigenvalue_bound_not_closed"
        ),
    )


def evaluate_chapter6_heat_trace_bound(
    persistence_length: float,
    smoothing_time: float,
    terminal_degree: int = 80,
    decimal_precision: int = 50,
) -> Chapter6HeatTraceBound:
    """Enclose the even rotational heat trace by an all-degree tail."""

    persistence = _positive_real(persistence_length, "persistence_length")
    smoothing = _positive_real(smoothing_time, "smoothing_time")
    terminal = _even_degree(terminal_degree, "terminal_degree")
    precision = _precision(decimal_precision)
    degrees = np.arange(0, terminal + 1, 2, dtype=int)
    summands = np.empty(len(degrees))

    with localcontext() as context:
        context.prec = precision
        persistence_decimal = Decimal.from_float(persistence)
        smoothing_decimal = Decimal.from_float(smoothing)
        c = smoothing_decimal / persistence_decimal
        partial = Decimal(0)
        for index, degree in enumerate(degrees):
            degree_decimal = Decimal(int(degree))
            summand = Decimal(2 * int(degree) + 1) * (
                -c * degree_decimal * (degree_decimal + Decimal(1))
            ).exp()
            partial += summand
            summands[index] = float(summand)
        first = Decimal(terminal + 1)
        exponent = (-c * first * (first + Decimal(1))).exp()
        remainder = (
            Decimal(2 * (terminal + 1) + 1) + Decimal(1) / c
        ) * exponent
        arithmetic_scale = max(Decimal(1), partial, remainder)
        arithmetic_allowance = (
            Decimal(10) ** Decimal(-precision + 10)
        ) * arithmetic_scale
        upper = partial + remainder + arithmetic_allowance
        partial_float = float(partial)
        remainder_float = _upper_float(remainder)
        arithmetic_float = _upper_float(arithmetic_allowance)
        upper_float = _upper_float(upper)

    closed = bool(
        np.all(np.isfinite(summands))
        and np.all(summands > 0.0)
        and math.isfinite(partial_float)
        and partial_float > 0.0
        and math.isfinite(remainder_float)
        and remainder_float > 0.0
        and upper_float > partial_float
        and upper_float >= partial_float + remainder_float
    )
    return Chapter6HeatTraceBound(
        persistence_length=persistence,
        smoothing_time=smoothing,
        terminal_degree=terminal,
        decimal_precision=precision,
        summed_degrees=_readonly(degrees),
        summands=_readonly(summands),
        partial_sum=partial_float,
        remainder_bound=remainder_float,
        arithmetic_allowance=arithmetic_float,
        trace_upper_bound=upper_float,
        closed=closed,
        status=(
            "chapter6_heat_trace_bound_closed"
            if closed
            else "chapter6_heat_trace_bound_not_closed"
        ),
    )


def _activity_prefactor(root: Chapter5WLCInfinitePhaseRoot) -> float:
    state = root.result.state
    propagator = state.propagator
    exponents = np.asarray(
        propagator.eigenvalues - root.result.lambda_effective,
        dtype=float,
    )
    ratios = np.exp(exponents)
    counts = ratios / (-np.expm1(exponents))
    projections = np.asarray(propagator.eigenvectors[0, :], dtype=float)
    unscaled = float(np.dot(projections**2, counts))
    if not math.isfinite(unscaled) or unscaled <= 0.0:
        raise ValueError("source activity prefactor could not be recovered")
    prefactor = float(state.aggregate_density / unscaled)
    if not math.isfinite(prefactor) or prefactor <= 0.0:
        raise ValueError("source activity prefactor must be positive")
    return prefactor


def _integrate_exponential(
    rate: Decimal,
    constant: Decimal,
    lower: Decimal,
    upper: Decimal,
) -> Decimal:
    if upper <= lower:
        return Decimal(0)
    if rate == 0:
        return constant.exp() * (upper - lower)
    return constant.exp() * (
        (rate * upper).exp() - (rate * lower).exp()
    ) / rate


def _piecewise_convolution(
    length: int,
    potential_exponent: Decimal,
    decay_rate: Decimal,
    log_decay_prefactor: Decimal,
    switch_time: Decimal,
) -> Decimal:
    contour = Decimal(length)
    points = {
        Decimal(0),
        contour,
        min(contour, max(Decimal(0), switch_time)),
        min(contour, max(Decimal(0), contour - switch_time)),
    }
    ordered = sorted(points)
    total = Decimal(0)
    for lower, upper in zip(ordered[:-1], ordered[1:]):
        if upper <= lower:
            continue
        midpoint = (lower + upper) / Decimal(2)
        if midpoint <= switch_time:
            left_rate = potential_exponent
            left_constant = Decimal(0)
        else:
            left_rate = -decay_rate
            left_constant = log_decay_prefactor
        right_time = contour - midpoint
        if right_time <= switch_time:
            right_rate = potential_exponent
            right_constant = Decimal(0)
        else:
            right_rate = -decay_rate
            right_constant = log_decay_prefactor
        rate = left_rate - right_rate
        constant = (
            left_constant
            + right_constant
            + right_rate * contour
        )
        total += _integrate_exponential(rate, constant, lower, upper)
    return total


def _geometric_moments_from(
    minimum_length: int,
    ratio: Decimal,
) -> tuple[Decimal, Decimal]:
    one = Decimal(1)
    length = Decimal(minimum_length)
    denominator = one - ratio
    power = ratio**minimum_length
    first = power * (
        length - (length - one) * ratio
    ) / denominator**2
    second = power * (
        length * length
        + (-Decimal(2) * length * length + Decimal(2) * length + one)
        * ratio
        + (length - one) ** 2 * ratio * ratio
    ) / denominator**3
    return first, second


def _evaluate_continuum_occupation_from_components(
    root: Chapter5WLCInfinitePhaseRoot,
    field_error_bound: float,
    angular_excluded_scale: float,
    barta: Chapter6BartaEigenvalueBound,
    heat_trace: Chapter6HeatTraceBound,
    decimal_precision: int,
) -> Chapter6ContinuumOccupationBound:
    state = root.result.state
    precision = _precision(decimal_precision)
    error_bound = _nonnegative_real(field_error_bound, "field_error_bound")
    excluded_scale = _positive_real(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    if not barta.closed or barta.source is not root:
        raise ValueError("Barta bound must be closed for the supplied root")
    if not heat_trace.closed:
        raise ValueError("heat trace must be closed")
    activity = _activity_prefactor(root)
    density = _positive_real(
        state.target_molecular_density,
        "target_molecular_density",
    )
    second_moment = _positive_real(
        state.second_length_moment,
        "second_length_moment",
    )

    with localcontext() as context:
        context.prec = precision
        shifted_lambda = (
            Decimal.from_float(float(root.result.lambda_effective))
            - Decimal.from_float(error_bound)
        )
        gamma_upper = Decimal.from_float(barta.eigenvalue_upper_bound)
        decay_rate = shifted_lambda - gamma_upper
        if decay_rate <= 0:
            raise ValueError("Barta-shifted reference spectrum is not normalizable")
        potential_exponent = (
            Decimal.from_float(barta.field_absolute_bound) - shifted_lambda
        )
        smoothing = Decimal.from_float(heat_trace.smoothing_time)
        heat_upper = Decimal.from_float(heat_trace.trace_upper_bound)
        smoothing_prefactor = (
            potential_exponent * smoothing
        ).exp() * heat_upper.sqrt()
        decay_prefactor = smoothing_prefactor * (
            decay_rate * smoothing
        ).exp()
        log_decay_prefactor = decay_prefactor.ln()
        denominator = potential_exponent + decay_rate
        if denominator <= 0:
            raise ValueError("semigroup envelope switch denominator must be positive")
        switch_time = log_decay_prefactor / denominator
        if switch_time <= smoothing:
            raise ValueError("semigroup switch must follow the smoothing time")
        tail_start = int(
            (Decimal(2) * switch_time).to_integral_value(
                rounding=ROUND_CEILING
            )
        )
        finite_integrals_decimal = tuple(
            _piecewise_convolution(
                length,
                potential_exponent,
                decay_rate,
                log_decay_prefactor,
                switch_time,
            )
            for length in range(1, tail_start)
        )
        activity_decimal = Decimal.from_float(activity)
        finite_contribution = activity_decimal * sum(
            Decimal(length) * integral
            for length, integral in enumerate(
                finite_integrals_decimal,
                start=1,
            )
        )
        ratio = (-decay_rate).exp()
        first_moment, second_geometric = _geometric_moments_from(
            tail_start,
            ratio,
        )
        tail_constant = (
            Decimal(2)
            * decay_prefactor
            * (decay_prefactor - Decimal(1))
            / denominator
            - Decimal(2) * decay_prefactor**2 * switch_time
        )
        tail_contribution = activity_decimal * (
            tail_constant * first_moment
            + decay_prefactor**2 * second_geometric
        )
        raw = finite_contribution + tail_contribution
        arithmetic_scale = max(
            Decimal(1),
            abs(finite_contribution),
            abs(tail_contribution),
            abs(raw),
        )
        arithmetic_allowance = (
            Decimal(10) ** Decimal(-precision + 10)
        ) * arithmetic_scale
        raw_upper = raw + arithmetic_allowance
        density_decimal = Decimal.from_float(density)
        p2_cap = raw_upper / density_decimal
        next_degree = int(state.basis.maximum_degree) + 2
        onsager_magnitude = Decimal.from_float(
            -onsager_legendre_eigenvalue(next_degree)
        )
        threshold = Decimal(1) / (
            Decimal(2)
            * Decimal.from_float(excluded_scale)
            * Decimal.from_float(second_moment)
            * onsager_magnitude
        )
        contraction = p2_cap / threshold

        finite_integrals = np.asarray(
            [float(value) for value in finite_integrals_decimal],
            dtype=float,
        )
        shifted_lambda_float = _lower_float(shifted_lambda)
        decay_rate_float = _lower_float(decay_rate)
        potential_float = _upper_float(potential_exponent)
        smoothing_prefactor_float = _upper_float(smoothing_prefactor)
        decay_prefactor_float = _upper_float(decay_prefactor)
        switch_float = _upper_float(switch_time)
        tail_constant_float = float(tail_constant)
        first_float = _upper_float(first_moment)
        second_float = _upper_float(second_geometric)
        finite_float = _upper_float(finite_contribution)
        tail_float = _upper_float(tail_contribution)
        arithmetic_float = _upper_float(arithmetic_allowance)
        raw_float = _upper_float(raw_upper)
        p2_float = _upper_float(p2_cap)
        threshold_float = _lower_float(threshold)
        contraction_float = _upper_float(contraction)

    diagnostics = (
        shifted_lambda_float,
        decay_rate_float,
        potential_float,
        smoothing_prefactor_float,
        decay_prefactor_float,
        switch_float,
        tail_constant_float,
        first_float,
        second_float,
        finite_float,
        tail_float,
        arithmetic_float,
        raw_float,
        p2_float,
        threshold_float,
        contraction_float,
        *finite_integrals,
    )
    continuum_closed = bool(
        all(math.isfinite(float(value)) for value in diagnostics)
        and decay_rate_float > 0.0
        and tail_start >= 1
        and np.all(finite_integrals > 0.0)
        and finite_float >= 0.0
        and tail_float > 0.0
        and raw_float > finite_float
        and p2_float > 0.0
        and threshold_float > 0.0
        and contraction_float < 1.0
    )
    return Chapter6ContinuumOccupationBound(
        source=root,
        barta=barta,
        heat_trace=heat_trace,
        field_error_bound=error_bound,
        angular_excluded_scale=excluded_scale,
        activity_prefactor=activity,
        shifted_lambda_effective=shifted_lambda_float,
        shifted_spectral_margin=decay_rate_float,
        potential_upper_exponent=potential_float,
        smoothing_prefactor=smoothing_prefactor_float,
        decay_prefactor=decay_prefactor_float,
        switch_time=switch_float,
        tail_start_length=tail_start,
        finite_convolution_integrals=_readonly(finite_integrals),
        convolution_tail_constant=tail_constant_float,
        geometric_first_moment=first_float,
        geometric_second_moment=second_float,
        finite_length_contribution=finite_float,
        infinite_tail_contribution=tail_float,
        arithmetic_allowance=arithmetic_float,
        raw_occupation_cap=raw_float,
        molecular_density_lower_bound=density,
        p2_density_cap=p2_float,
        contraction_threshold=threshold_float,
        contraction_ratio=contraction_float,
        reference_transfer_enclosed=continuum_closed,
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        closed=continuum_closed,
        status=(
            "chapter6_continuum_occupation_bound_closed"
            if continuum_closed
            else "chapter6_continuum_occupation_bound_not_closed"
        ),
    )


def evaluate_chapter6_continuum_occupation_bound(
    root: Chapter5WLCInfinitePhaseRoot,
    field_error_bound: float,
    angular_excluded_scale: float,
    trial_parameter: float = 4.5,
    barta_grid_points: int = 20001,
    smoothing_time: float = 0.6,
    heat_terminal_degree: int = 80,
    decimal_precision: int = 50,
) -> Chapter6ContinuumOccupationBound:
    """Bound every chain length and continuum transfer mode."""

    if not isinstance(root, Chapter5WLCInfinitePhaseRoot):
        raise TypeError("root must be a Chapter5WLCInfinitePhaseRoot")
    if not root.converged:
        raise ValueError("root must be converged")
    _nonnegative_real(field_error_bound, "field_error_bound")
    _positive_real(angular_excluded_scale, "angular_excluded_scale")
    barta = evaluate_chapter6_barta_eigenvalue_bound(
        root,
        trial_parameter=trial_parameter,
        grid_points=barta_grid_points,
        decimal_precision=decimal_precision,
    )
    heat = evaluate_chapter6_heat_trace_bound(
        persistence_length=root.result.state.propagator.persistence_length,
        smoothing_time=smoothing_time,
        terminal_degree=heat_terminal_degree,
        decimal_precision=decimal_precision,
    )
    return _evaluate_continuum_occupation_from_components(
        root,
        field_error_bound,
        angular_excluded_scale,
        barta,
        heat,
        decimal_precision,
    )


def evaluate_chapter6_continuum_occupation_radius(
    root: Chapter5WLCInfinitePhaseRoot,
    source_tail_linf_bound: float,
    angular_excluded_scale: float,
    maximum_low_mode_error: float,
    radius_tolerance: float = 1e-7,
    trial_parameter: float = 4.5,
    barta_grid_points: int = 20001,
    smoothing_time: float = 0.6,
    heat_terminal_degree: int = 80,
    decimal_precision: int = 50,
) -> Chapter6ContinuumOccupationRadius:
    """Bisect the conditional low-field radius using the continuum cap."""

    if not isinstance(root, Chapter5WLCInfinitePhaseRoot):
        raise TypeError("root must be a Chapter5WLCInfinitePhaseRoot")
    if not root.converged:
        raise ValueError("root must be converged")
    source_tail = _nonnegative_real(
        source_tail_linf_bound,
        "source_tail_linf_bound",
    )
    excluded_scale = _positive_real(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    maximum_error = _nonnegative_real(
        maximum_low_mode_error,
        "maximum_low_mode_error",
    )
    tolerance = _positive_real(radius_tolerance, "radius_tolerance")
    barta = evaluate_chapter6_barta_eigenvalue_bound(
        root,
        trial_parameter=trial_parameter,
        grid_points=barta_grid_points,
        decimal_precision=decimal_precision,
    )
    heat = evaluate_chapter6_heat_trace_bound(
        persistence_length=root.result.state.propagator.persistence_length,
        smoothing_time=smoothing_time,
        terminal_degree=heat_terminal_degree,
        decimal_precision=decimal_precision,
    )

    def evaluate(low_error: float) -> Chapter6ContinuumOccupationBound:
        return _evaluate_continuum_occupation_from_components(
            root,
            source_tail + low_error,
            excluded_scale,
            barta,
            heat,
            decimal_precision,
        )

    base = evaluate(0.0)
    normalizability_radius = float(
        root.result.lambda_effective
        - source_tail
        - barta.eigenvalue_upper_bound
    )
    safe_radius = max(0.0, normalizability_radius - tolerance)
    search_limit = min(maximum_error, safe_radius)
    if base.contraction_ratio >= 1.0 or search_limit <= 0.0:
        lower_error = 0.0
        upper_error = 0.0
        lower_bound = base
        upper_bound = base
    else:
        endpoint = evaluate(search_limit)
        if endpoint.contraction_ratio < 1.0:
            lower_error = search_limit
            upper_error = search_limit
            lower_bound = endpoint
            upper_bound = endpoint
        else:
            lower_error = 0.0
            upper_error = search_limit
            lower_bound = base
            upper_bound = endpoint
            while upper_error - lower_error > tolerance:
                midpoint = 0.5 * (lower_error + upper_error)
                candidate = evaluate(midpoint)
                if candidate.contraction_ratio < 1.0:
                    lower_error = midpoint
                    lower_bound = candidate
                else:
                    upper_error = midpoint
                    upper_bound = candidate

    crossed = bool(
        lower_bound.contraction_ratio < 1.0
        and (
            upper_error == lower_error == maximum_error
            or upper_bound.contraction_ratio >= 1.0
        )
    )
    radius_closed = bool(
        base.reference_transfer_enclosed
        and normalizability_radius > 0.0
        and lower_error >= 0.0
        and upper_error >= lower_error
        and upper_error - lower_error <= tolerance
        and crossed
    )
    return Chapter6ContinuumOccupationRadius(
        source=root,
        source_tail_linf_bound=source_tail,
        angular_excluded_scale=excluded_scale,
        maximum_low_mode_error=maximum_error,
        radius_tolerance=tolerance,
        normalizability_radius=normalizability_radius,
        radius_lower_bound=lower_error,
        radius_upper_bound=upper_error,
        lower_contraction=float(lower_bound.contraction_ratio),
        upper_contraction=float(upper_bound.contraction_ratio),
        base_bound=base,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        reference_transfer_enclosed=bool(base.reference_transfer_enclosed),
        low_projection_certified=False,
        source_specific_p2_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        radius_closed=radius_closed,
        status=(
            "chapter6_continuum_occupation_radius_closed"
            if radius_closed
            else "chapter6_continuum_occupation_radius_not_closed"
        ),
    )
