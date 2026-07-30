"""P20-relative angular-tail diagnostics for Chapter 5 coexistence.

The finite coexistence root already solves every even source equation through
P20.  A useful continuum comparison must therefore start at P22 rather than
charging the complete P10+ source ball again.  This module records the
explicit residual through a represented finite degree and deliberately keeps
the remote infinite tail open.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
import math
from numbers import Integral, Real

import numpy as np

from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)


@dataclass(frozen=True)
class Chapter5WLCP20RelativeTailDiagnostic:
    """Explicit retained/tail split without remote-tail promotion."""

    retained_maximum_degree: int
    represented_maximum_degree: int
    first_explicit_tail_degree: int
    last_explicit_tail_degree: int
    relative_mass_residual: float
    retained_residual_l2_norm: float
    retained_residual_maximum: float
    explicit_tail_l2_norm: float
    explicit_tail_maximum: float
    explicit_tail_maximum_degree: int
    leading_tail_residuals: tuple[float, ...]
    leading_decay_ratios: tuple[float, ...]
    field_residuals: np.ndarray
    explicit_p22_to_represented_evaluated: bool
    remote_tail_enclosed: bool
    p20_relative_source_enclosed: bool
    multiplier_derivative_enclosed: bool
    thermodynamic_derivative_transfer: bool
    joint_interval_newton: bool
    continuous_coexistence_root_certified: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCP20H2TailTarget:
    """Sufficient H2 target for the remote interaction-energy residual.

    This is a conditional target, not a remote-tail enclosure.  For normalized
    segment coefficients ``q_l`` and ``Lambda_l=l(l+1)``,

    ``sum_(l>L) 2 d rho (-kappa_l) q_l^2``

    is at most

    ``[2 d rho (-kappa_(L+2))/Lambda_(L+2)^2] ||q||_H2^2``

    because the exact even Onsager recurrence makes
    ``(-kappa_l)/Lambda_l^2`` strictly decreasing.  The returned ceiling is
    therefore the total H2 seminorm that would suffice for the requested
    remote energy-residual budget.  Explicit represented modes only consume
    part of that ceiling; no statement about the unrepresented H2 tail is
    inferred from the remaining slack.
    """

    represented_maximum_degree: int
    next_even_degree: int
    molecular_density: float
    angular_excluded_scale: float
    required_energy_residual_upper: float
    first_omitted_onsager_magnitude_upper: float
    interaction_h2_ratio_upper: float
    explicit_h2_seminorm_upper: float
    total_h2_norm_ceiling_lower: float
    unspent_h2_squared_budget_lower: float
    h2_weight_recurrence_monotone: bool
    conditional_h2_route_feasible: bool
    remote_h2_tail_enclosed: bool
    remote_energy_tail_enclosed: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCH4ProductAlgebraBound:
    """Explicit ``H^4(S^2)`` multiplication constant.

    The graph norm is ``||(1-Delta)^2 f||_2`` with normalized spherical
    measure.  The bound is full-sphere, so it also applies to the smaller
    axisymmetric even sector used by Chapter 5.
    """

    explicit_series_cutoff: int
    value_embedding_upper: float
    gradient_embedding_upper: float
    laplacian_embedding_upper: float
    hessian_embedding_upper: float
    product_constant_upper: float
    series_tail_enclosed: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.explicit_series_cutoff >= 16
            and all(
                math.isfinite(value) and value > 0.0
                for value in (
                    self.value_embedding_upper,
                    self.gradient_embedding_upper,
                    self.laplacian_embedding_upper,
                    self.hessian_embedding_upper,
                    self.product_constant_upper,
                )
            )
            and self.series_tail_enclosed
            and self.status == "chapter5_wlc_h4_product_algebra_closed"
        )


@dataclass(frozen=True)
class Chapter5WLCP20H4TailTarget:
    """Sufficient semigroup target for the complete remote angular tail."""

    represented_maximum_degree: int
    next_even_degree: int
    molecular_density: float
    angular_excluded_scale: float
    required_energy_residual_upper: float
    annealed_tail_gap: float
    activity_prefactor: float
    geometric_first_moment_upper: float
    first_omitted_onsager_magnitude_upper: float
    interaction_h4_ratio_upper: float
    explicit_h4_graph_norm_upper: float
    total_h4_graph_norm_ceiling_lower: float
    semigroup_h4_prefactor_ceiling_lower: float
    product_algebra: Chapter5WLCH4ProductAlgebraBound
    h4_weight_recurrence_monotone: bool
    conditional_h4_route_feasible: bool
    semigroup_h4_envelope_enclosed: bool
    remote_h4_tail_enclosed: bool
    remote_energy_tail_enclosed: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCP20CenterResidualBudget:
    """Numerical represented residual plus a certified remote-tail bound."""

    represented_mode_count: int
    molecular_density: float
    represented_energy_nearest: float
    represented_arithmetic_allowance: float
    represented_energy_numerical_upper: float
    remote_energy_tail_upper: float
    candidate_total_energy_upper: float
    required_high_residual_upper: float
    numerical_margin_lower: float
    numerical_budget_subordinate: bool
    represented_interval_enclosed: bool
    p20_relative_source_enclosed: bool
    multiplier_precision_sufficient: bool
    status: str


def _even_degree(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an even positive integer")
    degree = int(value)
    if degree <= 0 or degree % 2:
        raise ValueError(f"{name} must be an even positive integer")
    return degree


def _finite(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite real scalar")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real scalar")
    return scalar


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=float).copy()
    result.setflags(write=False)
    return result


def _positive(value: object, name: str) -> float:
    scalar = _finite(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be positive")
    return scalar


def _normalized_modes(
    values: object,
    *,
    represented_maximum_degree: int,
) -> np.ndarray:
    modes = np.asarray(values, dtype=float)
    expected = represented_maximum_degree // 2 + 1
    if modes.shape != (expected,) or np.any(~np.isfinite(modes)):
        raise ValueError(
            "normalized_segment_modes must include every even represented mode"
        )
    normalization_tolerance = float(
        1024.0
        * np.finfo(float).eps
        * max(1, expected)
        * max(1.0, abs(float(modes[0])))
    )
    if abs(float(modes[0]) - 1.0) > normalization_tolerance:
        raise ValueError("normalized_segment_modes must satisfy q_0=1")
    return modes


def _fraction_sqrt_upper(value: Fraction) -> float:
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        decimal_value = (
            Decimal(value.numerator) / Decimal(value.denominator)
        )
        root = decimal_value.sqrt()
    return math.nextafter(float(root), math.inf)


def evaluate_chapter5_wlc_h4_product_algebra_bound(
    *,
    explicit_series_cutoff: int = 1000,
) -> Chapter5WLCH4ProductAlgebraBound:
    """Enclose a full-sphere ``H^4`` product constant by rational series.

    For ``L=-Delta`` the exact product identity is

    ``(1+L)^2(fg) = fg + 2fLg + 2gLf + fL^2g + gL^2f
                    + 2LfLg - 4 grad(f).grad(Lg)
                    - 4 grad(g).grad(Lf) + 4 Hess(f):Hess(g)``.

    Pointwise addition identities for normalized spherical harmonics reduce
    the four embeddings to positive rational series.  Their omitted tails
    use elementary integral bounds, evaluated with directed Decimal rounding.
    """

    if (
        isinstance(explicit_series_cutoff, bool)
        or not isinstance(explicit_series_cutoff, Integral)
    ):
        raise TypeError("explicit_series_cutoff must be an integer")
    cutoff = int(explicit_series_cutoff)
    if cutoff < 16:
        raise ValueError("explicit_series_cutoff must be at least 16")

    sums = [Fraction(0) for _ in range(4)]
    for degree in range(cutoff):
        laplacian = degree * (degree + 1)
        multiplicity = 2 * degree + 1
        denominator = (1 + laplacian) ** 4
        sums[0] += Fraction(multiplicity, denominator)
        sums[1] += Fraction(multiplicity * laplacian, denominator)
        sums[2] += Fraction(
            multiplicity * laplacian**2,
            denominator,
        )
        sums[3] += Fraction(
            multiplicity * max(0, laplacian**2 - laplacian),
            denominator,
        )

    # For l >= cutoff: 2l+1 <= 3l, l(l+1) <= 2l^2 and
    # 1+l(l+1) >= l^2.  Integral comparison gives the directed remainders.
    edge = cutoff - 1
    tails = (
        Fraction(1, 2 * edge**6),
        Fraction(3, edge**4),
        Fraction(24, edge**2),
        Fraction(24, edge**2),
    )
    uppers = tuple(
        _fraction_sqrt_upper(partial + tail)
        for partial, tail in zip(sums, tails)
    )
    value, gradient, laplacian, hessian = uppers
    with localcontext() as context:
        context.prec = 80
        context.rounding = ROUND_CEILING
        product_decimal = (
            Decimal(7) * Decimal.from_float(value)
            + Decimal(8) * Decimal.from_float(gradient)
            + Decimal(2) * Decimal.from_float(laplacian)
            + Decimal(4) * Decimal.from_float(hessian)
        )
    product = math.nextafter(float(product_decimal), math.inf)
    return Chapter5WLCH4ProductAlgebraBound(
        explicit_series_cutoff=cutoff,
        value_embedding_upper=value,
        gradient_embedding_upper=gradient,
        laplacian_embedding_upper=laplacian,
        hessian_embedding_upper=hessian,
        product_constant_upper=product,
        series_tail_enclosed=True,
        status="chapter5_wlc_h4_product_algebra_closed",
    )


def evaluate_chapter5_wlc_p20_h2_tail_target(
    *,
    represented_maximum_degree: int,
    normalized_segment_modes: object,
    molecular_density: float,
    angular_excluded_scale: float,
    required_energy_residual_upper: float,
) -> Chapter5WLCP20H2TailTarget:
    """Return the exact first-omitted H2 target, without tail promotion."""

    represented = _even_degree(
        represented_maximum_degree,
        "represented_maximum_degree",
    )
    density = _positive(molecular_density, "molecular_density")
    excluded = _positive(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    required = _positive(
        required_energy_residual_upper,
        "required_energy_residual_upper",
    )
    modes = _normalized_modes(
        normalized_segment_modes,
        represented_maximum_degree=represented,
    )

    degrees = np.arange(0, represented + 1, 2, dtype=float)
    laplacian = degrees * (degrees + 1.0)
    terms = laplacian**2 * modes**2
    explicit_nearest = float(math.sqrt(float(np.sum(terms))))
    arithmetic = (
        512.0
        * np.finfo(float).eps
        * max(1, len(terms))
        * max(1.0, explicit_nearest)
    )
    explicit_upper = math.nextafter(
        explicit_nearest + arithmetic,
        math.inf,
    )

    next_degree = represented + 2
    next_laplacian = float(next_degree * (next_degree + 1))
    magnitude = math.nextafter(
        -chapter6_onsager_even_eigenvalue_closed_form(next_degree),
        math.inf,
    )
    ratio = math.nextafter(
        2.0
        * excluded
        * density
        * magnitude
        / next_laplacian**2,
        math.inf,
    )
    ceiling = math.nextafter(required / math.sqrt(ratio), -math.inf)
    unspent = math.nextafter(
        ceiling**2 - explicit_upper**2,
        -math.inf,
    )
    unspent_lower = max(0.0, unspent)

    half_degree = next_degree // 2
    onsager_recurrence = (
        (4.0 * half_degree**2 - 1.0)
        / (4.0 * (half_degree + 1.0) * (half_degree + 2.0))
    )
    laplacian_recurrence = (
        next_degree
        * (next_degree + 1.0)
        / ((next_degree + 2.0) * (next_degree + 3.0))
    ) ** 2
    monotone = bool(
        0.0 < onsager_recurrence < 1.0
        and 0.0 < laplacian_recurrence < 1.0
        and 0.0 < onsager_recurrence * laplacian_recurrence < 1.0
    )
    feasible = bool(monotone and unspent > 0.0)
    return Chapter5WLCP20H2TailTarget(
        represented_maximum_degree=represented,
        next_even_degree=next_degree,
        molecular_density=density,
        angular_excluded_scale=excluded,
        required_energy_residual_upper=required,
        first_omitted_onsager_magnitude_upper=magnitude,
        interaction_h2_ratio_upper=ratio,
        explicit_h2_seminorm_upper=explicit_upper,
        total_h2_norm_ceiling_lower=ceiling,
        unspent_h2_squared_budget_lower=unspent_lower,
        h2_weight_recurrence_monotone=monotone,
        conditional_h2_route_feasible=feasible,
        remote_h2_tail_enclosed=False,
        remote_energy_tail_enclosed=False,
        status="chapter5_wlc_p20_h2_tail_target_open",
    )


def evaluate_chapter5_wlc_p20_h4_tail_target(
    *,
    represented_maximum_degree: int,
    normalized_segment_modes: object,
    molecular_density: float,
    angular_excluded_scale: float,
    required_energy_residual_upper: float,
    annealed_tail_gap: float,
    activity_prefactor: float,
    explicit_series_cutoff: int = 1000,
) -> Chapter5WLCP20H4TailTarget:
    """Return the semigroup prefactor sufficient for the remote tail.

    If ``v_s=exp[s(A-lambda)]1`` obeys

    ``||v_s||_(H4 graph) <= C exp(-tau s)``,

    the exact annealed convolution and the product theorem give

    ``||q||_(H4 graph)
      <= activity C_alg C^2 exp(-tau)/(rho (1-exp(-tau))^2)``.

    This function computes the maximum sufficient ``C`` but deliberately
    does not assert that the semigroup estimate has been proved.
    """

    represented = _even_degree(
        represented_maximum_degree,
        "represented_maximum_degree",
    )
    density = _positive(molecular_density, "molecular_density")
    excluded = _positive(
        angular_excluded_scale,
        "angular_excluded_scale",
    )
    required = _positive(
        required_energy_residual_upper,
        "required_energy_residual_upper",
    )
    gap = _positive(annealed_tail_gap, "annealed_tail_gap")
    activity = _positive(activity_prefactor, "activity_prefactor")
    modes = _normalized_modes(
        normalized_segment_modes,
        represented_maximum_degree=represented,
    )
    algebra = evaluate_chapter5_wlc_h4_product_algebra_bound(
        explicit_series_cutoff=explicit_series_cutoff,
    )

    degrees = np.arange(0, represented + 1, 2, dtype=float)
    laplacian = degrees * (degrees + 1.0)
    terms = (1.0 + laplacian) ** 4 * modes**2
    explicit_nearest = float(math.sqrt(float(np.sum(terms))))
    arithmetic = (
        512.0
        * np.finfo(float).eps
        * max(1, len(terms))
        * max(1.0, explicit_nearest)
    )
    explicit_upper = math.nextafter(
        explicit_nearest + arithmetic,
        math.inf,
    )

    next_degree = represented + 2
    next_laplacian = float(next_degree * (next_degree + 1))
    magnitude = math.nextafter(
        -chapter6_onsager_even_eigenvalue_closed_form(next_degree),
        math.inf,
    )
    ratio = math.nextafter(
        2.0
        * excluded
        * density
        * magnitude
        / next_laplacian**4,
        math.inf,
    )
    total_ceiling = math.nextafter(
        required / math.sqrt(ratio),
        -math.inf,
    )
    geometric_ratio = math.exp(-gap)
    geometric_first_moment = math.nextafter(
        geometric_ratio / (1.0 - geometric_ratio) ** 2,
        math.inf,
    )
    semigroup_ceiling = math.nextafter(
        math.sqrt(
            total_ceiling
            * density
            / (
                activity
                * algebra.product_constant_upper
                * geometric_first_moment
            )
        ),
        -math.inf,
    )

    half_degree = next_degree // 2
    onsager_recurrence = (
        (4.0 * half_degree**2 - 1.0)
        / (4.0 * (half_degree + 1.0) * (half_degree + 2.0))
    )
    laplacian_recurrence = (
        next_degree
        * (next_degree + 1.0)
        / ((next_degree + 2.0) * (next_degree + 3.0))
    ) ** 4
    monotone = bool(
        0.0 < onsager_recurrence < 1.0
        and 0.0 < laplacian_recurrence < 1.0
        and onsager_recurrence * laplacian_recurrence < 1.0
    )
    feasible = bool(
        algebra.closed
        and monotone
        and explicit_upper < total_ceiling
        and semigroup_ceiling > 0.0
    )
    return Chapter5WLCP20H4TailTarget(
        represented_maximum_degree=represented,
        next_even_degree=next_degree,
        molecular_density=density,
        angular_excluded_scale=excluded,
        required_energy_residual_upper=required,
        annealed_tail_gap=gap,
        activity_prefactor=activity,
        geometric_first_moment_upper=geometric_first_moment,
        first_omitted_onsager_magnitude_upper=magnitude,
        interaction_h4_ratio_upper=ratio,
        explicit_h4_graph_norm_upper=explicit_upper,
        total_h4_graph_norm_ceiling_lower=total_ceiling,
        semigroup_h4_prefactor_ceiling_lower=semigroup_ceiling,
        product_algebra=algebra,
        h4_weight_recurrence_monotone=monotone,
        conditional_h4_route_feasible=feasible,
        semigroup_h4_envelope_enclosed=False,
        remote_h4_tail_enclosed=False,
        remote_energy_tail_enclosed=False,
        status="chapter5_wlc_p20_h4_semigroup_target_open",
    )


def evaluate_chapter5_wlc_p20_center_residual_budget(
    *,
    represented_field_residuals: object,
    represented_onsager_eigenvalues: object,
    molecular_density: float,
    remote_energy_tail_upper: float,
    required_high_residual_upper: float,
) -> Chapter5WLCP20CenterResidualBudget:
    """Audit the remaining finite-interval premise without promoting it.

    In interaction-energy coordinates a field residual ``r_l`` contributes

    ``r_l^2 / [2 rho (-kappa_l)]``.

    The represented P22--P400 evaluator is currently binary64, whereas the
    remote P402+ term is an Arb/analytic theorem.  Their numerical sum is a
    useful precision audit, but it cannot close the source or multiplier
    theorem until the represented finite band is independently interval
    enclosed.
    """

    residuals = np.asarray(represented_field_residuals, dtype=float)
    eigenvalues = np.asarray(
        represented_onsager_eigenvalues,
        dtype=float,
    )
    if (
        residuals.ndim != 1
        or len(residuals) == 0
        or eigenvalues.shape != residuals.shape
        or np.any(~np.isfinite(residuals))
        or np.any(~np.isfinite(eigenvalues))
        or np.any(eigenvalues >= 0.0)
    ):
        raise ValueError(
            "represented residuals and negative Onsager eigenvalues must match"
        )
    density = _positive(molecular_density, "molecular_density")
    remote = _positive(remote_energy_tail_upper, "remote_energy_tail_upper")
    required = _positive(
        required_high_residual_upper,
        "required_high_residual_upper",
    )
    terms = residuals**2 / (2.0 * density * (-eigenvalues))
    nearest = float(math.sqrt(float(np.sum(terms))))
    allowance = float(
        2048.0
        * np.finfo(float).eps
        * max(1, len(terms))
        * max(1.0, nearest)
    )
    numerical_upper = math.nextafter(nearest + allowance, math.inf)
    # Triangle inequality is used because the represented evaluator has not
    # yet been bound to the exact remote-tail certificate in one interval
    # Hilbert-space calculation.
    candidate = math.nextafter(numerical_upper + remote, math.inf)
    margin = math.nextafter(required - candidate, -math.inf)
    subordinate = bool(margin > 0.0)
    return Chapter5WLCP20CenterResidualBudget(
        represented_mode_count=len(residuals),
        molecular_density=density,
        represented_energy_nearest=nearest,
        represented_arithmetic_allowance=allowance,
        represented_energy_numerical_upper=numerical_upper,
        remote_energy_tail_upper=remote,
        candidate_total_energy_upper=candidate,
        required_high_residual_upper=required,
        numerical_margin_lower=max(0.0, margin),
        numerical_budget_subordinate=subordinate,
        represented_interval_enclosed=False,
        p20_relative_source_enclosed=False,
        multiplier_precision_sufficient=False,
        status="chapter5_wlc_p20_center_residual_interval_premise_open",
    )


def evaluate_chapter5_wlc_p20_relative_tail_diagnostic(
    *,
    retained_maximum_degree: int,
    represented_maximum_degree: int,
    field_residuals: object,
    relative_mass_residual: float,
    ratio_resolution_floor: float = 1e-15,
) -> Chapter5WLCP20RelativeTailDiagnostic:
    """Split a represented residual into retained and genuinely omitted modes.

    The leading decay ratios are diagnostics only.  Even perfect geometric
    decay through the represented cutoff cannot establish the remote tail
    without a separate analytic or interval monotonicity theorem.
    """

    retained_degree = _even_degree(
        retained_maximum_degree,
        "retained_maximum_degree",
    )
    represented_degree = _even_degree(
        represented_maximum_degree,
        "represented_maximum_degree",
    )
    if represented_degree <= retained_degree:
        raise ValueError(
            "represented_maximum_degree must exceed the retained cutoff"
        )
    residual = np.asarray(field_residuals, dtype=float)
    expected = represented_degree // 2
    if residual.shape != (expected,) or np.any(~np.isfinite(residual)):
        raise ValueError(
            "field_residuals must match the represented angular basis"
        )
    mass = _finite(relative_mass_residual, "relative_mass_residual")
    floor = _finite(ratio_resolution_floor, "ratio_resolution_floor")
    if floor <= 0.0:
        raise ValueError("ratio_resolution_floor must be positive")

    retained_count = retained_degree // 2
    retained = residual[:retained_count]
    explicit = residual[retained_count:]
    absolute_explicit = np.abs(explicit)
    maximum_index = int(np.argmax(absolute_explicit))
    maximum_degree = retained_degree + 2 * (maximum_index + 1)
    leading_values = tuple(float(value) for value in explicit[:8])
    ratios = []
    for left, right in zip(absolute_explicit[:-1], absolute_explicit[1:]):
        if left <= floor:
            break
        ratios.append(float(right / left))
        if len(ratios) == 8:
            break
    return Chapter5WLCP20RelativeTailDiagnostic(
        retained_maximum_degree=retained_degree,
        represented_maximum_degree=represented_degree,
        first_explicit_tail_degree=retained_degree + 2,
        last_explicit_tail_degree=represented_degree,
        relative_mass_residual=mass,
        retained_residual_l2_norm=float(np.linalg.norm(retained)),
        retained_residual_maximum=float(
            np.max(np.abs(retained), initial=0.0)
        ),
        explicit_tail_l2_norm=float(np.linalg.norm(explicit)),
        explicit_tail_maximum=float(
            np.max(absolute_explicit, initial=0.0)
        ),
        explicit_tail_maximum_degree=maximum_degree,
        leading_tail_residuals=leading_values,
        leading_decay_ratios=tuple(ratios),
        field_residuals=_readonly(residual),
        explicit_p22_to_represented_evaluated=True,
        remote_tail_enclosed=False,
        p20_relative_source_enclosed=False,
        multiplier_derivative_enclosed=False,
        thermodynamic_derivative_transfer=False,
        joint_interval_newton=False,
        continuous_coexistence_root_certified=False,
        status="chapter5_wlc_p20_relative_tail_diagnostic_only",
    )
