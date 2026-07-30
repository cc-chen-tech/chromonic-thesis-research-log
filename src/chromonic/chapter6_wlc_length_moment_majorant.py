"""Dimension-free scalar majorants for all-length WLC moment jets."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import _outward_float_upper
from chromonic.chapter6_wlc_length_moment_jet import (
    evaluate_chapter6_arb_length_moment_jet,
)
from chromonic.chapter6_wlc_bivariate_length_moment_jet import (
    evaluate_chapter6_arb_bivariate_length_moment_jet,
)


@dataclass(frozen=True)
class Chapter6ArbScalarLengthMomentMajorant:
    """Coefficientwise moment bounds from a scalar semigroup comparison."""

    taylor_order: int
    maximum_length_moment: int
    precision_bits: int
    spectral_gap_lower: float
    activity_prefactor: float
    generator_coefficient_norm_uppers: tuple[float, ...]
    length_moment_coefficient_balls: tuple[tuple[Any, ...], ...]
    length_moment_coefficient_upper_bounds: tuple[
        tuple[float, ...],
        ...,
    ]
    scalar_semigroup_comparison_enclosed: bool
    exact_infinite_length_sum_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            1 <= self.taylor_order <= 4
            and 1 <= self.maximum_length_moment <= 5
            and self.precision_bits >= 64
            and self.spectral_gap_lower > 0.0
            and self.activity_prefactor > 0.0
            and len(self.generator_coefficient_norm_uppers)
            == self.taylor_order
            and len(self.length_moment_coefficient_balls)
            == self.maximum_length_moment + 1
            and all(
                len(coefficients) == self.taylor_order + 1
                for coefficients in self.length_moment_coefficient_balls
            )
            and all(
                math.isfinite(value) and value >= 0.0
                for coefficients in (
                    self.length_moment_coefficient_upper_bounds
                )
                for value in coefficients
            )
            and self.scalar_semigroup_comparison_enclosed
            and self.exact_infinite_length_sum_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_scalar_length_moment_majorant_closed"
        )


@dataclass(frozen=True)
class Chapter6ArbBivariateScalarLengthMomentMajorant:
    """Count-resolved scalar moment bounds for two direction families."""

    maximum_total_order: int
    maximum_length_moment: int
    precision_bits: int
    spectral_gap_lower: float
    activity_prefactor: float
    first_direction_operator_norm_upper: float
    second_direction_operator_norm_upper: float
    multiplier_coefficient_absolute_uppers: tuple[float, ...]
    monomials: tuple[tuple[int, int], ...]
    length_moment_coefficient_balls: tuple[tuple[Any, ...], ...]
    length_moment_coefficient_upper_bounds: tuple[
        tuple[float, ...],
        ...,
    ]
    scalar_semigroup_comparison_enclosed: bool
    exact_infinite_length_sum_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        monomial_count = (self.maximum_total_order + 1) * (
            self.maximum_total_order + 2
        ) // 2
        return bool(
            self.maximum_total_order == 4
            and 1 <= self.maximum_length_moment <= 5
            and self.precision_bits >= 64
            and self.spectral_gap_lower > 0.0
            and self.activity_prefactor > 0.0
            and self.first_direction_operator_norm_upper > 0.0
            and self.second_direction_operator_norm_upper >= 0.0
            and len(self.multiplier_coefficient_absolute_uppers) == 4
            and len(self.monomials) == monomial_count
            and len(self.length_moment_coefficient_balls)
            == self.maximum_length_moment + 1
            and all(
                len(coefficients) == monomial_count
                for coefficients in self.length_moment_coefficient_balls
            )
            and all(
                math.isfinite(value) and value >= 0.0
                for coefficients in (
                    self.length_moment_coefficient_upper_bounds
                )
                for value in coefficients
            )
            and self.scalar_semigroup_comparison_enclosed
            and self.exact_infinite_length_sum_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_bivariate_scalar_length_moment_majorant_closed"
        )


def _positive_real(value: object, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def _nonnegative_real(value: object, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return number


def evaluate_chapter6_arb_bivariate_scalar_length_moment_majorant(
    *,
    spectral_gap_lower: float,
    activity_prefactor: float,
    first_direction_operator_norm_upper: float,
    second_direction_operator_norm_upper: float,
    multiplier_coefficient_absolute_uppers: object,
    maximum_length_moment: int = 5,
    precision_bits: int = 128,
) -> Chapter6ArbBivariateScalarLengthMomentMajorant:
    """Lift a fixed-mass scalar semigroup bound to two slot counts.

    The multiplier is bounded by ``sum_j m_j (|t|+|u|)^j``. The two linear
    generator coefficients retain their separate direction norms, while each
    higher multiplier coefficient receives the corresponding binomial factor.
    """

    gap = _positive_real(spectral_gap_lower, "spectral_gap_lower")
    activity = _positive_real(activity_prefactor, "activity_prefactor")
    first = _positive_real(
        first_direction_operator_norm_upper,
        "first_direction_operator_norm_upper",
    )
    second = _nonnegative_real(
        second_direction_operator_norm_upper,
        "second_direction_operator_norm_upper",
    )
    if isinstance(multiplier_coefficient_absolute_uppers, (str, bytes)):
        raise TypeError(
            "multiplier_coefficient_absolute_uppers must be a sequence"
        )
    try:
        multiplier = tuple(
            _nonnegative_real(
                value,
                f"multiplier_coefficient_absolute_uppers[{index}]",
            )
            for index, value in enumerate(
                multiplier_coefficient_absolute_uppers  # type: ignore[arg-type]
            )
        )
    except TypeError as error:
        raise TypeError(
            "multiplier_coefficient_absolute_uppers must be a sequence"
        ) from error
    if len(multiplier) != 4:
        raise ValueError(
            "multiplier_coefficient_absolute_uppers must contain four values"
        )

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)
        blocks = {}
        base = arb_mat(1, 1)
        base[0, 0] = chapter6_enclose_binary64(-gap)
        blocks[(0, 0)] = base
        first_block = arb_mat(1, 1)
        first_block[0, 0] = chapter6_enclose_binary64(
            first + multiplier[0]
        )
        blocks[(1, 0)] = first_block
        second_block = arb_mat(1, 1)
        second_block[0, 0] = chapter6_enclose_binary64(
            second + multiplier[0]
        )
        blocks[(0, 1)] = second_block
        for total_order in range(2, 5):
            coefficient = multiplier[total_order - 1]
            for first_order in range(total_order + 1):
                block = arb_mat(1, 1)
                block[0, 0] = chapter6_enclose_binary64(
                    math.comb(total_order, first_order) * coefficient
                )
                blocks[(first_order, total_order - first_order)] = block
        scalar = evaluate_chapter6_arb_bivariate_length_moment_jet(
            generator_coefficient_blocks=blocks,
            activity_ball=chapter6_enclose_binary64(activity),
            maximum_total_order=4,
            maximum_length_moment=maximum_length_moment,
            precision_bits=precision_bits,
        )
        upper_bounds = tuple(
            tuple(
                _outward_float_upper(abs(value))
                for value in coefficients
            )
            for coefficients in scalar.length_moment_coefficient_balls
        )
    finally:
        ctx.prec = previous

    enclosed = bool(
        scalar.closed
        and all(
            math.isfinite(value) and value >= 0.0
            for coefficients in upper_bounds
            for value in coefficients
        )
    )
    return Chapter6ArbBivariateScalarLengthMomentMajorant(
        maximum_total_order=4,
        maximum_length_moment=int(maximum_length_moment),
        precision_bits=int(precision_bits),
        spectral_gap_lower=gap,
        activity_prefactor=activity,
        first_direction_operator_norm_upper=first,
        second_direction_operator_norm_upper=second,
        multiplier_coefficient_absolute_uppers=multiplier,
        monomials=scalar.monomials,
        length_moment_coefficient_balls=(
            scalar.length_moment_coefficient_balls
        ),
        length_moment_coefficient_upper_bounds=upper_bounds,
        scalar_semigroup_comparison_enclosed=enclosed,
        exact_infinite_length_sum_certified=(
            scalar.exact_infinite_length_sum_certified
        ),
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_bivariate_scalar_length_moment_majorant_closed"
            if enclosed
            else "chapter6_arb_bivariate_scalar_length_moment_majorant_open"
        ),
    )


def evaluate_chapter6_arb_scalar_length_moment_majorant(
    *,
    spectral_gap_lower: float,
    activity_prefactor: float,
    generator_coefficient_norm_uppers: object,
    maximum_length_moment: int = 5,
    precision_bits: int = 128,
) -> Chapter6ArbScalarLengthMomentMajorant:
    """Majorize noncommuting moment jets by one positive scalar series.

    If ``B0`` is self-adjoint with ``B0 <= -g`` and ``||Bj|| <= bj``, the
    Duhamel expansion gives the coefficientwise operator bound

    ``exp(n B(t)) <= exp(-n g) exp(n sum_j bj |t|^j)``.

    Evaluating the exact scalar all-length jet therefore bounds every matrix
    element without an angular-dimension factor.
    """

    gap = _positive_real(spectral_gap_lower, "spectral_gap_lower")
    activity = _positive_real(activity_prefactor, "activity_prefactor")
    if isinstance(generator_coefficient_norm_uppers, (str, bytes)):
        raise TypeError(
            "generator_coefficient_norm_uppers must be a sequence"
        )
    try:
        norm_uppers = tuple(
            float(value) for value in generator_coefficient_norm_uppers
        )
    except TypeError as error:
        raise TypeError(
            "generator_coefficient_norm_uppers must be a sequence"
        ) from error
    if not 1 <= len(norm_uppers) <= 4:
        raise ValueError(
            "generator_coefficient_norm_uppers must contain one through "
            "four values"
        )
    if any(
        not math.isfinite(value) or value < 0.0 for value in norm_uppers
    ):
        raise ValueError(
            "generator_coefficient_norm_uppers must be finite and nonnegative"
        )

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = int(precision_bits)
        blocks = []
        base = arb_mat(1, 1)
        base[0, 0] = chapter6_enclose_binary64(-gap)
        blocks.append(base)
        for upper in norm_uppers:
            coefficient = arb_mat(1, 1)
            coefficient[0, 0] = chapter6_enclose_binary64(upper)
            blocks.append(coefficient)
        scalar = evaluate_chapter6_arb_length_moment_jet(
            generator_coefficient_blocks=tuple(blocks),
            activity_ball=chapter6_enclose_binary64(activity),
            maximum_length_moment=maximum_length_moment,
            precision_bits=precision_bits,
        )
        upper_bounds = tuple(
            tuple(
                _outward_float_upper(abs(value))
                for value in coefficients
            )
            for coefficients in scalar.length_moment_coefficient_balls
        )
    finally:
        ctx.prec = previous

    enclosed = bool(
        scalar.closed
        and all(
            math.isfinite(value) and value >= 0.0
            for coefficients in upper_bounds
            for value in coefficients
        )
    )
    return Chapter6ArbScalarLengthMomentMajorant(
        taylor_order=len(norm_uppers),
        maximum_length_moment=int(maximum_length_moment),
        precision_bits=int(precision_bits),
        spectral_gap_lower=gap,
        activity_prefactor=activity,
        generator_coefficient_norm_uppers=norm_uppers,
        length_moment_coefficient_balls=(
            scalar.length_moment_coefficient_balls
        ),
        length_moment_coefficient_upper_bounds=upper_bounds,
        scalar_semigroup_comparison_enclosed=enclosed,
        exact_infinite_length_sum_certified=(
            scalar.exact_infinite_length_sum_certified
        ),
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_scalar_length_moment_majorant_closed"
            if enclosed
            else "chapter6_arb_scalar_length_moment_majorant_open"
        ),
    )
