"""Exact work-key contract for the Chapter 6 same-source L200 cover."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
import hashlib
import itertools
import json
import math
from numbers import Integral, Real
from typing import Sequence

from chromonic.chapter6_wlc_finite_band_cross_taylor import (
    CHAPTER6_FINITE_BAND_TAYLOR_GROUPS,
)


CHAPTER6_L200_LOW_DEGREES = (2, 4, 6, 8)
CHAPTER6_L200_COORDINATE_NORMALIZATION = (
    "interaction-energy-whitened-v1"
)
CHAPTER6_L200_OPERATOR_CONTRACT_ID = (
    "chapter6-l200-fixed-mass-source-operator-v1"
)


def _valid_sha256(value: object) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _require_sha256(value: object, name: str) -> str:
    if not _valid_sha256(value):
        raise ValueError(f"{name} must be a lowercase SHA256 value")
    return str(value)


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a positive integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _finite_hex(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a binary64 hexadecimal string")
    try:
        parsed = float.fromhex(value)
    except ValueError as error:
        raise ValueError(
            f"{name} must be a binary64 hexadecimal string"
        ) from error
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return value


def _positive_radius(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("low_box_radius must be a positive real scalar")
    radius = float(value)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("low_box_radius must be a positive real scalar")
    return radius


def chapter6_l200_operator_fingerprint(
    *,
    source_state_fingerprint: str,
    angular_basis_maximum_degree: int,
    quadrature_points: int,
    length_cutoff: int,
    precision_bits: int,
    beta_hex: str,
    beta_stacking_energy_hex: str,
    angular_excluded_scale_hex: str,
    maier_saupe_strength_hex: str,
    persistence_length_hex: str,
    molecular_density_hex: str,
    lambda_effective_hex: str,
) -> str:
    """Hash every discrete choice that identifies the finite L200 operator."""

    source = _require_sha256(
        source_state_fingerprint,
        "source_state_fingerprint",
    )
    maximum = _positive_integer(
        angular_basis_maximum_degree,
        "angular_basis_maximum_degree",
    )
    if maximum != 200:
        raise ValueError("the same-source contract requires maximum degree 200")
    quadrature = _positive_integer(quadrature_points, "quadrature_points")
    cutoff = _positive_integer(length_cutoff, "length_cutoff")
    precision = _positive_integer(precision_bits, "precision_bits")
    payload = {
        "contract_id": CHAPTER6_L200_OPERATOR_CONTRACT_ID,
        "source_state_fingerprint": source,
        "angular_basis_maximum_degree": maximum,
        "basis_degrees": list(range(0, maximum + 2, 2)),
        "quadrature_points": quadrature,
        "length_cutoff": cutoff,
        "precision_bits": precision,
        "beta_hex": _finite_hex(beta_hex, "beta_hex"),
        "beta_stacking_energy_hex": _finite_hex(
            beta_stacking_energy_hex,
            "beta_stacking_energy_hex",
        ),
        "angular_excluded_scale_hex": _finite_hex(
            angular_excluded_scale_hex,
            "angular_excluded_scale_hex",
        ),
        "maier_saupe_strength_hex": _finite_hex(
            maier_saupe_strength_hex,
            "maier_saupe_strength_hex",
        ),
        "persistence_length_hex": _finite_hex(
            persistence_length_hex,
            "persistence_length_hex",
        ),
        "molecular_density_hex": _finite_hex(
            molecular_density_hex,
            "molecular_density_hex",
        ),
        "lambda_effective_hex": _finite_hex(
            lambda_effective_hex,
            "lambda_effective_hex",
        ),
        "fixed_molecular_density": True,
        "zero_high_base": True,
        "coordinate_normalization": (
            CHAPTER6_L200_COORDINATE_NORMALIZATION
        ),
        "low_degrees": list(CHAPTER6_L200_LOW_DEGREES),
        "finite_band_support_groups": [
            list(group) for group in CHAPTER6_FINITE_BAND_TAYLOR_GROUPS
        ],
        "generator_construction": (
            "even-legendre-diffusion-minus-gaunt-field-v1"
        ),
        "fixed_mass_reduction": "scalar-density-schur-complement-v1",
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True)
class Chapter6L200SmallBoxOrthant:
    orthant_id: str
    coordinate_bounds: tuple[tuple[float, float], ...]


def chapter6_l200_small_box_orthants(
    low_box_radius: float,
) -> tuple[Chapter6L200SmallBoxOrthant, ...]:
    """Partition the four-dimensional low box at the coordinate hyperplanes."""

    radius = _positive_radius(low_box_radius)
    cells = []
    for signs in itertools.product((0, 1), repeat=4):
        cells.append(
            Chapter6L200SmallBoxOrthant(
                orthant_id="".join(str(sign) for sign in signs),
                coordinate_bounds=tuple(
                    (0.0, radius) if sign else (-radius, 0.0)
                    for sign in signs
                ),
            )
        )
    return tuple(cells)


@dataclass(frozen=True)
class Chapter6L200SameSourceWorkKey:
    source_state_fingerprint: str
    operator_fingerprint: str
    orthant_id: str
    coordinate_bounds: tuple[tuple[float, float], ...]
    support_degrees: tuple[int, ...]

    @property
    def key(self) -> tuple[str, tuple[int, ...]]:
        return self.orthant_id, self.support_degrees


@dataclass(frozen=True)
class Chapter6L200SameSourceWorkContract:
    source_state_fingerprint: str
    operator_fingerprint: str
    low_box_radius: float
    orthant_count: int
    support_group_count: int
    record_count: int
    exact_orthant_cover: bool
    exact_support_group_cover: bool
    unique_work_keys: bool
    single_source_state: bool
    single_operator: bool
    finite_l200_response_certified: bool
    nonzero_high_base: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            _valid_sha256(self.source_state_fingerprint)
            and _valid_sha256(self.operator_fingerprint)
            and self.low_box_radius > 0.0
            and self.orthant_count == 16
            and self.support_group_count
            == len(CHAPTER6_FINITE_BAND_TAYLOR_GROUPS)
            and self.record_count
            == 16 * len(CHAPTER6_FINITE_BAND_TAYLOR_GROUPS)
            and self.exact_orthant_cover
            and self.exact_support_group_cover
            and self.unique_work_keys
            and self.single_source_state
            and self.single_operator
            and not self.finite_l200_response_certified
            and not self.nonzero_high_base
            and not self.continuum_source
            and not self.continuum_coercivity
            and not self.full_sphere
            and self.status
            == "chapter6_l200_same_source_work_contract_closed"
        )


def chapter6_l200_same_source_work_keys(
    *,
    source_state_fingerprint: str,
    operator_fingerprint: str,
    low_box_radius: float,
) -> tuple[Chapter6L200SameSourceWorkKey, ...]:
    """Return the exact 16-by-9 same-source finite-band work ledger."""

    source = _require_sha256(
        source_state_fingerprint,
        "source_state_fingerprint",
    )
    operator = _require_sha256(operator_fingerprint, "operator_fingerprint")
    orthants = chapter6_l200_small_box_orthants(low_box_radius)
    return tuple(
        Chapter6L200SameSourceWorkKey(
            source_state_fingerprint=source,
            operator_fingerprint=operator,
            orthant_id=orthant.orthant_id,
            coordinate_bounds=orthant.coordinate_bounds,
            support_degrees=tuple(group),
        )
        for orthant in orthants
        for group in CHAPTER6_FINITE_BAND_TAYLOR_GROUPS
    )


def validate_chapter6_l200_same_source_work_keys(
    work_keys: Sequence[Chapter6L200SameSourceWorkKey],
    *,
    source_state_fingerprint: str,
    operator_fingerprint: str,
    low_box_radius: float,
) -> Chapter6L200SameSourceWorkContract:
    """Fail closed unless all 144 exact keys bind one source and operator."""

    source = _require_sha256(
        source_state_fingerprint,
        "source_state_fingerprint",
    )
    operator = _require_sha256(operator_fingerprint, "operator_fingerprint")
    radius = _positive_radius(low_box_radius)
    rows = tuple(work_keys)
    if any(not isinstance(row, Chapter6L200SameSourceWorkKey) for row in rows):
        raise TypeError("every work key must have the same-source key type")

    expected_orthants = chapter6_l200_small_box_orthants(radius)
    expected_bounds = {
        cell.orthant_id: cell.coordinate_bounds for cell in expected_orthants
    }
    expected_pairs = {
        (cell.orthant_id, tuple(group))
        for cell in expected_orthants
        for group in CHAPTER6_FINITE_BAND_TAYLOR_GROUPS
    }
    actual_pairs = tuple(row.key for row in rows)
    unique = len(set(actual_pairs)) == len(actual_pairs)
    exact_pairs = bool(unique and set(actual_pairs) == expected_pairs)
    exact_orthants = bool(
        exact_pairs
        and all(
            expected_bounds.get(row.orthant_id) == row.coordinate_bounds
            for row in rows
        )
    )
    exact_groups = bool(
        exact_pairs
        and {
            row.support_degrees for row in rows
        }
        == set(CHAPTER6_FINITE_BAND_TAYLOR_GROUPS)
    )
    single_source = bool(
        rows
        and all(row.source_state_fingerprint == source for row in rows)
    )
    single_operator = bool(
        rows and all(row.operator_fingerprint == operator for row in rows)
    )
    closed = bool(
        len(rows) == len(expected_pairs)
        and exact_orthants
        and exact_groups
        and unique
        and single_source
        and single_operator
    )
    return Chapter6L200SameSourceWorkContract(
        source_state_fingerprint=source,
        operator_fingerprint=operator,
        low_box_radius=radius,
        orthant_count=len({row.orthant_id for row in rows}),
        support_group_count=len({row.support_degrees for row in rows}),
        record_count=len(rows),
        exact_orthant_cover=exact_orthants,
        exact_support_group_cover=exact_groups,
        unique_work_keys=unique,
        single_source_state=single_source,
        single_operator=single_operator,
        finite_l200_response_certified=False,
        nonzero_high_base=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        status=(
            "chapter6_l200_same_source_work_contract_closed"
            if closed
            else "chapter6_l200_same_source_work_contract_open"
        ),
    )


@dataclass(frozen=True)
class Chapter6L200SameSourceResponseRecord:
    work_key: Chapter6L200SameSourceWorkKey
    group_cross_upper: float
    base_cell_enclosed: bool
    group_response_enclosed: bool


@dataclass(frozen=True)
class Chapter6L200SameSourceCrossCover:
    source_state_fingerprint: str
    operator_fingerprint: str
    low_box_radius: float
    finite_band_cross_target: float
    record_count: int
    orthant_cross_uppers: tuple[float, ...]
    uniform_finite_band_cross_upper: float
    exact_work_key_cover: bool
    every_base_cell_enclosed: bool
    every_group_response_enclosed: bool
    finite_band_cross_certified: bool
    finite_l200_response_certified: bool
    nonzero_high_base: bool
    continuum_source: bool
    continuum_coercivity: bool
    full_sphere: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            _valid_sha256(self.source_state_fingerprint)
            and _valid_sha256(self.operator_fingerprint)
            and self.low_box_radius > 0.0
            and self.finite_band_cross_target > 0.0
            and self.record_count
            == 16 * len(CHAPTER6_FINITE_BAND_TAYLOR_GROUPS)
            and len(self.orthant_cross_uppers) == 16
            and self.uniform_finite_band_cross_upper
            < self.finite_band_cross_target
            and self.exact_work_key_cover
            and self.every_base_cell_enclosed
            and self.every_group_response_enclosed
            and self.finite_band_cross_certified
            and not self.finite_l200_response_certified
            and not self.nonzero_high_base
            and not self.continuum_source
            and not self.continuum_coercivity
            and not self.full_sphere
            and self.status
            == "chapter6_l200_same_source_cross_cover_closed"
        )


def _outward_l2(values: Sequence[float]) -> float:
    checked = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("group cross bounds must be real scalars")
        scalar = float(value)
        if not math.isfinite(scalar) or scalar < 0.0:
            raise ValueError("group cross bounds must be finite and nonnegative")
        checked.append(scalar)
    with localcontext() as context:
        context.prec = 100
        context.rounding = ROUND_CEILING
        norm = sum(
            (Decimal.from_float(value) ** 2 for value in checked),
            Decimal(0),
        ).sqrt()
    result = float(norm)
    if Decimal.from_float(result) < norm:
        result = math.nextafter(result, math.inf)
    return result


def evaluate_chapter6_l200_same_source_cross_cover(
    records: Sequence[Chapter6L200SameSourceResponseRecord],
    *,
    source_state_fingerprint: str,
    operator_fingerprint: str,
    low_box_radius: float,
    finite_band_cross_target: float,
) -> Chapter6L200SameSourceCrossCover:
    """Combine nine orthogonal support bounds uniformly over 16 orthants."""

    source = _require_sha256(
        source_state_fingerprint,
        "source_state_fingerprint",
    )
    operator = _require_sha256(operator_fingerprint, "operator_fingerprint")
    radius = _positive_radius(low_box_radius)
    if (
        isinstance(finite_band_cross_target, bool)
        or not isinstance(finite_band_cross_target, Real)
    ):
        raise TypeError("finite_band_cross_target must be a positive real scalar")
    target = float(finite_band_cross_target)
    if not math.isfinite(target) or target <= 0.0:
        raise ValueError("finite_band_cross_target must be positive and finite")
    rows = tuple(records)
    if any(
        not isinstance(row, Chapter6L200SameSourceResponseRecord)
        for row in rows
    ):
        raise TypeError("every response record must have the response type")
    work_contract = validate_chapter6_l200_same_source_work_keys(
        tuple(row.work_key for row in rows),
        source_state_fingerprint=source,
        operator_fingerprint=operator,
        low_box_radius=radius,
    )
    every_cell = bool(
        rows and all(row.base_cell_enclosed is True for row in rows)
    )
    every_response = bool(
        rows and all(row.group_response_enclosed is True for row in rows)
    )
    orthant_uppers: tuple[float, ...] = ()
    uniform = math.inf
    if work_contract.closed:
        by_pair = {row.work_key.key: row for row in rows}
        orthant_uppers = tuple(
            _outward_l2(
                tuple(
                    by_pair[(f"{orthant:04b}", tuple(group))].group_cross_upper
                    for group in CHAPTER6_FINITE_BAND_TAYLOR_GROUPS
                )
            )
            for orthant in range(16)
        )
        uniform = max(orthant_uppers)
    certified = bool(
        work_contract.closed
        and every_cell
        and every_response
        and uniform < target
    )
    return Chapter6L200SameSourceCrossCover(
        source_state_fingerprint=source,
        operator_fingerprint=operator,
        low_box_radius=radius,
        finite_band_cross_target=target,
        record_count=len(rows),
        orthant_cross_uppers=orthant_uppers,
        uniform_finite_band_cross_upper=uniform,
        exact_work_key_cover=work_contract.closed,
        every_base_cell_enclosed=every_cell,
        every_group_response_enclosed=every_response,
        finite_band_cross_certified=certified,
        finite_l200_response_certified=False,
        nonzero_high_base=False,
        continuum_source=False,
        continuum_coercivity=False,
        full_sphere=False,
        status=(
            "chapter6_l200_same_source_cross_cover_closed"
            if certified
            else "chapter6_l200_same_source_cross_cover_open"
        ),
    )
