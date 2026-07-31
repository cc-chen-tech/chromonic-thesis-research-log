import pytest

from chromonic.chapter6_wlc_finite_band_cross_taylor import (
    CHAPTER6_FINITE_BAND_TAYLOR_GROUPS,
)
from chromonic.chapter6_wlc_l200_same_source_contract import (
    Chapter6L200SameSourceResponseRecord,
    Chapter6L200SameSourceWorkKey,
    chapter6_l200_operator_fingerprint,
    chapter6_l200_same_source_work_keys,
    chapter6_l200_small_box_orthants,
    evaluate_chapter6_l200_same_source_cross_cover,
    validate_chapter6_l200_same_source_work_keys,
)


STATE = "1" * 64


def _operator_fingerprint(**updates) -> str:
    arguments = {
        "source_state_fingerprint": STATE,
        "angular_basis_maximum_degree": 200,
        "quadrature_points": 808,
        "length_cutoff": 200,
        "precision_bits": 128,
        "beta_hex": "0x1.0000000000000p+0",
        "beta_stacking_energy_hex": "0x1.3333333333333p-2",
        "angular_excluded_scale_hex": "0x1.6666666666666p-1",
        "maier_saupe_strength_hex": "0x1.999999999999ap-2",
        "persistence_length_hex": "0x1.4000000000000p+3",
        "molecular_density_hex": "0x1.5f7c6a149b82dp+1",
        "lambda_effective_hex": "0x1.e51d4af33fe54p+0",
    }
    arguments.update(updates)
    return chapter6_l200_operator_fingerprint(**arguments)


def test_operator_fingerprint_binds_the_source_and_discretization() -> None:
    reference = _operator_fingerprint()

    assert len(reference) == 64
    assert reference != _operator_fingerprint(
        source_state_fingerprint="2" * 64
    )
    assert reference != _operator_fingerprint(quadrature_points=810)
    assert reference != _operator_fingerprint(
        persistence_length_hex="0x1.5000000000000p+3"
    )


def test_small_box_is_partitioned_into_sixteen_closed_orthants() -> None:
    radius = 0.00028125
    orthants = chapter6_l200_small_box_orthants(radius)

    assert len(orthants) == 16
    assert tuple(cell.orthant_id for cell in orthants) == tuple(
        f"{value:04b}" for value in range(16)
    )
    assert all(len(cell.coordinate_bounds) == 4 for cell in orthants)
    assert all(
        bound in ((-radius, 0.0), (0.0, radius))
        for cell in orthants
        for bound in cell.coordinate_bounds
    )
    assert {
        tuple(upper > 0.0 for _, upper in cell.coordinate_bounds)
        for cell in orthants
    } == {
        tuple(bool(value & (1 << shift)) for shift in range(3, -1, -1))
        for value in range(16)
    }


def test_same_source_work_contract_has_exact_16_by_9_cover() -> None:
    operator = _operator_fingerprint()
    keys = chapter6_l200_same_source_work_keys(
        source_state_fingerprint=STATE,
        operator_fingerprint=operator,
        low_box_radius=0.00028125,
    )

    contract = validate_chapter6_l200_same_source_work_keys(
        keys,
        source_state_fingerprint=STATE,
        operator_fingerprint=operator,
        low_box_radius=0.00028125,
    )

    assert len(keys) == 16 * len(CHAPTER6_FINITE_BAND_TAYLOR_GROUPS)
    assert contract.closed
    assert contract.record_count == 144
    assert contract.exact_orthant_cover
    assert contract.exact_support_group_cover
    assert contract.unique_work_keys
    assert contract.single_source_state
    assert contract.single_operator
    assert not contract.finite_l200_response_certified
    assert not contract.nonzero_high_base
    assert not contract.continuum_source
    assert not contract.continuum_coercivity
    assert not contract.full_sphere


@pytest.mark.parametrize("mutation", ("missing", "duplicate", "source", "operator"))
def test_same_source_work_contract_fails_closed_on_key_drift(mutation) -> None:
    operator = _operator_fingerprint()
    keys = list(
        chapter6_l200_same_source_work_keys(
            source_state_fingerprint=STATE,
            operator_fingerprint=operator,
            low_box_radius=0.00028125,
        )
    )
    if mutation == "missing":
        keys.pop()
    elif mutation == "duplicate":
        keys[-1] = keys[0]
    elif mutation == "source":
        keys[-1] = Chapter6L200SameSourceWorkKey(
            source_state_fingerprint="2" * 64,
            operator_fingerprint=keys[-1].operator_fingerprint,
            orthant_id=keys[-1].orthant_id,
            coordinate_bounds=keys[-1].coordinate_bounds,
            support_degrees=keys[-1].support_degrees,
        )
    else:
        keys[-1] = Chapter6L200SameSourceWorkKey(
            source_state_fingerprint=keys[-1].source_state_fingerprint,
            operator_fingerprint="3" * 64,
            orthant_id=keys[-1].orthant_id,
            coordinate_bounds=keys[-1].coordinate_bounds,
            support_degrees=keys[-1].support_degrees,
        )

    contract = validate_chapter6_l200_same_source_work_keys(
        keys,
        source_state_fingerprint=STATE,
        operator_fingerprint=operator,
        low_box_radius=0.00028125,
    )

    assert not contract.closed
    assert contract.status == "chapter6_l200_same_source_work_contract_open"


def _response_records(group_cross_upper=0.001):
    operator = _operator_fingerprint()
    return tuple(
        Chapter6L200SameSourceResponseRecord(
            work_key=key,
            group_cross_upper=group_cross_upper,
            base_cell_enclosed=True,
            group_response_enclosed=True,
        )
        for key in chapter6_l200_same_source_work_keys(
            source_state_fingerprint=STATE,
            operator_fingerprint=operator,
            low_box_radius=0.00028125,
        )
    )


def test_same_source_cross_cover_combines_nine_orthogonal_groups() -> None:
    operator = _operator_fingerprint()
    cover = evaluate_chapter6_l200_same_source_cross_cover(
        _response_records(),
        source_state_fingerprint=STATE,
        operator_fingerprint=operator,
        low_box_radius=0.00028125,
        finite_band_cross_target=0.0190044994426627,
    )

    assert cover.closed
    assert cover.record_count == 144
    assert cover.orthant_cross_uppers == pytest.approx((0.003,) * 16)
    assert cover.uniform_finite_band_cross_upper == pytest.approx(0.003)
    assert cover.finite_band_cross_certified
    assert not cover.finite_l200_response_certified
    assert not cover.nonzero_high_base
    assert not cover.continuum_source
    assert not cover.continuum_coercivity
    assert not cover.full_sphere


def test_same_source_cross_cover_fails_closed_above_target() -> None:
    operator = _operator_fingerprint()
    cover = evaluate_chapter6_l200_same_source_cross_cover(
        _response_records(group_cross_upper=0.01),
        source_state_fingerprint=STATE,
        operator_fingerprint=operator,
        low_box_radius=0.00028125,
        finite_band_cross_target=0.0190044994426627,
    )

    assert cover.uniform_finite_band_cross_upper > cover.finite_band_cross_target
    assert not cover.closed
    assert not cover.finite_band_cross_certified
