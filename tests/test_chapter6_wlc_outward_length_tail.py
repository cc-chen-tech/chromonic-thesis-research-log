from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from scripts import check_chapter6_wlc_outward_length_tail as outward_checker
from chromonic.chapter6_wlc_outward_length_tail import (
    chapter6_geometric_moment_tail,
    evaluate_chapter6_wlc_outward_length_tail,
)


TAU = 0.2247148367922813
ACTIVITY = 0.7408182206817179
DENSITY = 2.745984325468291
EMBEDDING = 2.0292267479275656
FIELD_RADIUS = 0.025
OUTWARD_ALLOWANCE = 28.3434


def _authoritative_scale_result(length_cutoff: int = 200):
    return evaluate_chapter6_wlc_outward_length_tail(
        spectral_decay_rate=TAU,
        activity_prefactor=ACTIVITY,
        molecular_density=DENSITY,
        total_interaction_embedding=EMBEDDING,
        working_field_radius=FIELD_RADIUS,
        outward_tensor_variation_allowance=OUTWARD_ALLOWANCE,
        length_cutoff=length_cutoff,
    )


@pytest.mark.parametrize("order", range(5))
def test_geometric_moment_tail_matches_direct_sum(order: int) -> None:
    ratio = 0.73
    first_length = 11
    direct = sum(
        n**order * ratio**n
        for n in range(first_length, 10000)
    )

    result = chapter6_geometric_moment_tail(
        ratio,
        first_length,
        order,
    )

    assert result == pytest.approx(direct, rel=2e-14)


def test_outward_tail_uses_global_multiplier_moments_and_energy_radius() -> None:
    result = _authoritative_scale_result()

    expected_second = (
        4.0
        * ACTIVITY
        * EMBEDDING**2
        * result.global_third_moment
        / DENSITY
    )
    expected_third = (
        8.0
        * ACTIVITY
        * EMBEDDING**3
        * result.global_fourth_moment
        + 6.0
        * ACTIVITY
        * EMBEDDING
        * result.global_third_moment
        * expected_second
    ) / DENSITY
    expected_diagonal = (
        8.0
        * ACTIVITY
        * EMBEDDING**4
        * result.tail_fourth_moment
        + 6.0
        * ACTIVITY
        * EMBEDDING**2
        * result.tail_third_moment
        * expected_second
        + ACTIVITY
        * EMBEDDING
        * result.tail_second_moment
        * expected_third
    ) / DENSITY

    assert result.shifted_spectral_gap == pytest.approx(
        TAU - 2.0 * FIELD_RADIUS
    )
    assert result.geometric_ratio == pytest.approx(
        math.exp(-result.shifted_spectral_gap)
    )
    assert result.working_energy_radius == pytest.approx(
        FIELD_RADIUS / EMBEDDING
    )
    assert result.multiplier_second_derivative_bound == pytest.approx(
        expected_second
    )
    assert result.multiplier_third_derivative_bound == pytest.approx(
        expected_third
    )
    assert result.diagonal_fourth_derivative_tail_bound == pytest.approx(
        expected_diagonal
    )
    assert result.polarization_constant == pytest.approx(4.0**4 / math.factorial(4))
    assert result.multilinear_fourth_derivative_tail_bound == pytest.approx(
        result.polarization_constant * expected_diagonal
    )
    assert result.tail_tensor_variation_bound == pytest.approx(
        result.multilinear_fourth_derivative_tail_bound
        * result.working_energy_radius
    )


def test_authoritative_scale_tail_charge_is_small_but_not_certified() -> None:
    result = _authoritative_scale_result()

    assert result.activity_prefactor == pytest.approx(ACTIVITY)
    assert result.multiplier_second_derivative_bound == pytest.approx(
        28613.2645560,
        rel=2e-11,
    )
    assert result.multiplier_third_derivative_bound == pytest.approx(
        607853865.453,
        rel=2e-11,
    )
    assert result.diagonal_fourth_derivative_tail_bound == pytest.approx(
        0.0556247603080,
        rel=2e-11,
    )
    assert result.tail_tensor_variation_bound == pytest.approx(
        0.00730981366701,
        rel=2e-11,
    )
    assert result.remaining_finite_tensor_variation_allowance == pytest.approx(
        OUTWARD_ALLOWANCE - result.tail_tensor_variation_bound
    )
    assert result.length_tail_budget_positive
    assert result.geometric_moment_formula_closed
    assert result.closed
    assert not result.finite_length_interval_certified
    assert not result.finite_angular_interval_certified
    assert not result.finite_low_tensor_certified
    assert not result.finite_low_block_certified
    assert not result.low_projection_certified
    assert not result.source_specific_p2_certified
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity

    promoted = replace(result, finite_length_interval_certified=True)
    assert not promoted.closed


def test_length_tail_decreases_with_cutoff() -> None:
    cutoffs = (150, 175, 200, 225)
    charges = np.asarray(
        [
            _authoritative_scale_result(cutoff).tail_tensor_variation_bound
            for cutoff in cutoffs
        ]
    )

    assert np.all(charges > 0.0)
    assert np.all(np.diff(charges) < 0.0)
    assert charges[0] > 1.0
    assert charges[-1] < 2e-4


@pytest.mark.parametrize(
    ("replacement", "error"),
    [
        ({"spectral_decay_rate": 0.0}, ValueError),
        ({"spectral_decay_rate": 0.05}, ValueError),
        ({"activity_prefactor": 0.0}, ValueError),
        ({"molecular_density": True}, TypeError),
        ({"total_interaction_embedding": -1.0}, ValueError),
        ({"working_field_radius": 0.0}, ValueError),
        ({"outward_tensor_variation_allowance": 0.0}, ValueError),
        ({"length_cutoff": 0}, ValueError),
        ({"length_cutoff": 10.5}, TypeError),
    ],
)
def test_outward_tail_rejects_invalid_inputs(replacement, error) -> None:
    arguments = {
        "spectral_decay_rate": TAU,
        "activity_prefactor": ACTIVITY,
        "molecular_density": DENSITY,
        "total_interaction_embedding": EMBEDDING,
        "working_field_radius": FIELD_RADIUS,
        "outward_tensor_variation_allowance": OUTWARD_ALLOWANCE,
        "length_cutoff": 200,
    }
    arguments.update(replacement)

    with pytest.raises(error):
        evaluate_chapter6_wlc_outward_length_tail(**arguments)


@pytest.mark.parametrize(
    ("ratio", "first_length", "order", "error"),
    [
        (0.0, 1, 2, ValueError),
        (1.0, 1, 2, ValueError),
        (True, 1, 2, TypeError),
        (0.5, 0, 2, ValueError),
        (0.5, True, 2, TypeError),
        (0.5, 1, 5, ValueError),
        (0.5, 1, 2.5, TypeError),
    ],
)
def test_geometric_moment_tail_rejects_invalid_inputs(
    ratio,
    first_length,
    order,
    error,
) -> None:
    with pytest.raises(error):
        chapter6_geometric_moment_tail(ratio, first_length, order)


@pytest.fixture(scope="module")
def outward_checker_smoke_row():
    return outward_checker._evaluate_smoke_row()


def test_outward_length_tail_checker_smoke_closes(
    outward_checker_smoke_row,
) -> None:
    assert outward_checker.main(
        ["--mode", "smoke"],
        row_evaluator=lambda full: outward_checker_smoke_row,
    ) == 0


def test_outward_length_tail_checker_recomputes_tail_identity(
    outward_checker_smoke_row,
) -> None:
    row = outward_checker_smoke_row
    assert outward_checker._failed_gate(row) is None
    assert (
        outward_checker._failed_gate(
            replace(
                row,
                activity_prefactor=row.semigroup_decay_prefactor,
            )
        )
        == "source"
    )
    assert (
        outward_checker._failed_gate(
            replace(
                row,
                tail_tensor_variation_bound=(
                    row.tail_tensor_variation_bound
                    / row.working_energy_radius
                ),
            )
        )
        == "tail_identity"
    )


@pytest.mark.parametrize(
    "flag",
    [
        "finite_length_interval_certified",
        "finite_angular_interval_certified",
        "finite_low_tensor_certified",
        "finite_low_block_certified",
        "low_projection_certified",
        "source_specific_p2_certified",
        "continuum_source_enclosed",
        "continuum_coercivity",
    ],
)
def test_outward_length_tail_checker_rejects_claim_promotion(
    outward_checker_smoke_row,
    flag,
) -> None:
    assert outward_checker._failed_gate(
        replace(outward_checker_smoke_row, **{flag: True})
    ) == "claim_boundary"
