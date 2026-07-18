from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from scripts import check_chapter6_wlc_continuum_occupation as continuum_checker
from scripts import check_chapter6_wlc_source_sobolev as sobolev_checker
from chromonic.chapter6_wlc_continuum_occupation import (
    evaluate_chapter6_continuum_occupation_bound,
    evaluate_chapter6_continuum_occupation_radius,
)
from chromonic.chapter6_wlc_source_contraction import (
    evaluate_chapter6_fixed_density_susceptibility_block,
)
from chromonic.chapter6_wlc_source_sobolev import (
    chapter6_wlc_h1_interaction_ratio,
    evaluate_chapter6_wlc_gradient_envelope,
    evaluate_chapter6_wlc_sobolev_contraction_budget,
    evaluate_chapter6_wlc_sobolev_source_tail,
)
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)


@pytest.fixture(scope="module")
def corrected_degree_sixty_root():
    return continuum_checker.shifted_checker._authoritative_roots()[60]


@pytest.fixture(scope="module")
def zero_shift_occupation(corrected_degree_sixty_root):
    return evaluate_chapter6_continuum_occupation_bound(
        corrected_degree_sixty_root,
        field_error_bound=0.0,
        angular_excluded_scale=0.7,
        barta_grid_points=5001,
    )


@pytest.fixture(scope="module")
def gradient_envelope(corrected_degree_sixty_root, zero_shift_occupation):
    return evaluate_chapter6_wlc_gradient_envelope(
        corrected_degree_sixty_root,
        zero_shift_occupation,
        smoothing_time=0.6,
    )


@pytest.fixture(scope="module")
def authoritative_sobolev_row():
    return sobolev_checker._evaluate_authoritative_row(80, None)


def test_gradient_envelope_closes_semigroup_and_exact_length_sum(
    gradient_envelope,
) -> None:
    result = gradient_envelope
    alpha = result.potential_upper_exponent + result.spectral_decay_rate
    expected_peak = result.smoothing_time
    if alpha < 0.0:
        expected_peak = min(result.smoothing_time, -0.5 / alpha)
    expected_short = (
        2.0
        * result.potential_magnitude_bound
        * math.sqrt(result.persistence_length * expected_peak / math.e)
        * math.exp(alpha * expected_peak)
    )
    expected_smoothing = (
        math.sqrt(
            result.persistence_length
            / (math.e * result.smoothing_time)
        )
        + 2.0
        * result.potential_magnitude_bound
        * math.sqrt(
            result.persistence_length * result.smoothing_time / math.e
        )
    )
    expected_long = expected_smoothing * math.exp(
        result.spectral_decay_rate * result.smoothing_time
    )
    ratio = math.exp(-result.spectral_decay_rate)
    expected_length_sum = ratio / (1.0 - ratio) ** 2
    expected_aggregate = (
        2.0
        * result.activity_prefactor
        * result.gradient_decay_constant
        * result.semigroup_decay_prefactor
        * expected_length_sum
    )

    assert result.short_time_peak == pytest.approx(expected_peak)
    assert result.short_time_envelope_constant == pytest.approx(expected_short)
    assert result.long_time_smoothing_operator_bound == pytest.approx(
        expected_smoothing
    )
    assert result.long_time_envelope_constant == pytest.approx(expected_long)
    assert result.gradient_decay_constant == pytest.approx(
        max(expected_short, expected_long)
    )
    assert result.geometric_ratio == pytest.approx(ratio)
    assert result.geometric_first_moment == pytest.approx(expected_length_sum)
    assert result.aggregate_gradient_bound == pytest.approx(expected_aggregate)
    assert result.normalized_gradient_bound == pytest.approx(
        expected_aggregate / result.molecular_density
    )
    assert result.exact_length_sum_closed
    assert result.gradient_envelope_closed
    assert 1100.0 < result.normalized_gradient_bound < 1250.0


def test_h1_interaction_ratio_uses_first_omitted_even_mode() -> None:
    density = 2.74598432547
    excluded = 0.7
    ratios = []
    for cutoff in (80, 120, 160, 200):
        result = chapter6_wlc_h1_interaction_ratio(
            cutoff,
            density,
            excluded,
        )
        next_degree = cutoff + 2
        expected = (
            2.0
            * excluded
            * density
            * -chapter6_onsager_even_eigenvalue_closed_form(next_degree)
            / (next_degree * (next_degree + 1.0))
        )
        assert result.maximum_degree == cutoff
        assert result.next_even_degree == next_degree
        assert result.interaction_h1_ratio == pytest.approx(expected)
        assert 0.0 < result.recurrence_ratio < 1.0
        assert result.recurrence_monotone_closed
        ratios.append(result.interaction_h1_ratio)

    assert np.all(np.diff(ratios) < 0.0)
    scaled = np.asarray(ratios) * np.asarray([82, 122, 162, 202]) ** 5
    assert np.max(scaled) / np.min(scaled) < 1.08


def test_source_tail_converts_h1_bound_to_energy_residual(
    gradient_envelope,
) -> None:
    result = evaluate_chapter6_wlc_sobolev_source_tail(
        gradient_envelope,
        maximum_degree=60,
        angular_excluded_scale=0.7,
    )

    assert result.energy_residual_squared_bound == pytest.approx(
        result.interaction_ratio.interaction_h1_ratio
        * gradient_envelope.normalized_gradient_bound**2
    )
    assert result.energy_residual_bound == pytest.approx(
        math.sqrt(result.energy_residual_squared_bound)
    )
    assert result.inverse_fifth_scaled_ratio == pytest.approx(
        result.interaction_ratio.interaction_h1_ratio
        * result.next_even_degree**5
    )
    assert result.source_specific_residual_closed
    assert not result.finite_low_block_certified
    assert not result.low_projection_certified
    assert not result.source_specific_p2_certified
    assert not result.continuum_source_enclosed
    assert not result.continuum_coercivity


def test_sobolev_budget_uses_full_embedding_and_multiplier(
    corrected_degree_sixty_root,
    zero_shift_occupation,
    gradient_envelope,
) -> None:
    root = corrected_degree_sixty_root
    tail = evaluate_chapter6_wlc_sobolev_source_tail(
        gradient_envelope,
        maximum_degree=60,
        angular_excluded_scale=0.7,
    )
    low = evaluate_chapter6_fixed_density_susceptibility_block(
        root,
        beta_stacking_energy=0.3,
        angular_excluded_scale=0.7,
        maier_saupe_strength=0.4,
    )
    radius = evaluate_chapter6_continuum_occupation_radius(
        root,
        source_tail_linf_bound=0.0,
        angular_excluded_scale=0.7,
        maximum_low_mode_error=0.15,
        radius_tolerance=1e-6,
        barta_grid_points=5001,
    )
    result = evaluate_chapter6_wlc_sobolev_contraction_budget(
        tail,
        low,
        zero_shift_occupation,
        radius,
    )

    state = root.result.state
    expected_embedding_squared = (
        2.0
        * 0.7
        * state.target_molecular_density
        * state.basis.onsager_eigenvalues[0]
        + 0.4 * state.target_molecular_density
    )
    assert result.center_block_operator_bound == pytest.approx(
        result.low_response_bound + result.high_response_bound
    )
    assert result.total_interaction_embedding_squared == pytest.approx(
        expected_embedding_squared
    )
    assert result.candidate_energy_error_bound == pytest.approx(
        tail.energy_residual_bound
        / (1.0 - result.center_block_operator_bound)
    )
    assert result.candidate_field_error_bound == pytest.approx(
        result.total_interaction_embedding
        * result.candidate_energy_error_bound
    )
    assert result.candidate_multiplier_error_bound == pytest.approx(
        result.candidate_field_error_bound
    )
    assert result.candidate_total_generator_error_bound == pytest.approx(
        2.0 * result.candidate_field_error_bound
    )
    assert result.sobolev_budget_closed
    assert not result.candidate_radius_subordinate
    assert not result.continuum_source_enclosed

    promoted = replace(result, continuum_source_enclosed=True)
    assert promoted.continuum_source_enclosed
    assert not promoted.closed


@pytest.mark.parametrize(
    ("kind", "value", "error"),
    [
        ("smoothing", 0.0, ValueError),
        ("smoothing", True, TypeError),
        ("degree", 61, ValueError),
        ("degree", True, TypeError),
        ("density", 0.0, ValueError),
        ("excluded", -0.1, ValueError),
    ],
)
def test_sobolev_source_rejects_invalid_scalars(
    corrected_degree_sixty_root,
    zero_shift_occupation,
    kind,
    value,
    error,
) -> None:
    if kind == "smoothing":
        with pytest.raises(error):
            evaluate_chapter6_wlc_gradient_envelope(
                corrected_degree_sixty_root,
                zero_shift_occupation,
                smoothing_time=value,
            )
    else:
        arguments = {
            "maximum_degree": 60,
            "molecular_density": 2.7,
            "angular_excluded_scale": 0.7,
        }
        argument_name = {
            "degree": "maximum_degree",
            "density": "molecular_density",
            "excluded": "angular_excluded_scale",
        }[kind]
        arguments[argument_name] = value
        with pytest.raises(error):
            chapter6_wlc_h1_interaction_ratio(**arguments)


def test_gradient_envelope_rejects_shifted_or_foreign_occupation(
    corrected_degree_sixty_root,
    zero_shift_occupation,
) -> None:
    with pytest.raises(ValueError, match="zero-shift"):
        evaluate_chapter6_wlc_gradient_envelope(
            corrected_degree_sixty_root,
            replace(zero_shift_occupation, field_error_bound=0.01),
        )
    with pytest.raises(ValueError, match="same source"):
        evaluate_chapter6_wlc_gradient_envelope(
            replace(corrected_degree_sixty_root, converged=False),
            zero_shift_occupation,
        )


def test_source_sobolev_checker_smoke_closes(
    authoritative_sobolev_row,
) -> None:
    row, field = authoritative_sobolev_row

    def evaluator(maximum_degree, initial_field):
        assert maximum_degree == 80
        assert initial_field is None
        return row, field

    assert sobolev_checker.main(
        ["--mode", "smoke"],
        row_evaluator=evaluator,
    ) == 0


def test_source_sobolev_checker_rejects_claim_promotion(
    authoritative_sobolev_row,
) -> None:
    row, _ = authoritative_sobolev_row

    assert sobolev_checker._failed_gate(row, expected_maximum_degree=80) is None
    assert not row.candidate_radius_subordinate
    assert (
        sobolev_checker._failed_gate(
            replace(row, continuum_source_enclosed=True),
            expected_maximum_degree=80,
        )
        == "claim_boundary"
    )
