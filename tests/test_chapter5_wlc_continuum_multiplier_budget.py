import numpy as np
import pytest

from chromonic.chapter5_wlc_continuum_multiplier_budget import (
    evaluate_chapter5_wlc_continuum_multiplier_precision_budget,
)


def _budget(**overrides):
    keyword = dict(
        source_lambda=1.25,
        finite_lambda_interval=(1.249, 1.251),
        source_majorant_matrix=np.array(
            [[0.2, 0.3], [0.1, 0.1]],
            dtype=float,
        ),
        source_preconditioned_residual=(1e-10, 2e-3),
        proposed_source_radii=(0.01, 0.01),
        low_multiplier_lipschitz=1.0,
        high_generator_lipschitz=0.5,
    )
    keyword.update(overrides)
    return evaluate_chapter5_wlc_continuum_multiplier_precision_budget(
        **keyword
    )


def test_multiplier_budget_quantifies_an_insufficient_source_tail():
    result = _budget()

    assert result.audited
    assert not result.multiplier_precision_sufficient
    assert result.current_multiplier_error_upper > result.available_lambda_slack
    assert (
        0.0
        < result.high_residual_ceiling_lower
        < result.current_high_residual
    )
    assert result.certified_bound_reduction_factor > 1.0
    assert result.current_displacement_upper[0] < result.proposed_source_radii[0]
    assert result.current_displacement_upper[1] < result.proposed_source_radii[1]
    assert not result.density_parameterized_multiplier_transfer
    assert not result.thermodynamic_tail_transfer
    assert result.status == "chapter5_wlc_continuum_multiplier_budget_insufficient"


def test_multiplier_budget_accepts_a_tail_below_the_derived_ceiling():
    open_budget = _budget()
    result = _budget(
        source_preconditioned_residual=(
            1e-10,
            0.5 * open_budget.high_residual_ceiling_lower,
        )
    )

    assert result.audited
    assert result.multiplier_precision_sufficient
    assert result.current_multiplier_error_upper < result.available_lambda_slack
    assert result.status == "chapter5_wlc_continuum_multiplier_budget_sufficient"


def test_multiplier_budget_fails_closed_when_the_majorant_is_not_contractive():
    with pytest.raises(ValueError, match="positive contraction"):
        _budget(
            source_majorant_matrix=np.array(
                [[0.8, 0.8], [0.8, 0.8]],
                dtype=float,
            )
        )


@pytest.mark.parametrize(
    ("name", "value"),
    (
        ("finite_lambda_interval", (1.251, 1.249)),
        ("source_preconditioned_residual", (0.0, -1.0)),
        ("proposed_source_radii", (0.0, 0.1)),
        ("low_multiplier_lipschitz", -1.0),
        ("high_generator_lipschitz", float("nan")),
    ),
)
def test_multiplier_budget_rejects_invalid_inputs(name, value):
    with pytest.raises((TypeError, ValueError)):
        _budget(**{name: value})
