from __future__ import annotations

import math

import pytest

from chromonic.chapter6_wlc_arb_block_jet import _load_flint
from chromonic.chapter6_wlc_arb_modal_fiber import (
    _fiber_axis,
    _sector_frobenius_upper,
    evaluate_chapter6_arb_modal_fiber_cell,
)
from chromonic.chapter6_wlc_arb_symmetric_tensor import (
    chapter6_symmetric_fourth_frame,
)


def test_fiber_axis_must_index_the_modal_frame() -> None:
    assert _fiber_axis(4, 6) == 4
    assert _fiber_axis(5, 6) == 5
    with pytest.raises(ValueError, match="index the modal frame"):
        _fiber_axis(6, 6)
    with pytest.raises(TypeError, match="must be an integer"):
        _fiber_axis(True, 6)


def test_sector_frobenius_uses_the_selected_fiber_axis() -> None:
    arb, _, _ = _load_flint()
    components = {
        (4, 0): arb(3),
        (3, 1): arb(2),
    }

    fiber_free = _sector_frobenius_upper(
        components,
        fiber_axis=1,
        mixed=False,
    )
    mixed = _sector_frobenius_upper(
        components,
        fiber_axis=1,
        mixed=True,
    )

    assert math.isclose(fiber_free, 3.0, rel_tol=1e-15)
    assert math.isclose(mixed, 4.0, rel_tol=1e-15)


def test_modal_fiber_rejects_mode_data_that_do_not_match_frame() -> None:
    frame = chapter6_symmetric_fourth_frame(6)

    with pytest.raises(ValueError, match="match the frame dimension"):
        evaluate_chapter6_arb_modal_fiber_cell(
            generator=[[0.0]],
            gaunt_matrices=([[1.0]],) * 5,
            interaction_weights=(1.0,) * 5,
            activity_prefactor=1.0,
            target_molecular_density=1.0,
            coordinate_lower=-0.01,
            coordinate_upper=0.01,
            lambda_predictor=0.0,
            lambda_domain_radius=0.01,
            reference_spectral_gap=1.0,
            source_lambda=0.0,
            direction_multiplier_predictors=(),
            frame=frame,
            fiber_axis=4,
        )
