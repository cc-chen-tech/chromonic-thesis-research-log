from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from chromonic.chapter5_wlc_modal_boundary_layer import (
    Chapter5WLCModalBoundaryLayer,
    evaluate_chapter5_wlc_modal_tail,
)


def test_heat_kernel_spectrum_normalizes_and_recovers_s2_defect():
    alpha = 1.0e4
    layer = Chapter5WLCModalBoundaryLayer(
        persistence_length=100.0,
        localization_parameter=alpha,
    )

    assert layer.heat_kernel_coefficient(0) == pytest.approx(1.0, abs=0.0)
    assert 1.0 - layer.heat_kernel_coefficient(2) == pytest.approx(
        3.0 / (2.0 * alpha),
        rel=8e-5,
    )
    with pytest.raises(FrozenInstanceError):
        layer.localization_parameter = 1.0


def test_exact_positive_term_tail_is_strictly_decreasing_with_even_cutoff():
    layer = Chapter5WLCModalBoundaryLayer(
        persistence_length=100.0,
        localization_parameter=20.0,
    )
    tails = [
        evaluate_chapter5_wlc_modal_tail(layer, degree, summation_tolerance=1e-14)
        for degree in (0, 2, 4, 6)
    ]

    assert all(tail.converged for tail in tails)
    assert all(tail.total_norm > 0.0 for tail in tails)
    assert all(tail.omitted_norm > 0.0 for tail in tails)
    assert all(tail.relative_omitted_norm > 0.0 for tail in tails)
    assert np.all(np.diff([tail.relative_omitted_norm for tail in tails]) < 0.0)


def test_tail_certificate_reports_a_bounded_positive_term_remainder():
    layer = Chapter5WLCModalBoundaryLayer(
        persistence_length=30.0,
        localization_parameter=12.0,
    )
    tail = evaluate_chapter5_wlc_modal_tail(
        layer,
        maximum_degree=8,
        summation_tolerance=1e-12,
    )

    assert tail.converged
    assert tail.terms_evaluated > 5
    assert tail.next_term_bound >= 0.0
    assert tail.next_term_bound <= 1e-12
    assert tail.next_term_bound <= 1e-12 * tail.total_norm


@pytest.mark.parametrize(
    ("persistence_length", "localization_parameter"),
    [
        (0.0, 1.0),
        (-1.0, 1.0),
        (np.inf, 1.0),
        (1.0, 0.0),
        (1.0, -1.0),
        (1.0, np.inf),
    ],
)
def test_boundary_layer_rejects_invalid_controls(
    persistence_length,
    localization_parameter,
):
    with pytest.raises(ValueError):
        Chapter5WLCModalBoundaryLayer(
            persistence_length=persistence_length,
            localization_parameter=localization_parameter,
        )


@pytest.mark.parametrize(
    ("maximum_degree", "summation_tolerance", "maximum_terms"),
    [
        (-2, 1e-12, 1000),
        (3, 1e-12, 1000),
        (2, 0.0, 1000),
        (2, np.inf, 1000),
        (2, 1e-12, 0),
    ],
)
def test_tail_rejects_invalid_controls(
    maximum_degree,
    summation_tolerance,
    maximum_terms,
):
    layer = Chapter5WLCModalBoundaryLayer(10.0, 4.0)
    with pytest.raises(ValueError):
        evaluate_chapter5_wlc_modal_tail(
            layer,
            maximum_degree=maximum_degree,
            summation_tolerance=summation_tolerance,
            maximum_terms=maximum_terms,
        )
    with pytest.raises(ValueError, match="even"):
        layer.heat_kernel_coefficient(1)


def test_extreme_finite_alpha_remains_finite_and_converges():
    narrow = Chapter5WLCModalBoundaryLayer(1.0, 1e-12)
    broad = Chapter5WLCModalBoundaryLayer(1e12, 1e6)

    narrow_tail = evaluate_chapter5_wlc_modal_tail(narrow, 2)
    broad_tail = evaluate_chapter5_wlc_modal_tail(
        broad,
        2000,
        summation_tolerance=1e-12,
        maximum_terms=100_000,
    )

    assert np.isfinite(narrow_tail.relative_omitted_norm)
    assert 0.0 <= narrow_tail.relative_omitted_norm <= 1.0
    assert broad_tail.converged
    assert np.isfinite(broad_tail.total_norm)
    assert 0.0 < broad_tail.relative_omitted_norm < 1.0
