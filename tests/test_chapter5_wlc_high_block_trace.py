import pytest

from chromonic.chapter5_wlc_high_block_trace import (
    certify_chapter5_wlc_high_block_trace,
)


def _arguments():
    return dict(
        high_degrees=(10, 12),
        normalized_diagonal_response_uppers=(0.03, 0.04),
        generator_weight_square_uppers=(0.2, 0.1),
        total_weight_square_sum_upper=0.5,
        projection_tail_normalized_response_upper=0.05,
        every_explicit_diagonal_enclosed=True,
        total_weight_tail_enclosed=True,
        projection_tail_enclosed=True,
        positive_fixed_mass_response_certified=True,
    )


def test_high_block_trace_adds_explicit_diagonal_and_complete_tail():
    result = certify_chapter5_wlc_high_block_trace(**_arguments())

    assert result.closed
    assert result.explicit_diagonal_trace_upper == pytest.approx(0.01)
    assert result.projection_tail_trace_upper == pytest.approx(0.025)
    assert result.complete_high_response_upper == pytest.approx(0.035)
    assert result.high_block_trace_enclosed
    assert not result.continuum_source_enclosed


def test_high_block_trace_fails_closed_without_positive_schur_structure():
    arguments = _arguments()
    arguments["positive_fixed_mass_response_certified"] = False

    result = certify_chapter5_wlc_high_block_trace(**arguments)

    assert not result.closed
    assert not result.high_block_trace_enclosed


def test_high_block_trace_rejects_explicit_weight_larger_than_total():
    arguments = _arguments()
    arguments["total_weight_square_sum_upper"] = 0.29

    with pytest.raises(ValueError, match="weights exceed"):
        certify_chapter5_wlc_high_block_trace(**arguments)
