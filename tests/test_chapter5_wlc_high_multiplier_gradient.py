import pytest

from chromonic.chapter5_wlc_high_multiplier_gradient import (
    certify_chapter5_wlc_high_multiplier_gradient_trace,
)


def test_schur_trace_encloses_the_complete_high_gradient():
    result = certify_chapter5_wlc_high_multiplier_gradient_trace(
        high_degrees=(10, 12),
        normalized_schur_correction_uppers=(0.02, 0.01),
        generator_weight_square_uppers=(0.04, 0.01),
        total_weight_square_sum_upper=0.06,
        projection_tail_normalized_correction_upper=0.005,
        mass_susceptibility_lower=2.0,
        every_explicit_correction_enclosed=True,
        total_weight_tail_enclosed=True,
        projection_tail_enclosed=True,
    )

    assert result.closed
    assert result.explicit_correction_trace_upper == pytest.approx(0.0009)
    assert result.projection_tail_correction_trace_upper == pytest.approx(
        0.0003
    )
    assert result.high_multiplier_gradient_upper == pytest.approx(
        (0.0012 / 2.0) ** 0.5
    )
    assert not result.thermodynamic_derivative_transfer
    assert not result.continuous_coexistence_root_certified


def test_high_multiplier_trace_rejects_unenclosed_projection_tail():
    with pytest.raises(ValueError, match="projection_tail_enclosed"):
        certify_chapter5_wlc_high_multiplier_gradient_trace(
            high_degrees=(10,),
            normalized_schur_correction_uppers=(0.02,),
            generator_weight_square_uppers=(0.04,),
            total_weight_square_sum_upper=0.05,
            projection_tail_normalized_correction_upper=0.005,
            mass_susceptibility_lower=2.0,
            every_explicit_correction_enclosed=True,
            total_weight_tail_enclosed=True,
            projection_tail_enclosed=False,
        )


def test_high_multiplier_trace_rejects_inconsistent_weights():
    with pytest.raises(ValueError, match="explicit generator weights"):
        certify_chapter5_wlc_high_multiplier_gradient_trace(
            high_degrees=(10,),
            normalized_schur_correction_uppers=(0.02,),
            generator_weight_square_uppers=(0.06,),
            total_weight_square_sum_upper=0.05,
            projection_tail_normalized_correction_upper=0.005,
            mass_susceptibility_lower=2.0,
            every_explicit_correction_enclosed=True,
            total_weight_tail_enclosed=True,
            projection_tail_enclosed=True,
        )
