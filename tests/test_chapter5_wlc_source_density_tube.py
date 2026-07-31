from __future__ import annotations

from dataclasses import replace

from chromonic.chapter5_wlc_source_completion import (
    certify_chapter5_wlc_source_completion,
)
from chromonic.chapter5_wlc_source_density_tube import (
    Chapter5WLCDensityIntervalResponseEvidence,
    certify_chapter5_wlc_density_high_response_transfer,
    certify_chapter5_wlc_density_low_response_transfer,
    certify_chapter5_wlc_stationary_source_density_derivative,
    certify_chapter5_wlc_source_density_tube,
    evaluate_chapter5_wlc_mass_target_scaling_identity,
)
import numpy as np


def _source_completion():
    return certify_chapter5_wlc_source_completion(
        center_low_response_bound=0.5753919033964776,
        high_response_on_ball=0.035,
        low_residual_bound=6.4e-12,
        high_residual_bound=0.0011068427,
        low_radius=0.001195,
        high_radius=0.001695,
        certified_working_radius=0.004 / 1.9276254511878403,
        low_cubic_response_bound=2.15062450208,
        high_cubic_response_bound=22.5,
        low_quartic_response_bound=39957.8916935803,
        one_high_quartic_response_bound=42.0,
        two_high_quartic_response_bound=103.0,
        center_low_block_certified=True,
        high_block_certified=True,
        residual_certified=True,
        low_cubic_certified=True,
        high_cubic_certified=True,
        low_quartic_certified=True,
        one_high_quartic_certified=True,
        two_high_quartic_certified=True,
        positive_block_structure_certified=True,
        tensor_domain_low_radius=0.00135,
        tensor_domain_high_radius=0.0017,
    )


def _density_response_evidence():
    return Chapter5WLCDensityIntervalResponseEvidence(
        center_molecular_density=2.365513476625477,
        density_half_width=1e-6,
        evidence_signature="a" * 64,
        low_mass_multiplier_gradient_upper=1.2,
        high_mass_multiplier_gradient_upper=0.8,
        density_interval_mass_newton_enclosed=True,
        center_low_response_enclosed=True,
        combined_low_response_uniform=True,
        high_response_uniform=True,
        mass_target_density_correction_enclosed=True,
        status="chapter5_wlc_density_interval_response_enclosed",
    )


def test_mass_target_term_repairs_the_density_scaling_identity():
    density = 2.0
    source = np.asarray([-0.9, -0.2])
    response = np.asarray([[0.4, 0.1], [0.1, 0.2]])
    multiplier_gradient = np.asarray([-1.0, -0.25])
    corrected = (
        (source + response @ source) / (2.0 * density)
        + (multiplier_gradient - source) / density
    )

    result = evaluate_chapter5_wlc_mass_target_scaling_identity(
        molecular_density=density,
        source_coordinates=source,
        fixed_mass_response=response,
        fixed_mass_multiplier_gradient=multiplier_gradient,
        independently_differentiated_source=corrected,
        tolerance=1e-14,
    )

    assert result.mass_target_correction_norm > 0.0
    assert result.uncorrected_identity_defect > 1e-3
    assert result.corrected_identity_defect < 1e-14
    assert result.mass_target_scaling_identity_closed


def test_density_tube_algebra_closes_for_the_p20_root_radius():
    result = certify_chapter5_wlc_source_density_tube(
        source_completion=_source_completion(),
        center_molecular_density=2.365513476625477,
        density_half_width=1e-6,
        center_low_energy_norm=0.9999749835472883,
        center_high_energy_norm=0.002816270796055858,
        density_response_evidence=_density_response_evidence(),
    )

    assert result.closed
    assert result.density_interval[0] < 2.365512476625477
    assert result.density_interval[1] > 2.365514476625477
    assert result.low_mass_target_correction_upper > 0.9
    assert result.high_mass_target_correction_upper > 0.3
    assert result.low_density_image_charge < 4e-6
    assert result.high_density_image_charge < 5e-7
    assert result.low_invariance_slack_after_density > 3e-4
    assert result.high_invariance_slack_after_density > 3e-4
    assert result.scaled_rectangle_inside_tensor_domain
    assert result.density_parameterized_source_tube
    assert result.status == "chapter5_wlc_source_density_tube_certified"

    derivative = certify_chapter5_wlc_stationary_source_density_derivative(
        result
    )
    assert derivative.closed
    assert (
        derivative.low_stationary_derivative_upper
        > result.low_density_derivative_bound
    )
    assert (
        derivative.high_stationary_derivative_upper
        > result.high_density_derivative_bound
    )
    assert derivative.majorant_determinant_lower > 0.0


def test_density_tube_stays_open_without_interval_mass_newton():
    evidence = replace(
        _density_response_evidence(),
        density_interval_mass_newton_enclosed=False,
    )
    result = certify_chapter5_wlc_source_density_tube(
        source_completion=_source_completion(),
        center_molecular_density=2.365513476625477,
        density_half_width=1e-6,
        center_low_energy_norm=0.9999749835472883,
        center_high_energy_norm=0.002816270796055858,
        density_response_evidence=evidence,
    )

    assert not result.closed
    assert not result.density_parameterized_source_tube


def test_density_tube_stays_open_without_uniform_response():
    evidence = replace(
        _density_response_evidence(),
        combined_low_response_uniform=False,
    )
    result = certify_chapter5_wlc_source_density_tube(
        source_completion=_source_completion(),
        center_molecular_density=2.365513476625477,
        density_half_width=1e-6,
        center_low_energy_norm=0.9999749835472883,
        center_high_energy_norm=0.002816270796055858,
        density_response_evidence=evidence,
    )

    assert not result.closed
    assert not result.density_parameterized_source_tube


def test_density_tube_stays_open_without_mass_target_correction():
    evidence = replace(
        _density_response_evidence(),
        mass_target_density_correction_enclosed=False,
    )
    result = certify_chapter5_wlc_source_density_tube(
        source_completion=_source_completion(),
        center_molecular_density=2.365513476625477,
        density_half_width=1e-6,
        center_low_energy_norm=0.9999749835472883,
        center_high_energy_norm=0.002816270796055858,
        density_response_evidence=evidence,
    )

    assert not result.closed
    assert not result.mass_target_density_correction_enclosed
    assert not result.density_parameterized_source_tube


def test_density_tube_rejects_tampered_source_completion():
    source = _source_completion()
    tampered = replace(source, source_enclosed=False)

    try:
        certify_chapter5_wlc_source_density_tube(
            source_completion=tampered,
            center_molecular_density=2.365513476625477,
            density_half_width=1e-6,
            center_low_energy_norm=0.9999749835472883,
            center_high_energy_norm=0.002816270796055858,
            density_response_evidence=_density_response_evidence(),
        )
    except ValueError as error:
        assert "source_completion" in str(error)
    else:
        raise AssertionError("tampered source completion was accepted")


def test_density_response_evidence_rejects_integer_truth_markers():
    evidence = replace(
        _density_response_evidence(),
        high_response_uniform=1,
    )

    assert not evidence.closed


def test_density_low_response_transfer_closes_the_product_low_block():
    result = certify_chapter5_wlc_density_low_response_transfer(
        source_completion=_source_completion(),
        center_molecular_density=2.365513476625477,
        density_half_width=1e-6,
    )

    assert result.closed
    assert result.fixed_density_low_response_upper < 1.0
    assert result.density_response_charge_upper < 1e-6
    assert result.product_low_response_upper < 1.0
    assert result.combined_low_response_uniform
    assert not result.complete_high_response_uniform
    assert not result.continuum_coercivity


def test_density_low_response_transfer_rejects_open_source():
    with_source_open = replace(_source_completion(), source_enclosed=False)

    try:
        certify_chapter5_wlc_density_low_response_transfer(
            source_completion=with_source_open,
            center_molecular_density=2.365513476625477,
            density_half_width=1e-6,
        )
    except ValueError as error:
        assert "source_completion" in str(error)
    else:
        raise AssertionError("open source completion was accepted")


def test_density_high_response_transfer_closes_the_product_high_block():
    result = certify_chapter5_wlc_density_high_response_transfer(
        source_completion=_source_completion(),
        center_molecular_density=2.365513476625477,
        density_half_width=1e-6,
        center_low_energy_norm=0.9999749835472883,
        center_high_energy_norm=0.002816270796055858,
    )

    assert result.closed
    assert result.scaled_low_radius_upper < result.tensor_domain_low_radius
    assert result.scaled_high_radius_upper < result.tensor_domain_high_radius
    assert result.product_high_response_upper < 0.036
    assert result.complete_high_response_uniform
    assert not result.continuum_coercivity
