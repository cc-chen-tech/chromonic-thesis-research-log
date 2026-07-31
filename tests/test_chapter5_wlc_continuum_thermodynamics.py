from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from chromonic.chapter5_wlc_continuum_multiplier_budget import (
    evaluate_chapter5_wlc_continuum_multiplier_precision_budget,
)
from chromonic.chapter5_wlc_continuum_thermodynamics import (
    Chapter5WLCDensityMultiplierLipschitzEvidence,
    certify_chapter5_wlc_thermodynamic_tail_transfer,
    evaluate_chapter5_wlc_joint_thermodynamic_identity,
    evaluate_chapter5_wlc_preliminary_thermodynamic_envelope,
)
from chromonic.chapter5_wlc_source_completion import (
    certify_chapter5_wlc_source_completion,
)
from chromonic.chapter5_wlc_source_density_tube import (
    Chapter5WLCDensityIntervalResponseEvidence,
    certify_chapter5_wlc_source_density_tube,
)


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


def _source_tube():
    density = 2.365513476625477
    half_width = 9e-7
    evidence = Chapter5WLCDensityIntervalResponseEvidence(
        center_molecular_density=density,
        density_half_width=half_width,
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
    return certify_chapter5_wlc_source_density_tube(
        source_completion=_source_completion(),
        center_molecular_density=density,
        density_half_width=half_width,
        center_low_energy_norm=0.9999749835472883,
        center_high_energy_norm=0.002816270796055858,
        density_response_evidence=evidence,
    )


def _multiplier_budget(source_tube=None):
    tube = _source_tube() if source_tube is None else source_tube
    radii = tube.source_completion.radii_certificate
    return evaluate_chapter5_wlc_continuum_multiplier_precision_budget(
        source_lambda=1.316724184184267,
        finite_lambda_interval=(1.31, 1.32),
        source_majorant_matrix=radii.majorant_matrix,
        source_preconditioned_residual=radii.preconditioned_residual_vector,
        proposed_source_radii=radii.proposed_radius_vector,
        low_multiplier_lipschitz=1.15,
        high_generator_lipschitz=0.71,
    )


def _uniform_multiplier_evidence(tube=None):
    source_tube = _source_tube() if tube is None else tube
    return Chapter5WLCDensityMultiplierLipschitzEvidence(
        density_interval=source_tube.density_interval,
        source_signature="b" * 64,
        low_multiplier_affine_norm=1.12,
        low_multiplier_remainder_frobenius_upper=0.03,
        high_generator_lipschitz=0.71,
        mass_interval_newton_enclosed=True,
        low_multiplier_derivative_enclosed=True,
        high_generator_embedding_enclosed=True,
        status="chapter5_wlc_density_multiplier_lipschitz_enclosed",
    )


def test_joint_thermodynamic_identity_is_triangular_and_exact_on_shell():
    rho_i = 1.9
    rho_n = 2.4
    lambda_i = 1.2
    lambda_n = 1.1
    pressure_i = 0.7
    pressure_n = 0.65
    free_i = -lambda_i * rho_i - pressure_i
    free_n = -lambda_n * rho_n - pressure_n

    result = evaluate_chapter5_wlc_joint_thermodynamic_identity(
        isotropic_density=rho_i,
        nematic_density=rho_n,
        isotropic_physical_lambda=lambda_i,
        nematic_physical_lambda=lambda_n,
        isotropic_pressure=pressure_i,
        nematic_pressure=pressure_n,
        isotropic_free_energy_density=free_i,
        nematic_free_energy_density=free_n,
    )

    assert result.multiplier_residual == pytest.approx(0.1)
    assert result.pressure_residual == pytest.approx(0.05)
    assert result.tangent_residual == pytest.approx(
        result.pressure_residual + rho_n * result.multiplier_residual
    )
    assert result.transform_determinant == 1.0
    assert np.allclose(
        result.pressure_tangent_transform,
        np.array([[1.0, 0.0], [rho_n, 1.0]]),
    )
    assert result.on_shell_identity_closed
    assert result.common_tangent_equivalent_to_multiplier_pressure


def test_joint_thermodynamic_identity_exposes_off_shell_defects():
    result = evaluate_chapter5_wlc_joint_thermodynamic_identity(
        isotropic_density=1.9,
        nematic_density=2.4,
        isotropic_physical_lambda=1.2,
        nematic_physical_lambda=1.1,
        isotropic_pressure=0.7,
        nematic_pressure=0.65,
        isotropic_free_energy_density=-2.98 + 2e-4,
        nematic_free_energy_density=-3.29 - 3e-4,
    )

    assert result.identity_defect == pytest.approx(-5e-4)
    assert not result.on_shell_identity_closed
    assert not result.common_tangent_equivalent_to_multiplier_pressure


def test_preliminary_envelope_couples_free_energy_multiplier_and_pressure():
    tube = _source_tube()
    result = evaluate_chapter5_wlc_preliminary_thermodynamic_envelope(
        source_density_tube=tube,
        center_multiplier_budget=_multiplier_budget(tube),
    )

    assert result.source_density_tube_closed
    assert result.center_multiplier_budget_audited
    assert result.reduced_free_energy_tail_upper > 0.0
    assert result.multiplier_tail_upper > 0.0
    assert result.pressure_tail_upper == pytest.approx(
        result.reduced_free_energy_tail_upper
        + tube.density_interval[1] * result.multiplier_tail_upper
    )
    assert result.tangent_tail_upper == result.reduced_free_energy_tail_upper
    assert not result.multiplier_uniform_over_density
    assert not result.thermodynamic_tail_transfer
    assert not result.joint_interval_newton
    assert not result.continuous_coexistence_root_certified


def test_preliminary_envelope_rejects_mismatched_source_evidence():
    tube = _source_tube()
    budget = _multiplier_budget(tube)
    mismatched = replace(
        tube,
        source_completion=replace(
            tube.source_completion,
            low_radius=1.01 * tube.source_completion.low_radius,
        ),
    )

    with pytest.raises(ValueError, match="same source enclosure"):
        evaluate_chapter5_wlc_preliminary_thermodynamic_envelope(
            source_density_tube=mismatched,
            center_multiplier_budget=budget,
        )


def test_uniform_multiplier_evidence_closes_joint_thermodynamic_transfer():
    tube = _source_tube()
    result = certify_chapter5_wlc_thermodynamic_tail_transfer(
        source_density_tube=tube,
        multiplier_lipschitz_evidence=_uniform_multiplier_evidence(tube),
    )

    assert result.source_density_tube_closed
    assert result.multiplier_uniform_over_density
    assert result.thermodynamic_tail_transfer
    assert result.tangent_tail_upper == result.reduced_free_energy_tail_upper
    assert result.pressure_tail_upper >= (
        result.tangent_tail_upper
        + tube.density_interval[1] * result.multiplier_tail_upper
    )
    assert not result.joint_interval_newton
    assert not result.continuous_coexistence_root_certified
    assert result.status == "chapter5_wlc_thermodynamic_tail_transfer_enclosed"


def test_thermodynamic_transfer_rejects_mismatched_density_interval():
    tube = _source_tube()
    evidence = replace(
        _uniform_multiplier_evidence(tube),
        density_interval=(
            tube.density_interval[0] - 1e-6,
            tube.density_interval[1] + 1e-6,
        ),
    )

    with pytest.raises(ValueError, match="density interval"):
        certify_chapter5_wlc_thermodynamic_tail_transfer(
            source_density_tube=tube,
            multiplier_lipschitz_evidence=evidence,
        )


def test_thermodynamic_transfer_rejects_open_multiplier_evidence():
    tube = _source_tube()
    evidence = replace(
        _uniform_multiplier_evidence(tube),
        high_generator_embedding_enclosed=False,
    )

    with pytest.raises(ValueError, match="multiplier"):
        certify_chapter5_wlc_thermodynamic_tail_transfer(
            source_density_tube=tube,
            multiplier_lipschitz_evidence=evidence,
        )
