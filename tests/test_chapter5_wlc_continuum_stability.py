import numpy as np
import pytest

from chromonic.chapter5_wlc_continuum_stability import (
    chapter5_wlc_physical_quotient_matrix,
    evaluate_chapter5_wlc_continuum_coercivity,
)


def test_positive_continuum_certificate_requires_all_outward_enclosures():
    certificate = evaluate_chapter5_wlc_continuum_coercivity(
        maximum_degree=12,
        molecular_density=2.36,
        finite_physical_ratio_lower_bound=0.42,
        finite_physical_ratio_upper_bound=0.43,
        source_error_bound=0.03,
        high_tail_bound=0.22,
        low_block_error_bound=0.04,
        goldstone_quotient_error_bound=0.02,
        finite_interval_certified=True,
        source_enclosed=True,
        high_tail_enclosed=True,
        low_block_enclosed=True,
        goldstone_quotient_enclosed=True,
    )

    assert certificate.continuum_identified
    assert certificate.coercive
    assert not certificate.negative_discrete_mode
    assert certificate.continuum_lower_ratio == pytest.approx(0.11)
    assert certificate.status == "continuum_coercivity_certified"


def test_physical_quotient_removes_susceptibility_mapped_rotations():
    susceptibility = np.eye(4)
    whitened = np.diag([0.0, 0.0, 0.42, 1.10])
    tangents = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        dtype=float,
    )

    quotient = chapter5_wlc_physical_quotient_matrix(
        susceptibility_metric=susceptibility,
        whitened_hessian=whitened,
        goldstone_tangents=tangents,
    )

    assert np.array_equal(quotient, np.diag([0.42, 1.10]))
    assert not quotient.flags.writeable


def test_physical_quotient_uses_nontrivial_susceptibility_mapping():
    susceptibility = np.array(
        [
            [2.0, 0.6, 0.2, 0.0],
            [0.6, 1.7, 0.0, 0.1],
            [0.2, 0.0, 1.3, 0.2],
            [0.0, 0.1, 0.2, 1.1],
        ]
    )
    tangents = np.array(
        [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]],
        dtype=float,
    )
    eigenvalues, eigenvectors = np.linalg.eigh(susceptibility)
    half = np.dot(
        eigenvectors * np.sqrt(eigenvalues)[None, :],
        eigenvectors.T,
    )
    mapped = np.dot(half, tangents.T)
    tangent_basis = np.linalg.qr(mapped, mode="complete")[0]
    physical_basis = tangent_basis[:, 2:]
    whitened = np.dot(
        physical_basis * np.array([0.42, 1.10])[None, :],
        physical_basis.T,
    )

    quotient = chapter5_wlc_physical_quotient_matrix(
        susceptibility_metric=susceptibility,
        whitened_hessian=whitened,
        goldstone_tangents=tangents,
    )

    assert np.linalg.eigvalsh(quotient) == pytest.approx([0.42, 1.10])


def test_negative_discrete_mode_is_decisive_only_for_enclosed_source():
    certificate = evaluate_chapter5_wlc_continuum_coercivity(
        maximum_degree=12,
        molecular_density=2.36,
        finite_physical_ratio_lower_bound=-0.08,
        finite_physical_ratio_upper_bound=-0.04,
        source_error_bound=0.0,
        high_tail_bound=0.0,
        low_block_error_bound=0.0,
        goldstone_quotient_error_bound=0.0,
        finite_interval_certified=True,
        source_enclosed=True,
        high_tail_enclosed=False,
        low_block_enclosed=True,
        goldstone_quotient_enclosed=True,
    )

    assert certificate.continuum_identified
    assert not certificate.coercive
    assert certificate.negative_discrete_mode
    assert certificate.continuum_upper_ratio == pytest.approx(-0.04)
    assert certificate.status == "negative_discrete_mode_certified"


def test_negative_discrete_mode_pays_source_and_quotient_error_budget():
    certificate = evaluate_chapter5_wlc_continuum_coercivity(
        maximum_degree=12,
        molecular_density=2.36,
        finite_physical_ratio_lower_bound=-0.08,
        finite_physical_ratio_upper_bound=-0.04,
        source_error_bound=0.03,
        high_tail_bound=0.0,
        low_block_error_bound=0.0,
        goldstone_quotient_error_bound=0.02,
        finite_interval_certified=True,
        source_enclosed=True,
        high_tail_enclosed=False,
        low_block_enclosed=True,
        goldstone_quotient_enclosed=True,
    )

    assert not certificate.continuum_identified
    assert not certificate.negative_discrete_mode
    assert certificate.continuum_upper_ratio == pytest.approx(0.01)
    assert certificate.status == "continuum_coercivity_open"


def test_floating_galerkin_diagnostic_fails_closed():
    certificate = evaluate_chapter5_wlc_continuum_coercivity(
        maximum_degree=12,
        molecular_density=2.36551231444,
        finite_physical_ratio_lower_bound=0.424474538284,
        finite_physical_ratio_upper_bound=0.424474538284,
        source_error_bound=0.0,
        high_tail_bound=0.22414572,
        low_block_error_bound=0.0,
        goldstone_quotient_error_bound=0.0,
        finite_interval_certified=False,
        source_enclosed=False,
        high_tail_enclosed=False,
        low_block_enclosed=False,
        goldstone_quotient_enclosed=False,
    )

    assert not certificate.continuum_identified
    assert not certificate.coercive
    assert not certificate.negative_discrete_mode
    assert certificate.status == "continuum_coercivity_open"
    assert set(certificate.missing_enclosures) == {
        "finite_interval",
        "source",
        "high_tail",
        "low_block",
        "goldstone_quotient",
    }


@pytest.mark.parametrize(
    "name,value",
    [
        ("maximum_degree", 11),
        ("molecular_density", 0.0),
        ("source_error_bound", -1.0),
        ("finite_physical_ratio_lower_bound", 0.5),
    ],
)
def test_invalid_certificate_inputs_are_rejected(name, value):
    arguments = dict(
        maximum_degree=12,
        molecular_density=2.36,
        finite_physical_ratio_lower_bound=0.42,
        finite_physical_ratio_upper_bound=0.43,
        source_error_bound=0.03,
        high_tail_bound=0.22,
        low_block_error_bound=0.04,
        goldstone_quotient_error_bound=0.02,
        finite_interval_certified=True,
        source_enclosed=True,
        high_tail_enclosed=True,
        low_block_enclosed=True,
        goldstone_quotient_enclosed=True,
    )
    if name == "finite_physical_ratio_lower_bound":
        arguments["finite_physical_ratio_upper_bound"] = 0.4
    arguments[name] = value
    with pytest.raises((TypeError, ValueError)):
        evaluate_chapter5_wlc_continuum_coercivity(**arguments)
