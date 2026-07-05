import numpy as np
import pytest


def test_flory_huggins_critical_chi_matches_mrad_values():
    from chromonic.crowding import flory_huggins_chi_app, flory_huggins_chi_critical

    assert flory_huggins_chi_critical(1, 1) == 2.0
    assert np.isclose(flory_huggins_chi_critical(100, 1), 0.605)
    assert flory_huggins_chi_app(100) == 0.6


def test_flory_huggins_chi_diagnostic_reports_phase_margin():
    from chromonic.crowding import diagnose_flory_huggins_chi

    diagnostic = diagnose_flory_huggins_chi(chi_eff=0.92, solute_lattice_sites=100, solvent_lattice_sites=1)

    assert np.isclose(diagnostic.chi_critical, 0.605)
    assert diagnostic.chi_app == 0.6
    assert np.isclose(diagnostic.phase_separation_margin, 0.315)
    assert diagnostic.is_phase_separating is True


def test_flory_huggins_chi_diagnostic_reports_subcritical_margin():
    from chromonic.crowding import diagnose_flory_huggins_chi

    diagnostic = diagnose_flory_huggins_chi(chi_eff=0.55, solute_lattice_sites=100, solvent_lattice_sites=1)

    assert diagnostic.phase_separation_margin < 0.0
    assert diagnostic.is_phase_separating is False


def test_screened_nematic_penalty_matches_positive_linear_projection():
    from chromonic.crowding import fit_screened_nematic_penalty_to_linear_shift
    from chromonic.phase import project_length_residual

    lengths = np.arange(1, 13, dtype=float)
    target_linear_shift = 0.000661668225711

    result = fit_screened_nematic_penalty_to_linear_shift(
        lengths=lengths,
        target_linear_shift=target_linear_shift,
        screening_length=4.0,
    )
    projection = project_length_residual(
        lengths,
        result.gauge_adjusted_chemical_potential_shifts,
        basis_order=2,
    )

    assert result.kind == "screened_nematic_penalty"
    assert result.amplitude > 0.0
    assert np.all(result.raw_chemical_potential_shifts > 0.0)
    assert abs(projection.coefficients[0]) < 1e-12
    assert np.isclose(projection.coefficients[1], target_linear_shift)
    assert projection.max_reconstruction_residual > 1e-5


def test_screened_nematic_penalty_scan_selects_lowest_curvature_candidate():
    from chromonic.crowding import scan_screened_nematic_penalty_curvature

    lengths = np.arange(1, 13, dtype=float)
    target_linear_shift = 0.000661668225711
    screening_lengths = np.array([2.0, 4.0, 8.0, 16.0], dtype=float)

    scan = scan_screened_nematic_penalty_curvature(
        lengths=lengths,
        target_linear_shift=target_linear_shift,
        screening_lengths=screening_lengths,
    )

    residuals = np.array([candidate.curvature_residual for candidate in scan.candidates])

    assert len(scan.candidates) == len(screening_lengths)
    assert np.allclose(
        [candidate.fit.screening_length for candidate in scan.candidates],
        screening_lengths,
    )
    assert scan.best.curvature_residual == np.min(residuals)
    assert scan.best.fit.amplitude > 0.0
    assert np.isclose(
        scan.best.fit.gauge_adjusted_affine_projection.coefficients[1],
        target_linear_shift,
    )


def test_positive_nematic_penalty_family_scan_compares_linear_screened_and_surface_shapes():
    from chromonic.crowding import scan_positive_nematic_penalty_families

    lengths = np.arange(1, 13, dtype=float)
    target_linear_shift = 0.000661668225711

    scan = scan_positive_nematic_penalty_families(
        lengths=lengths,
        target_linear_shift=target_linear_shift,
        screening_lengths=np.array([4.0, 64.0], dtype=float),
        surface_exponents=np.array([0.5, 0.75], dtype=float),
    )
    candidates_by_kind = {candidate.fit.kind: candidate for candidate in scan.candidates}

    assert scan.best.fit.kind == "linear_nematic_penalty"
    assert scan.best.curvature_residual < 1e-12
    assert {"linear_nematic_penalty", "screened_nematic_penalty", "surface_nematic_penalty"} <= set(
        candidates_by_kind
    )
    for candidate in scan.candidates:
        assert candidate.fit.amplitude > 0.0
        assert np.all(candidate.fit.raw_chemical_potential_shifts > 0.0)
        assert np.isclose(
            candidate.fit.gauge_adjusted_affine_projection.coefficients[1],
            target_linear_shift,
        )


def test_flory_huggins_chi_diagnostic_rejects_invalid_inputs():
    from chromonic.crowding import (
        diagnose_flory_huggins_chi,
        flory_huggins_chi_critical,
        scan_positive_nematic_penalty_families,
        scan_screened_nematic_penalty_curvature,
    )

    with pytest.raises(ValueError, match="lattice"):
        flory_huggins_chi_critical(0, 1)
    with pytest.raises(ValueError, match="chi_eff"):
        diagnose_flory_huggins_chi(chi_eff=np.inf, solute_lattice_sites=100, solvent_lattice_sites=1)
    with pytest.raises(ValueError, match="screening_lengths"):
        scan_screened_nematic_penalty_curvature(
            lengths=np.arange(1, 4, dtype=float),
            target_linear_shift=0.1,
            screening_lengths=np.array([], dtype=float),
        )
    with pytest.raises(ValueError, match="surface_exponents"):
        scan_positive_nematic_penalty_families(
            lengths=np.arange(1, 4, dtype=float),
            target_linear_shift=0.1,
            screening_lengths=np.array([4.0], dtype=float),
            surface_exponents=np.array([1.0], dtype=float),
        )
