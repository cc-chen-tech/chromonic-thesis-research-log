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


def test_flory_huggins_chi_diagnostic_rejects_invalid_inputs():
    from chromonic.crowding import diagnose_flory_huggins_chi, flory_huggins_chi_critical

    with pytest.raises(ValueError, match="lattice"):
        flory_huggins_chi_critical(0, 1)
    with pytest.raises(ValueError, match="chi_eff"):
        diagnose_flory_huggins_chi(chi_eff=np.inf, solute_lattice_sites=100, solvent_lattice_sites=1)
