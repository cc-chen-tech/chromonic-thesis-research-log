"""Print the Mrad-style Flory-Huggins chi_eff crowding diagnostic."""

from chromonic.crowding import diagnose_flory_huggins_chi


def main() -> None:
    solute_lattice_sites = 100
    solvent_lattice_sites = 1
    chi_eff_values = (0.920, 0.955)

    print("mrad_chi_eff_diagnostic")
    print(f"solute_lattice_sites={solute_lattice_sites}")
    print(f"solvent_lattice_sites={solvent_lattice_sites}")
    print()
    print("chi_eff\tchi_critical\tchi_app\tphase_separation_margin\tis_phase_separating")
    for chi_eff in chi_eff_values:
        diagnostic = diagnose_flory_huggins_chi(
            chi_eff=chi_eff,
            solute_lattice_sites=solute_lattice_sites,
            solvent_lattice_sites=solvent_lattice_sites,
        )
        print(
            f"{diagnostic.chi_eff:.12g}\t"
            f"{diagnostic.chi_critical:.12g}\t"
            f"{diagnostic.chi_app:.12g}\t"
            f"{diagnostic.phase_separation_margin:.12g}\t"
            f"{diagnostic.is_phase_separating}"
        )


if __name__ == "__main__":
    main()
