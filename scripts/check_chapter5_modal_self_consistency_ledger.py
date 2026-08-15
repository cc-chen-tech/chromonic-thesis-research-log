"""Check the finite Chapter 5 modal self-consistency ledger."""

import numpy as np

from chromonic.chapter5_residual import (
    diagnose_chapter5_modal_self_consistency_ledger,
    solve_chapter5_modal_root,
)
from chromonic.linear_stability import (
    diagnose_chapter5_p2_isotropic_branch,
    solve_chapter5_critical_p2_d_rho,
)
from chromonic.odf import axisymmetric_grid


def main() -> None:
    grid = axisymmetric_grid(num_points=32)
    critical = solve_chapter5_critical_p2_d_rho(
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
    )
    d_rho = 1.1 * critical.d_rho
    branch = diagnose_chapter5_p2_isotropic_branch(
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
    )
    degrees = (0, 2, 4, 6)
    root = solve_chapter5_modal_root(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
        degrees=degrees,
        initial_coefficients=np.array([branch.isotropic_field, 0.02, 0.0, 0.0]),
        initial_beta_lambda_1=branch.beta_lambda_1,
        azimuth_points=128,
        tolerance=1e-10,
        max_iterations=16,
    )
    ledger = diagnose_chapter5_modal_self_consistency_ledger(
        grid=grid,
        beta=1.0,
        stacking_energy=1.4,
        d_rho=d_rho,
        lmax=12,
        degrees=degrees,
        coefficients=root.coefficients,
        beta_lambda_1=root.beta_lambda_1,
        azimuth_points=128,
    )

    print("chapter5_modal_self_consistency_ledger")
    print(f"d_rho={ledger.d_rho:.12g}")
    print(f"beta_lambda_1={ledger.beta_lambda_1:.12g}")
    print(f"field_equation={ledger.field_equation}")
    print(f"lambda_equation={ledger.lambda_equation}")
    print(f"stacking_term={ledger.stacking_term:.12g}")
    print(f"excluded_term={ledger.excluded_term:.12g}")
    print(f"log_partition_sum={ledger.log_partition_sum:.12g}")
    print(f"scalar_residual={ledger.scalar_residual:.12g}")
    print(f"h_excl_squared={ledger.h_excl_squared:.12g}")
    print(f"max_abs_modal_residual={ledger.max_abs_modal_residual:.12g}")
    print(f"max_abs_residual={ledger.max_abs_residual:.12g}")
    print()
    print("degree\tH_l\tupdate_l\tresidual_l")
    for degree, left, update, residual in zip(
        ledger.degrees,
        ledger.modal_left_coefficients,
        ledger.modal_update_coefficients,
        ledger.modal_residuals,
    ):
        print(f"{degree}\t{left:.12g}\t{update:.12g}\t{residual:.12g}")
    print()
    print("length\tprobability")
    for length, probability in enumerate(ledger.length_probabilities, start=1):
        print(f"{length}\t{probability:.12g}")


if __name__ == "__main__":
    main()
