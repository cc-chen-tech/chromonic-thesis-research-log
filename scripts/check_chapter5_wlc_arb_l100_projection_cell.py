#!/usr/bin/env python3
"""Certify one central L100 box after lifting its response to L400."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, replace
from types import SimpleNamespace

from chromonic.chapter5_wlc_arb_low_ball import (
    certify_chapter5_wlc_hessian_variation,
    evaluate_chapter5_wlc_arb_low_ball_cell,
    evaluate_chapter5_wlc_arb_low_ball_projection_cell,
)

try:
    from scripts.check_chapter5_wlc_arb_low_ball import (
        load_chapter5_wlc_arb_low_ball_context_from_artifacts,
    )
    from scripts.check_chapter5_wlc_arb_p2_l400 import (
        LOW_VARIATION_TRIAL,
        WORKING_ENERGY_RADIUS,
    )
except ModuleNotFoundError:
    from check_chapter5_wlc_arb_low_ball import (  # type: ignore[no-redef]
        load_chapter5_wlc_arb_low_ball_context_from_artifacts,
    )
    from check_chapter5_wlc_arb_p2_l400 import (  # type: ignore[no-redef]
        LOW_VARIATION_TRIAL,
        WORKING_ENERGY_RADIUS,
    )


PROJECTED_MAXIMUM_DEGREE = 100
LAMBDA_DOMAIN_RADIUS = 0.006
CENTER_CUBIC_FROBENIUS_UPPER = 2.15062450208


@dataclass(frozen=True)
class Chapter5WLCL100ProjectionCellReport:
    projected_maximum_degree: int
    source_maximum_degree: int
    projected_fourth_frobenius_upper: float
    base_comparison_spectral_upper: float
    maximum_directional_projection_error_upper: float
    projection_error_frobenius_upper: float
    exterior_mass_residual_upper: float
    exterior_susceptibility_upper: float
    full_susceptibility_lower: float
    lambda0_correction_upper: float
    lambda0_domain_margin_lower: float
    positive_fixed_mass_fourth_frobenius_upper: float
    full_fixed_mass_fourth_frobenius_upper: float
    maximum_directional_signed_fixed_mass_correction_upper: float
    signed_fixed_mass_correction_frobenius_upper: float
    total_hessian_variation_upper: float
    remaining_variation_margin_lower: float
    authoritative_source_evaluated: bool
    common_multiplier_path_projection_enclosed: bool
    fixed_mass_projection_error_certified: bool
    full_multiplier_root_enclosed: bool
    every_full_multiplier_majorant_enclosed: bool
    full_l400_fixed_mass_tensor_enclosed: bool
    every_signed_multiplier_correction_enclosed: bool
    fourth_response_budget_positive: bool
    finite_l400_cell_certified: bool
    full_low_ball_certified: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.projected_maximum_degree == PROJECTED_MAXIMUM_DEGREE
            and self.source_maximum_degree == 400
            and self.projected_fourth_frobenius_upper > 0.0
            and self.base_comparison_spectral_upper < 0.0
            and self.maximum_directional_projection_error_upper >= 0.0
            and self.projection_error_frobenius_upper >= 0.0
            and self.exterior_mass_residual_upper >= 0.0
            and self.exterior_susceptibility_upper >= 0.0
            and self.full_susceptibility_lower > 0.0
            and self.lambda0_correction_upper >= 0.0
            and self.lambda0_domain_margin_lower > 0.0
            and self.positive_fixed_mass_fourth_frobenius_upper
            >= self.projected_fourth_frobenius_upper
            and self.full_fixed_mass_fourth_frobenius_upper
            >= self.projected_fourth_frobenius_upper
            and self.maximum_directional_signed_fixed_mass_correction_upper
            >= 0.0
            and self.signed_fixed_mass_correction_frobenius_upper >= 0.0
            and self.authoritative_source_evaluated
            and self.common_multiplier_path_projection_enclosed
            and self.full_multiplier_root_enclosed
            and self.every_full_multiplier_majorant_enclosed
            and self.full_l400_fixed_mass_tensor_enclosed
            and (
                (
                    self.fixed_mass_projection_error_certified
                    and self.every_signed_multiplier_correction_enclosed
                )
                or (
                    not self.fixed_mass_projection_error_certified
                    and not self.every_signed_multiplier_correction_enclosed
                )
            )
            and not self.full_low_ball_certified
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and (
                (
                    self.fourth_response_budget_positive
                    and self.finite_l400_cell_certified
                    and self.fixed_mass_projection_error_certified
                    and self.status
                    == "chapter5_wlc_l100_projection_cell_certified"
                )
                or (
                    not self.fourth_response_budget_positive
                    and not self.finite_l400_cell_certified
                    and self.status
                    in {
                        "chapter5_wlc_l100_fixed_mass_majorant_no_go_closed",
                        "chapter5_wlc_l100_signed_fixed_mass_budget_no_go_closed",
                    }
                )
            )
        )


def assemble_chapter5_wlc_l100_projection_cell_report(
    *,
    projected_cell: object,
    lifted_cell: object,
    variation: object,
    authoritative_source_evaluated: bool,
) -> Chapter5WLCL100ProjectionCellReport:
    """Promote only a complete L100 box, L400 lift, and Taylor charge."""

    common_path = bool(
        getattr(projected_cell, "closed", False)
        and getattr(lifted_cell, "closed", False)
        and getattr(
            lifted_cell,
            "common_multiplier_path_projection_enclosed",
            False,
        )
        and authoritative_source_evaluated
    )
    full_tensor = bool(
        getattr(lifted_cell, "full_multiplier_root_enclosed", False)
        and getattr(
            lifted_cell,
            "every_full_multiplier_majorant_enclosed",
            False,
        )
        and getattr(
            lifted_cell,
            "full_l400_fixed_mass_tensor_enclosed",
            False,
        )
    )
    budget = bool(
        full_tensor
        and getattr(variation, "closed", False)
        and getattr(variation, "remaining_variation_margin_lower", -1.0) > 0.0
    )
    return Chapter5WLCL100ProjectionCellReport(
        projected_maximum_degree=int(
            getattr(lifted_cell, "projected_maximum_degree")
        ),
        source_maximum_degree=int(
            getattr(lifted_cell, "source_maximum_degree")
        ),
        projected_fourth_frobenius_upper=float(
            getattr(projected_cell, "total_frobenius_upper")
        ),
        base_comparison_spectral_upper=float(
            getattr(lifted_cell, "base_comparison_spectral_upper")
        ),
        maximum_directional_projection_error_upper=float(
            getattr(
                lifted_cell,
                "maximum_directional_projection_error_upper",
            )
        ),
        projection_error_frobenius_upper=float(
            getattr(lifted_cell, "projection_error_frobenius_upper")
        ),
        exterior_mass_residual_upper=float(
            getattr(lifted_cell, "exterior_mass_residual_upper", 0.0)
        ),
        exterior_susceptibility_upper=float(
            getattr(lifted_cell, "exterior_susceptibility_upper", 0.0)
        ),
        full_susceptibility_lower=float(
            getattr(lifted_cell, "full_susceptibility_lower", 1.0)
        ),
        lambda0_correction_upper=float(
            getattr(lifted_cell, "lambda0_correction_upper", 0.0)
        ),
        lambda0_domain_margin_lower=float(
            getattr(lifted_cell, "lambda0_domain_margin_lower", 1.0)
        ),
        positive_fixed_mass_fourth_frobenius_upper=float(
            getattr(
                lifted_cell,
                "positive_fixed_mass_fourth_frobenius_upper",
                getattr(
                    lifted_cell,
                    "full_fixed_mass_fourth_frobenius_upper",
                ),
            )
        ),
        full_fixed_mass_fourth_frobenius_upper=float(
            getattr(
                lifted_cell,
                "full_fixed_mass_fourth_frobenius_upper",
            )
        ),
        maximum_directional_signed_fixed_mass_correction_upper=float(
            getattr(
                lifted_cell,
                "maximum_directional_signed_fixed_mass_correction_upper",
                0.0,
            )
        ),
        signed_fixed_mass_correction_frobenius_upper=float(
            getattr(
                lifted_cell,
                "signed_fixed_mass_correction_frobenius_upper",
                0.0,
            )
        ),
        total_hessian_variation_upper=float(
            getattr(variation, "total_hessian_variation_upper")
        ),
        remaining_variation_margin_lower=float(
            getattr(variation, "remaining_variation_margin_lower")
        ),
        authoritative_source_evaluated=bool(authoritative_source_evaluated),
        common_multiplier_path_projection_enclosed=bool(
            getattr(
                lifted_cell,
                "common_multiplier_path_projection_enclosed",
                False,
            )
        ),
        fixed_mass_projection_error_certified=bool(
            getattr(
                lifted_cell,
                "fixed_mass_projection_error_certified",
                False,
            )
        ),
        full_multiplier_root_enclosed=bool(
            getattr(lifted_cell, "full_multiplier_root_enclosed", False)
        ),
        every_full_multiplier_majorant_enclosed=bool(
            getattr(
                lifted_cell,
                "every_full_multiplier_majorant_enclosed",
                False,
            )
        ),
        full_l400_fixed_mass_tensor_enclosed=bool(
            getattr(
                lifted_cell,
                "full_l400_fixed_mass_tensor_enclosed",
                False,
            )
        ),
        every_signed_multiplier_correction_enclosed=bool(
            getattr(
                lifted_cell,
                "every_signed_multiplier_correction_enclosed",
                False,
            )
        ),
        fourth_response_budget_positive=budget,
        finite_l400_cell_certified=bool(
            budget
            and getattr(
                lifted_cell,
                "fixed_mass_projection_error_certified",
                False,
            )
        ),
        full_low_ball_certified=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter5_wlc_l100_projection_cell_certified"
            if (
                common_path
                and full_tensor
                and budget
                and getattr(
                    lifted_cell,
                    "fixed_mass_projection_error_certified",
                    False,
                )
            )
            else "chapter5_wlc_l100_signed_fixed_mass_budget_no_go_closed"
            if (
                common_path
                and full_tensor
                and getattr(
                    lifted_cell,
                    "fixed_mass_projection_error_certified",
                    False,
                )
            )
            else "chapter5_wlc_l100_fixed_mass_majorant_no_go_closed"
            if common_path and full_tensor
            else "chapter5_wlc_l100_common_path_projection_open"
        ),
    )


def _evaluate_full_report() -> Chapter5WLCL100ProjectionCellReport:
    context = load_chapter5_wlc_arb_low_ball_context_from_artifacts(
        exact_infinite_length=True,
    )
    dimension = PROJECTED_MAXIMUM_DEGREE // 2 + 1
    projected_context = replace(
        context,
        generator=context.generator[:dimension, :dimension],
        gaunt_matrices=context.gaunt_matrices[:, :dimension, :dimension],
    )
    coordinate_bounds = tuple(
        (-WORKING_ENERGY_RADIUS / 3.0, WORKING_ENERGY_RADIUS / 3.0)
        for _ in range(4)
    )
    projected_cell = evaluate_chapter5_wlc_arb_low_ball_cell(
        projected_context,
        coordinate_bounds=coordinate_bounds,
        lambda_domain_radius=LAMBDA_DOMAIN_RADIUS,
        length_cutoff=1,
        precision_bits=128,
        exact_infinite_length=True,
    )
    lifted_cell = evaluate_chapter5_wlc_arb_low_ball_projection_cell(
        context,
        projected_cell,
        precision_bits=128,
    )
    variation = certify_chapter5_wlc_hessian_variation(
        physical_energy_radius=WORKING_ENERGY_RADIUS,
        low_response_variation_budget=LOW_VARIATION_TRIAL,
        center_cubic_frobenius_upper=CENTER_CUBIC_FROBENIUS_UPPER,
        uniform_fourth_frobenius_upper=(
            lifted_cell.total_frobenius_upper
        ),
        center_cubic_certified=True,
        uniform_fourth_certified=(
            lifted_cell.full_l400_fixed_mass_tensor_enclosed
        ),
    )
    return assemble_chapter5_wlc_l100_projection_cell_report(
        projected_cell=projected_cell,
        lifted_cell=lifted_cell,
        variation=variation,
        authoritative_source_evaluated=True,
    )


def _evaluate_smoke_report() -> Chapter5WLCL100ProjectionCellReport:
    projected = SimpleNamespace(
        closed=True,
        total_frobenius_upper=38765.8676186737,
    )
    lifted = SimpleNamespace(
        closed=True,
        projected_maximum_degree=100,
        source_maximum_degree=400,
        base_comparison_spectral_upper=-0.345,
        maximum_directional_projection_error_upper=7e-15,
        projection_error_frobenius_upper=8e-14,
        exterior_mass_residual_upper=1e-12,
        exterior_susceptibility_upper=1e-12,
        full_susceptibility_lower=10.0,
        lambda0_correction_upper=1e-13,
        lambda0_domain_margin_lower=1e-3,
        positive_fixed_mass_fourth_frobenius_upper=1e12,
        full_fixed_mass_fourth_frobenius_upper=1e12,
        maximum_directional_signed_fixed_mass_correction_upper=0.0,
        signed_fixed_mass_correction_frobenius_upper=0.0,
        total_frobenius_upper=1e12,
        common_multiplier_path_projection_enclosed=True,
        full_multiplier_root_enclosed=True,
        every_full_multiplier_majorant_enclosed=True,
        full_l400_fixed_mass_tensor_enclosed=True,
        every_signed_multiplier_correction_enclosed=False,
    )
    variation = SimpleNamespace(
        closed=False,
        total_hessian_variation_upper=1e6,
        remaining_variation_margin_lower=-1e6,
    )
    return assemble_chapter5_wlc_l100_projection_cell_report(
        projected_cell=projected,
        lifted_cell=lifted,
        variation=variation,
        authoritative_source_evaluated=True,
    )


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    try:
        report = (
            _evaluate_full_report()
            if arguments.mode == "full"
            else _evaluate_smoke_report()
        )
    except (FileNotFoundError, TypeError, ValueError, RuntimeError) as error:
        print(f"check=failed: {error}")
        return 1
    print(f"mode={arguments.mode}")
    print(f"projected_maximum_degree={report.projected_maximum_degree}")
    print(f"source_maximum_degree={report.source_maximum_degree}")
    print(
        "projected_fourth_frobenius_upper="
        f"{report.projected_fourth_frobenius_upper:.12g}"
    )
    print(
        "base_comparison_spectral_upper="
        f"{report.base_comparison_spectral_upper:.12g}"
    )
    print(
        "maximum_directional_projection_error_upper="
        f"{report.maximum_directional_projection_error_upper:.12g}"
    )
    print(
        "projection_error_frobenius_upper="
        f"{report.projection_error_frobenius_upper:.12g}"
    )
    for name in (
        "exterior_mass_residual_upper",
        "exterior_susceptibility_upper",
        "full_susceptibility_lower",
        "lambda0_correction_upper",
        "lambda0_domain_margin_lower",
        "positive_fixed_mass_fourth_frobenius_upper",
        "full_fixed_mass_fourth_frobenius_upper",
        "maximum_directional_signed_fixed_mass_correction_upper",
        "signed_fixed_mass_correction_frobenius_upper",
    ):
        print(f"{name}={getattr(report, name):.12g}")
    print(
        "total_hessian_variation_upper="
        f"{report.total_hessian_variation_upper:.12g}"
    )
    print(
        "remaining_variation_margin_lower="
        f"{report.remaining_variation_margin_lower:.12g}"
    )
    for name in (
        "authoritative_source_evaluated",
        "common_multiplier_path_projection_enclosed",
        "fixed_mass_projection_error_certified",
        "full_multiplier_root_enclosed",
        "every_full_multiplier_majorant_enclosed",
        "full_l400_fixed_mass_tensor_enclosed",
        "every_signed_multiplier_correction_enclosed",
        "fourth_response_budget_positive",
        "finite_l400_cell_certified",
        "full_low_ball_certified",
        "continuum_source_enclosed",
        "continuum_coercivity",
    ):
        print(f"{name}={str(getattr(report, name)).lower()}")
    print(f"status={report.status}")
    if not report.closed:
        print("check=failed: L100 fixed-mass majorant audit did not close")
        return 1
    if report.finite_l400_cell_certified:
        print("check=passed: central finite-L400 fixed-mass cell certified")
    else:
        print("check=passed: L100 fixed-mass majorant no-go audited")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
