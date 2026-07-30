"""Rigid-limit fractionation scaling for the annealed WLC binodal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_wlc_rigid_asymptotics import (
    Chapter5WLCRigidBinodalAsymptote,
    evaluate_chapter5_wlc_rigid_binodal_scaling,
)


@dataclass(frozen=True)
class Chapter5WLCRigidFractionationScaling:
    """Leading high-persistence mean, tail, and crossover fractionation laws."""

    persistence_length: float
    isotropic_mean_length: float
    nematic_mean_length: float
    mean_length_ratio: float
    isotropic_tail_exponent: float
    nematic_tail_exponent: float
    relative_tail_limit: float
    relative_tail_correction: float
    relative_tail_exponent: float
    localization_parameter: float
    dominant_overlap: float
    leading_crossover_length: float
    finite_gap_crossover_length: float
    crossover_logarithmic_coefficient: float
    crossover_to_nematic_mean_ratio: float


def evaluate_chapter5_wlc_rigid_fractionation_scaling(
    asymptote: Chapter5WLCRigidBinodalAsymptote,
    persistence_length: float,
) -> Chapter5WLCRigidFractionationScaling:
    """Compose the singular binodal with the exact relative-tail law."""

    scaling = evaluate_chapter5_wlc_rigid_binodal_scaling(
        asymptote,
        persistence_length,
    )
    ratio = asymptote.isotropic_geometric_ratio
    relative_limit = float(-np.log(ratio))
    tail_correction = scaling.tail_gap
    relative_tail = float(relative_limit - tail_correction)
    alpha = scaling.localization_parameter
    if alpha <= 2.0:
        raise ValueError("polar localization must satisfy alpha > 2")
    if relative_tail <= 0.0:
        raise ValueError("persistence is below the long-chain enrichment regime")
    log_overlap_inverse = float(np.log(alpha / 2.0))
    leading_crossover = float(log_overlap_inverse / relative_limit)
    finite_gap_crossover = float(log_overlap_inverse / relative_tail)
    logarithmic_coefficient = float(4.0 / (5.0 * relative_limit))
    mean_ratio = float(
        scaling.nematic_mean_length / asymptote.isotropic_mean_length
    )
    return Chapter5WLCRigidFractionationScaling(
        persistence_length=scaling.persistence_length,
        isotropic_mean_length=asymptote.isotropic_mean_length,
        nematic_mean_length=scaling.nematic_mean_length,
        mean_length_ratio=mean_ratio,
        isotropic_tail_exponent=float(np.log(ratio)),
        nematic_tail_exponent=float(-tail_correction),
        relative_tail_limit=relative_limit,
        relative_tail_correction=tail_correction,
        relative_tail_exponent=relative_tail,
        localization_parameter=alpha,
        dominant_overlap=float(2.0 / alpha),
        leading_crossover_length=leading_crossover,
        finite_gap_crossover_length=finite_gap_crossover,
        crossover_logarithmic_coefficient=logarithmic_coefficient,
        crossover_to_nematic_mean_ratio=float(
            finite_gap_crossover / scaling.nematic_mean_length
        ),
    )
