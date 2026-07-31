"""Frozen physical-source identity shared by Chapter 6 certificates."""

from __future__ import annotations

import hashlib
import json
from types import MappingProxyType


CHAPTER6_WLC_ORDERED_SOURCE_CONTRACT = MappingProxyType(
    {
        "contract_id": "chapter6-authoritative-ordered-source-v1",
        "stability_refinement": (
            (4, 20, 48, "1.66925449", "2.26104370"),
            (8, 24, 64, "1.62590866", "2.72734998"),
            (12, 32, 96, "1.62546316", "2.74598459"),
        ),
        "shifted_continuation_degrees": (
            12,
            16,
            20,
            24,
            32,
            40,
            48,
            60,
        ),
        "source_contraction_refinement": (60, 80, 100, 120),
        "source_sobolev_refinement": (80, 120, 160, 200),
        "beta": "1.0",
        "beta_stacking_energy": "0.3",
        "angular_excluded_scale": "0.7",
        "maier_saupe_strength": "0.4",
        "persistence_length": "10.0",
        "root_tolerance": "1e-11",
        "maximum_iterations": 100,
        "finite_difference_step": "1e-5",
        "ordered_branch_required": True,
    }
)


def chapter6_wlc_ordered_source_contract_fingerprint() -> str:
    """Return the platform-independent SHA256 of the physical source."""

    encoded = json.dumps(
        dict(CHAPTER6_WLC_ORDERED_SOURCE_CONTRACT),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()
