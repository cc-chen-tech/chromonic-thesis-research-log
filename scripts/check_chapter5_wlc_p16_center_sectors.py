#!/usr/bin/env python3
"""Check the exact-in-length Chapter 5 repeated-P16 center sectors."""

from __future__ import annotations

from collections.abc import Sequence

try:
    from scripts.check_chapter5_wlc_p14_center_sectors import (
        Chapter5WLCRepeatedCenterSectorRow,
        run_center_sector_check,
    )
except ModuleNotFoundError:  # Direct execution sets sys.path[0] to scripts/.
    from check_chapter5_wlc_p14_center_sectors import (  # type: ignore[no-redef]
        Chapter5WLCRepeatedCenterSectorRow,
        run_center_sector_check,
    )


HIGH_DEGREE = 16


def _smoke_row() -> Chapter5WLCRepeatedCenterSectorRow:
    return Chapter5WLCRepeatedCenterSectorRow(
        high_degree=HIGH_DEGREE,
        one_high_frobenius_upper=0.00367768487936,
        multihigh_frobenius_upper=(
            0.000414397650223,
            1.23789561253e-05,
            4.23230872144e-07,
        ),
        normalized_constants=(
            0.00482968661343,
            0.000944104280319,
            0.000344930759085,
        ),
        normalized_targets=(
            46.0138848889,
            87.7385228093,
            273.197110009,
        ),
        one_high_checkpoint_complete=True,
        multihigh_checkpoint_complete=True,
        every_direction_jet_closed=True,
        exact_infinite_length_multihigh=True,
        every_repeated_degree_target_met=True,
        center_repeated_degree_sectors_certified=True,
        uniform_all_degree_comparison=False,
        distinct_high_degrees_enclosed=False,
        full_p2468_ball_enclosed=False,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status="chapter5_wlc_p16_center_sectors_certified",
    )


def main(argv: Sequence[str] | None = None) -> int:
    return run_center_sector_check(
        argv,
        high_degree=HIGH_DEGREE,
        smoke_row=_smoke_row(),
    )


if __name__ == "__main__":
    raise SystemExit(main())
