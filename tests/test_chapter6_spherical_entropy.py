import numpy as np
import pytest

from chromonic.chapter6_spherical_entropy import (
    chapter6_aligned_cell_virial_bridge,
)


def test_aligned_cell_bridge_has_predicted_cubic_remainder():
    ratios = []
    for placement_cells in (2.0e5, 4.0e5):
        bridge = chapter6_aligned_cell_virial_bridge(
            cylinder_count=20.0,
            placement_cells=placement_cells,
            excluded_cells=7.0,
        )
        ratios.append(bridge.cubic_remainder_ratio)

    assert ratios[0] == pytest.approx(1.0, rel=5e-4)
    assert abs(ratios[1] - 1.0) < abs(ratios[0] - 1.0)


@pytest.mark.parametrize(
    ("cylinder_count", "placement_cells", "excluded_cells", "message"),
    [
        (0.0, 50.0, 5.0, "cylinder_count"),
        (10.0, 0.0, 5.0, "placement_cells"),
        (10.0, 50.0, 0.0, "excluded_cells"),
        (10.0, 50.0, 5.0, "remaining placement"),
    ],
)
def test_aligned_cell_bridge_rejects_invalid_or_overlap_states(
    cylinder_count,
    placement_cells,
    excluded_cells,
    message,
):
    with pytest.raises(ValueError, match=message):
        chapter6_aligned_cell_virial_bridge(
            cylinder_count=cylinder_count,
            placement_cells=placement_cells,
            excluded_cells=excluded_cells,
        )
