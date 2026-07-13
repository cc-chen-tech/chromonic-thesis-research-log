"""Full-sphere entropy theory for arbitrarily oriented rigid cylinders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Chapter6AlignedCellVirialBridge:
    """Low-density expansion of the thesis aligned-cylinder cell entropy."""

    cylinder_count: float
    placement_cells: float
    excluded_cells: float
    occupied_fraction: float
    exact_free_energy_over_kbt: float
    ideal_free_energy_over_kbt: float
    second_virial_free_energy_over_kbt: float
    cubic_remainder: float
    predicted_cubic_remainder: float
    cubic_remainder_ratio: float


@dataclass(frozen=True)
class Chapter6SphereQuadrature:
    """Tensor-product quadrature for the normalized full-sphere measure."""

    polar_nodes: np.ndarray
    polar_weights: np.ndarray
    azimuths: np.ndarray
    directions: np.ndarray
    weights: np.ndarray
    antipodal_indices: np.ndarray


def _positive(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _integer_at_least(value: int, minimum: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, np.integer),
    ):
        raise TypeError(f"{name} must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def chapter6_full_sphere_quadrature(
    polar_points: int,
    azimuth_points: int,
) -> Chapter6SphereQuadrature:
    """Return a normalized full-sphere quadrature with antipodal pairing."""

    polar_count = _integer_at_least(polar_points, 2, "polar_points")
    azimuth_count = _integer_at_least(
        azimuth_points,
        2,
        "azimuth_points",
    )
    if azimuth_count % 2:
        raise ValueError("azimuth_points must be even")

    polar_nodes, raw_polar_weights = np.polynomial.legendre.leggauss(
        polar_count
    )
    polar_weights = raw_polar_weights / 2.0
    azimuths = 2.0 * np.pi * np.arange(azimuth_count) / azimuth_count
    transverse = np.sqrt(np.maximum(0.0, 1.0 - polar_nodes[:, None] ** 2))
    x = (transverse * np.cos(azimuths)[None, :]).ravel()
    y = (transverse * np.sin(azimuths)[None, :]).ravel()
    z = np.broadcast_to(
        polar_nodes[:, None],
        (polar_count, azimuth_count),
    ).ravel()
    directions = np.stack([x, y, z], axis=1)
    weights = np.broadcast_to(
        (polar_weights / azimuth_count)[:, None],
        (polar_count, azimuth_count),
    ).ravel()

    polar_indices = np.arange(polar_count)[:, None]
    azimuth_indices = np.arange(azimuth_count)[None, :]
    antipodal_indices = (
        (polar_count - 1 - polar_indices) * azimuth_count
        + (azimuth_indices + azimuth_count // 2) % azimuth_count
    ).ravel()
    return Chapter6SphereQuadrature(
        polar_nodes=polar_nodes,
        polar_weights=polar_weights,
        azimuths=azimuths,
        directions=directions,
        weights=weights,
        antipodal_indices=antipodal_indices,
    )


def _sphere_fields(
    quadrature: Chapter6SphereQuadrature,
    fields: np.ndarray,
) -> np.ndarray:
    values = np.asarray(fields, dtype=float)
    expected_points = len(quadrature.weights)
    if values.ndim != 2 or values.shape[1] != expected_points:
        raise ValueError(
            "fields must be a two-dimensional array on the sphere quadrature"
        )
    if values.shape[0] == 0 or np.any(~np.isfinite(values)):
        raise ValueError("fields must be nonempty and finite")
    return values


def chapter6_spherical_onsager_actions(
    quadrature: Chapter6SphereQuadrature,
    distributions: np.ndarray,
    block_size: int = 128,
) -> np.ndarray:
    """Apply the `|sin gamma|` kernel to arbitrary full-sphere fields."""

    fields = _sphere_fields(quadrature, distributions)
    block = _integer_at_least(block_size, 1, "block_size")
    weighted = fields * quadrature.weights[None, :]
    actions = np.empty_like(fields)
    directions = quadrature.directions
    for start in range(0, len(quadrature.weights), block):
        stop = min(start + block, len(quadrature.weights))
        cosine = directions[start:stop] @ directions.T
        kernel = np.sqrt(np.maximum(0.0, 1.0 - cosine**2))
        actions[:, start:stop] = weighted @ kernel.T
    return actions


def chapter6_spherical_orientation_tensors(
    quadrature: Chapter6SphereQuadrature,
    distributions: np.ndarray,
) -> np.ndarray:
    """Return `int f (3 uu-I)/2 dmu_0` for each full-sphere field."""

    fields = _sphere_fields(quadrature, distributions)
    directions = quadrature.directions
    node_tensors = (
        1.5 * np.einsum("ni,nj->nij", directions, directions)
        - 0.5 * np.eye(3)[None, :, :]
    )
    return np.einsum(
        "an,n,nij->aij",
        fields,
        quadrature.weights,
        node_tensors,
    )


def chapter6_spherical_p2_pair_averages(
    orientation_tensors: np.ndarray,
) -> np.ndarray:
    """Return all pair averages of `P2(u dot u')` from orientation tensors."""

    tensors = np.asarray(orientation_tensors, dtype=float)
    if (
        tensors.ndim != 3
        or tensors.shape[1:] != (3, 3)
        or tensors.shape[0] == 0
        or np.any(~np.isfinite(tensors))
    ):
        raise ValueError("orientation_tensors must have shape (species, 3, 3)")
    return (2.0 / 3.0) * np.einsum("aij,bij->ab", tensors, tensors)


def chapter6_aligned_cell_virial_bridge(
    cylinder_count: float,
    placement_cells: float,
    excluded_cells: float,
) -> Chapter6AlignedCellVirialBridge:
    """Return the exact Chapter 6 cell free energy and its virial limit."""

    count = _positive(cylinder_count, "cylinder_count")
    placements = _positive(placement_cells, "placement_cells")
    excluded = _positive(excluded_cells, "excluded_cells")
    occupied = count * excluded / placements
    if occupied >= 1.0:
        raise ValueError("remaining placement fraction must be positive")

    exact = count * np.log(count / placements) + (
        placements - count * excluded
    ) * np.log1p(-occupied) / excluded
    ideal = count * (np.log(count / placements) - 1.0)
    second_virial = ideal + count**2 * excluded / (2.0 * placements)
    predicted_cubic = count**3 * excluded**2 / (6.0 * placements**2)
    remainder = exact - second_virial
    return Chapter6AlignedCellVirialBridge(
        cylinder_count=count,
        placement_cells=placements,
        excluded_cells=excluded,
        occupied_fraction=float(occupied),
        exact_free_energy_over_kbt=float(exact),
        ideal_free_energy_over_kbt=float(ideal),
        second_virial_free_energy_over_kbt=float(second_virial),
        cubic_remainder=float(remainder),
        predicted_cubic_remainder=float(predicted_cubic),
        cubic_remainder_ratio=float(remainder / predicted_cubic),
    )
