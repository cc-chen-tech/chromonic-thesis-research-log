"""Arb enclosure of the centered P2468 generator embedding."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np

from chromonic.chapter6_wlc_arb_block_jet import (
    _load_flint,
    chapter6_enclose_binary64,
)
from chromonic.chapter6_wlc_arb_fixed_mass_p2 import (
    _arb_matrix_from_binary64,
    _lower_triangle_symmetric_projection,
)


@dataclass(frozen=True)
class Chapter6ArbCenteredGeneratorEmbedding:
    """Operator-map upper bounds for ``V[u]-D lambda[u] I``."""

    coordinate_dimension: int
    angular_dimension: int
    precision_bits: int
    centered_frobenius_gram_eigenvalue_upper: float
    centered_frobenius_embedding_upper: float
    centered_individual_operator_rss_upper: float
    centered_operator_embedding_upper: float
    binary64_direction_inputs_enclosed: bool
    multiplier_linear_inputs_enclosed: bool
    gram_matrix_enclosed: bool
    individual_direction_spectra_enclosed: bool
    centered_generator_embedding_enclosed: bool
    continuum_source_enclosed: bool
    continuum_coercivity: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.coordinate_dimension > 0
            and self.angular_dimension > 0
            and self.precision_bits >= 64
            and self.centered_frobenius_gram_eigenvalue_upper >= 0.0
            and self.centered_frobenius_embedding_upper >= 0.0
            and self.centered_individual_operator_rss_upper >= 0.0
            and self.centered_operator_embedding_upper >= 0.0
            and self.binary64_direction_inputs_enclosed
            and self.multiplier_linear_inputs_enclosed
            and self.gram_matrix_enclosed
            and self.individual_direction_spectra_enclosed
            and self.centered_generator_embedding_enclosed
            and not self.continuum_source_enclosed
            and not self.continuum_coercivity
            and self.status
            == "chapter6_arb_centered_generator_embedding_closed"
        )


def evaluate_chapter6_arb_centered_generator_embedding(
    *,
    generator_direction_matrices: object,
    multiplier_linear_coefficients: object,
    precision_bits: int = 128,
) -> Chapter6ArbCenteredGeneratorEmbedding:
    """Enclose the centered operator embedding by two independent bounds."""

    try:
        raw_directions = tuple(generator_direction_matrices)
        raw_slopes = tuple(multiplier_linear_coefficients)
    except TypeError as error:
        raise TypeError(
            "generator directions and multiplier coefficients must be "
            "sequences"
        ) from error
    if not raw_directions or len(raw_directions) != len(raw_slopes):
        raise ValueError(
            "generator directions and multiplier coefficients must have "
            "the same nonzero length"
        )
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, int)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer of at least 64")
    slopes = []
    for index, value in enumerate(raw_slopes):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(
                f"multiplier_linear_coefficients[{index}] must be real"
            )
        scalar = float(value)
        if not math.isfinite(scalar):
            raise ValueError("multiplier linear coefficients must be finite")
        slopes.append(scalar)

    projected = []
    dimension = None
    for index, direction in enumerate(raw_directions):
        values = np.asarray(direction, dtype=float)
        if (
            values.ndim != 2
            or values.shape[0] == 0
            or values.shape[0] != values.shape[1]
            or np.any(~np.isfinite(values))
        ):
            raise ValueError("every generator direction must be finite square")
        if dimension is None:
            dimension = values.shape[0]
        elif values.shape != (dimension, dimension):
            raise ValueError("every generator direction must have one shape")
        projected.append(
            _lower_triangle_symmetric_projection(
                values,
                f"generator_direction_matrices[{index}]",
            )
        )
    if dimension is None:
        raise RuntimeError("generator direction dimension was not initialized")

    arb, arb_mat, ctx = _load_flint()
    previous = ctx.prec
    try:
        ctx.prec = precision_bits
        centered = []
        directions_enclosed = True
        slopes_enclosed = True
        for values, slope in zip(projected, slopes):
            matrix = _arb_matrix_from_binary64(values, arb_mat)
            slope_ball = chapter6_enclose_binary64(slope)
            slopes_enclosed = bool(
                slopes_enclosed and slope_ball.contains(slope)
            )
            for diagonal in range(dimension):
                matrix[diagonal, diagonal] -= slope_ball
            directions_enclosed = bool(
                directions_enclosed
                and all(
                    matrix[row, column].is_finite()
                    for row in range(dimension)
                    for column in range(dimension)
                )
            )
            centered.append(matrix)

        coordinate_dimension = len(centered)
        individual_spectra_enclosed = True
        individual_operator_square_sum = arb(0)
        for matrix in centered:
            matrix_eigenvalues = tuple(matrix.eig(multiple=True))
            spectrum_enclosed = bool(
                len(matrix_eigenvalues) == dimension
                and all(
                    value.real.is_finite()
                    and value.imag.is_finite()
                    and value.imag.contains(0)
                    for value in matrix_eigenvalues
                )
            )
            individual_spectra_enclosed = bool(
                individual_spectra_enclosed and spectrum_enclosed
            )
            if not spectrum_enclosed:
                raise RuntimeError(
                    "Arb did not enclose every centered direction eigenvalue"
                )
            spectral_upper = max(
                0.0,
                max(
                    max(
                        float(value.real.upper()),
                        float((-value.real).upper()),
                    )
                    for value in matrix_eigenvalues
                ),
            )
            spectral_upper = (
                0.0
                if spectral_upper == 0.0
                else math.nextafter(spectral_upper, math.inf)
            )
            spectral_ball = chapter6_enclose_binary64(spectral_upper)
            individual_operator_square_sum += spectral_ball * spectral_ball
        individual_operator_rss_upper = float(
            individual_operator_square_sum.sqrt().upper()
        )
        individual_operator_rss_upper = (
            0.0
            if individual_operator_rss_upper == 0.0
            else math.nextafter(individual_operator_rss_upper, math.inf)
        )

        gram = arb_mat(coordinate_dimension, coordinate_dimension)
        for row in range(coordinate_dimension):
            for column in range(row, coordinate_dimension):
                value = sum(
                    (
                        centered[row][i, j] * centered[column][i, j]
                        for i in range(dimension)
                        for j in range(dimension)
                    ),
                    arb(0),
                )
                gram[row, column] = value
                gram[column, row] = value
        eigenvalues = tuple(gram.eig(multiple=True))
        gram_enclosed = bool(
            len(eigenvalues) == coordinate_dimension
            and all(
                value.real.is_finite()
                and value.imag.is_finite()
                and value.imag.contains(0)
                for value in eigenvalues
            )
        )
        if not gram_enclosed:
            raise RuntimeError(
                "Arb did not enclose every centered Gram eigenvalue"
            )
        largest = max(0.0, max(
            float(value.real.upper()) for value in eigenvalues
        ))
        eigenvalue_upper = (
            0.0 if largest == 0.0 else math.nextafter(largest, math.inf)
        )
        embedding = (
            0.0
            if eigenvalue_upper == 0.0
            else math.nextafter(math.sqrt(eigenvalue_upper), math.inf)
        )
        operator_embedding = min(
            embedding,
            individual_operator_rss_upper,
        )
    finally:
        ctx.prec = previous

    enclosed = bool(
        directions_enclosed
        and slopes_enclosed
        and gram_enclosed
        and individual_spectra_enclosed
        and math.isfinite(embedding)
        and math.isfinite(individual_operator_rss_upper)
        and math.isfinite(operator_embedding)
    )
    return Chapter6ArbCenteredGeneratorEmbedding(
        coordinate_dimension=len(projected),
        angular_dimension=dimension,
        precision_bits=precision_bits,
        centered_frobenius_gram_eigenvalue_upper=eigenvalue_upper,
        centered_frobenius_embedding_upper=embedding,
        centered_individual_operator_rss_upper=(
            individual_operator_rss_upper
        ),
        centered_operator_embedding_upper=operator_embedding,
        binary64_direction_inputs_enclosed=directions_enclosed,
        multiplier_linear_inputs_enclosed=slopes_enclosed,
        gram_matrix_enclosed=gram_enclosed,
        individual_direction_spectra_enclosed=(
            individual_spectra_enclosed
        ),
        centered_generator_embedding_enclosed=enclosed,
        continuum_source_enclosed=False,
        continuum_coercivity=False,
        status=(
            "chapter6_arb_centered_generator_embedding_closed"
            if enclosed
            else "chapter6_arb_centered_generator_embedding_open"
        ),
    )
