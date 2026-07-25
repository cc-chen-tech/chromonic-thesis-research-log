"""Arb interval residual and Jacobian for a finite-modal Chapter 5 binodal."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Integral, Real
from typing import Any

import numpy as np

from chromonic.chapter5_wlc_interval_root import (
    KrawczykRootCertificate,
    certify_krawczyk_root,
)


@dataclass(frozen=True)
class Chapter5WLCArbCoexistenceBox:
    """Outward finite-basis residual/Jacobian enclosure on one variable box."""

    center: np.ndarray
    radii: np.ndarray
    maximum_degree: int
    persistence_length: float
    persistence_length_radius: float
    precision_bits: int
    gaunt_lower: np.ndarray
    gaunt_upper: np.ndarray
    onsager_lower: np.ndarray
    onsager_upper: np.ndarray
    residual_lower: np.ndarray
    residual_upper: np.ndarray
    jacobian_lower: np.ndarray
    jacobian_upper: np.ndarray
    log_persistence_derivative_lower: np.ndarray
    log_persistence_derivative_upper: np.ndarray
    isotropic_tail_gap_lower: float
    nematic_tail_gap_lower: float
    exact_gaunt_enclosed: bool
    exact_onsager_enclosed: bool
    residual_interval_certified: bool
    jacobian_interval_certified: bool
    tails_normalizable: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCArbLocalRootCertificate:
    """Strict local existence/uniqueness certificate for one modal binodal."""

    point_enclosure: Chapter5WLCArbCoexistenceBox
    root_box_enclosure: Chapter5WLCArbCoexistenceBox
    center_inverse: np.ndarray
    krawczyk: KrawczykRootCertificate
    certified_unique: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCArbBranchTubeCertificate:
    """Uniform unique-root certificate around an affine log-lp predictor."""

    center: np.ndarray
    log_persistence_tangent: np.ndarray
    log_persistence_half_width: float
    remainder_radii: np.ndarray
    point_enclosure: Chapter5WLCArbCoexistenceBox
    tube_enclosure: Chapter5WLCArbCoexistenceBox
    predictor_residual_lower: np.ndarray
    predictor_residual_upper: np.ndarray
    center_inverse: np.ndarray
    krawczyk: KrawczykRootCertificate
    certified_uniform_unique: bool
    status: str


@dataclass(frozen=True)
class Chapter5WLCArbBranchAtlasCertificate:
    """Fail-closed union of rigorously certified log-persistence tubes."""

    tubes: tuple[Chapter5WLCArbBranchTubeCertificate, ...]
    target_persistence_bounds: tuple[float, float]
    covered_log_intervals: tuple[tuple[float, float], ...]
    uncovered_log_intervals: tuple[tuple[float, float], ...]
    first_uncovered_persistence_interval: tuple[float, float] | None
    all_tubes_certified: bool
    coverage_complete: bool
    status: str


def _load_flint() -> tuple[Any, Any, Any]:
    try:
        from flint import arb, arb_mat, ctx
    except ImportError as error:  # pragma: no cover - runtime-specific gate
        raise RuntimeError("python-flint is required for the Arb enclosure") from error
    return arb, arb_mat, ctx


def _legendre_coefficients(degree: int) -> tuple[Fraction, ...]:
    if degree == 0:
        return (Fraction(1),)
    previous = [Fraction(1)]
    current = [Fraction(0), Fraction(1)]
    for order in range(1, degree):
        shifted = [Fraction(0)] + [
            Fraction(2 * order + 1) * value for value in current
        ]
        padded_previous = previous + [Fraction(0)] * (
            len(shifted) - len(previous)
        )
        following = [
            (left - Fraction(order) * right) / Fraction(order + 1)
            for left, right in zip(shifted, padded_previous)
        ]
        previous, current = current, following
    return tuple(current)


def _multiply_polynomials(
    left: tuple[Fraction, ...],
    right: tuple[Fraction, ...],
) -> tuple[Fraction, ...]:
    result = [Fraction(0)] * (len(left) + len(right) - 1)
    for i, first in enumerate(left):
        for j, second in enumerate(right):
            result[i + j] += first * second
    return tuple(result)


def _half_range_legendre_triple(
    first: int,
    second: int,
    third: int,
) -> Fraction:
    product = _multiply_polynomials(
        _multiply_polynomials(
            _legendre_coefficients(first),
            _legendre_coefficients(second),
        ),
        _legendre_coefficients(third),
    )
    return sum(
        coefficient / Fraction(power + 1)
        for power, coefficient in enumerate(product)
    )


def _arb_fraction(value: Fraction, arb: Any) -> Any:
    return arb(value.numerator) / arb(value.denominator)


def _exact_gaunt_and_onsager(
    maximum_degree: int,
    arb: Any,
) -> tuple[list[list[list[Any]]], list[Any]]:
    degrees = tuple(range(0, maximum_degree + 1, 2))
    gaunt = []
    for first in degrees:
        first_rows = []
        for second in degrees:
            row = []
            for third in degrees:
                integral = _half_range_legendre_triple(first, second, third)
                normalization = arb(
                    (2 * first + 1) * (2 * second + 1) * (2 * third + 1)
                ).sqrt()
                row.append(_arb_fraction(integral, arb) * normalization)
            first_rows.append(row)
        gaunt.append(first_rows)

    eigenvalues = []
    for degree in degrees:
        if degree == 0:
            eigenvalues.append(arb.pi() / 4)
            continue
        n = degree // 2
        magnitude = Fraction(
            math.factorial(2 * n) * math.factorial(2 * n - 2),
            2 ** (4 * n + 1)
            * math.factorial(n) ** 2
            * math.factorial(n - 1)
            * math.factorial(n + 1),
        )
        eigenvalues.append(-arb.pi() * _arb_fraction(magnitude, arb))
    return gaunt, eigenvalues


def _matrix(values: list[list[Any]], arb_mat: Any) -> Any:
    rows = len(values)
    columns = len(values[0])
    result = arb_mat(rows, columns)
    for row in range(rows):
        for column in range(columns):
            result[row, column] = values[row][column]
    return result


def _identity(dimension: int, arb: Any, arb_mat: Any) -> Any:
    result = arb_mat(dimension, dimension)
    for index in range(dimension):
        result[index, index] = arb(1)
    return result


def _zero(dimension: int, arb_mat: Any) -> Any:
    return arb_mat(dimension, dimension)


def _copy_block(
    target: Any,
    source: Any,
    row_offset: int,
    column_offset: int,
) -> None:
    for row in range(source.nrows()):
        for column in range(source.ncols()):
            target[row_offset + row, column_offset + column] = source[row, column]


def _extract_block(
    source: Any,
    row_offset: int,
    column_offset: int,
    dimension: int,
    arb_mat: Any,
) -> Any:
    result = arb_mat(dimension, dimension)
    for row in range(dimension):
        for column in range(dimension):
            result[row, column] = source[row_offset + row, column_offset + column]
    return result


def _frechet_first(generator: Any, direction: Any, arb_mat: Any) -> Any:
    dimension = generator.nrows()
    block = arb_mat(2 * dimension, 2 * dimension)
    _copy_block(block, generator, 0, 0)
    _copy_block(block, direction, 0, dimension)
    _copy_block(block, generator, dimension, dimension)
    exponential = block.exp()
    return _extract_block(exponential, 0, dimension, dimension, arb_mat)


def _ordered_frechet_second(
    generator: Any,
    first: Any,
    second: Any,
    arb_mat: Any,
) -> Any:
    dimension = generator.nrows()
    block = arb_mat(3 * dimension, 3 * dimension)
    _copy_block(block, generator, 0, 0)
    _copy_block(block, first, 0, dimension)
    _copy_block(block, generator, dimension, dimension)
    _copy_block(block, second, dimension, 2 * dimension)
    _copy_block(block, generator, 2 * dimension, 2 * dimension)
    exponential = block.exp()
    return _extract_block(exponential, 0, 2 * dimension, dimension, arb_mat)


def _frechet_second(
    generator: Any,
    first: Any,
    second: Any,
    same: bool,
    arb_mat: Any,
) -> Any:
    forward = _ordered_frechet_second(generator, first, second, arb_mat)
    if same:
        return forward * 2
    return forward + _ordered_frechet_second(
        generator,
        second,
        first,
        arb_mat,
    )


def _arb_box(center: float, radius: float, arb: Any) -> Any:
    outward_radius = math.nextafter(float(radius), math.inf)
    return arb(repr(float(center)), repr(outward_radius))


def _bounds(value: Any) -> tuple[float, float]:
    if isinstance(value, Real):
        scalar = float(value)
        return (
            math.nextafter(scalar, -math.inf),
            math.nextafter(scalar, math.inf),
        )
    return (
        math.nextafter(float(value.lower()), -math.inf),
        math.nextafter(float(value.upper()), math.inf),
    )


def _array_bounds(values: Any) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray(values, dtype=object)
    lower = np.empty(array.shape, dtype=float)
    upper = np.empty(array.shape, dtype=float)
    for index in np.ndindex(array.shape):
        lower[index], upper[index] = _bounds(array[index])
    return lower, upper


def _symmetric_eigenvalue_upper(matrix: Any) -> float:
    """Return an outward upper bound for every eigenvalue in an Arb box.

    ``arb_mat.eig(multiple=True)`` encloses the spectrum of the whole interval
    matrix, including overlapping eigenvalue clusters.  The physical generator
    is real symmetric for every point in the input box, so its eigenvalues are
    real; the real projection of each complex Arb enclosure is therefore a
    valid spectral enclosure.  Requiring the imaginary enclosure to contain
    zero catches accidental loss of the symmetric-real structure.
    """

    eigenvalues = matrix.eig(multiple=True)
    if len(eigenvalues) != matrix.nrows():
        raise RuntimeError("Arb did not enclose the complete generator spectrum")
    upper_bounds = []
    for eigenvalue in eigenvalues:
        if not eigenvalue.imag.contains(0):
            raise RuntimeError("Arb generator spectrum lost its real enclosure")
        upper = float(eigenvalue.real.upper())
        if not math.isfinite(upper):
            raise RuntimeError("Arb generator spectrum is not finite")
        upper_bounds.append(math.nextafter(upper, math.inf))
    return max(upper_bounds)


def _validate_inputs(
    center: np.ndarray,
    radii: np.ndarray,
    maximum_degree: int,
    persistence_length: float,
    precision_bits: int,
) -> tuple[np.ndarray, np.ndarray, int, float, int]:
    if (
        isinstance(maximum_degree, (bool, np.bool_))
        or not isinstance(maximum_degree, (Integral, np.integer))
        or maximum_degree < 2
        or maximum_degree % 2
    ):
        raise ValueError("maximum_degree must be a positive even integer")
    degree = int(maximum_degree)
    vector = np.asarray(center, dtype=float)
    widths = np.asarray(radii, dtype=float)
    expected = degree // 2 + 3
    if (
        vector.shape != (expected,)
        or widths.shape != vector.shape
        or np.any(~np.isfinite(vector))
        or np.any(~np.isfinite(widths))
        or np.any(widths <= 0.0)
    ):
        raise ValueError("center and radii must be finite positive paired vectors")
    if isinstance(persistence_length, bool) or not isinstance(
        persistence_length,
        Real,
    ):
        raise TypeError("persistence_length must be a finite positive real")
    persistence = float(persistence_length)
    if not math.isfinite(persistence) or persistence <= 0.0:
        raise ValueError("persistence_length must be a finite positive real")
    if (
        isinstance(precision_bits, bool)
        or not isinstance(precision_bits, Integral)
        or precision_bits < 64
    ):
        raise ValueError("precision_bits must be an integer at least 64")
    return vector, widths, degree, persistence, int(precision_bits)


def evaluate_chapter5_wlc_arb_coexistence_box(
    *,
    center: np.ndarray,
    radii: np.ndarray,
    maximum_degree: int,
    persistence_length: float,
    persistence_length_radius: float = 0.0,
    precision_bits: int = 128,
) -> Chapter5WLCArbCoexistenceBox:
    """Enclose the complete finite-modal coexistence residual and Jacobian."""

    vector, widths, degree, persistence, precision = _validate_inputs(
        center,
        radii,
        maximum_degree,
        persistence_length,
        precision_bits,
    )
    if (
        isinstance(persistence_length_radius, bool)
        or not isinstance(persistence_length_radius, Real)
    ):
        raise TypeError("persistence_length_radius must be a finite nonnegative real")
    persistence_radius = float(persistence_length_radius)
    if (
        not math.isfinite(persistence_radius)
        or persistence_radius < 0.0
        or persistence_radius >= persistence
    ):
        raise ValueError(
            "persistence_length_radius must be nonnegative and smaller than "
            "persistence_length"
        )
    arb, arb_mat, ctx = _load_flint()
    previous_precision = ctx.prec
    try:
        ctx.prec = precision
        gaunt, kappa = _exact_gaunt_and_onsager(degree, arb)
        dimension = len(kappa)
        mode_count = dimension - 1
        boxes = [
            _arb_box(value, radius, arb)
            for value, radius in zip(vector, widths)
        ]
        rho_i = boxes[0]
        rho_n = boxes[1]
        fields = boxes[2 : 2 + mode_count]
        lambda_effective = boxes[-1]

        gaunt_matrices = [
            _matrix(tensor, arb_mat) for tensor in gaunt
        ]
        generator = arb_mat(dimension, dimension)
        persistence_ball = _arb_box(
            persistence,
            persistence_radius,
            arb,
        )
        for index in range(dimension):
            angular_degree = 2 * index
            generator[index, index] = -arb(
                angular_degree * (angular_degree + 1)
            ) / (2 * persistence_ball)
        for field, tensor in zip(fields, gaunt_matrices[1:]):
            generator -= tensor * field
        shifted_generator = generator - _identity(
            dimension,
            arb,
            arb_mat,
        ) * lambda_effective
        transfer = shifted_generator.exp()

        lambda_lower = _bounds(lambda_effective)[0]
        nematic_gap_lower = math.nextafter(
            lambda_lower - _symmetric_eigenvalue_upper(generator),
            -math.inf,
        )
        if nematic_gap_lower <= 0.0:
            raise RuntimeError("nematic aggregate spectrum is not normalizable")

        identity = _identity(dimension, arb, arb_mat)
        resolvent = (identity - transfer).inv()
        q_matrix = resolvent - identity
        aggregate = q_matrix[0, 0]

        directions = [matrix * -1 for matrix in gaunt_matrices[1:]]
        log_persistence_direction = arb_mat(dimension, dimension)
        for index in range(dimension):
            angular_degree = 2 * index
            log_persistence_direction[index, index] = arb(
                angular_degree * (angular_degree + 1)
            ) / (2 * persistence_ball)
        first_transfer = [
            _frechet_first(shifted_generator, direction, arb_mat)
            for direction in directions
        ]
        first_transfer.append(transfer * -1)
        log_persistence_first_transfer = _frechet_first(
            shifted_generator,
            log_persistence_direction,
            arb_mat,
        )
        parameter_count = mode_count + 1
        second_transfer = [
            [None for _ in range(parameter_count)]
            for _ in range(parameter_count)
        ]
        for first_index in range(parameter_count):
            for second_index in range(first_index, parameter_count):
                if first_index == mode_count and second_index == mode_count:
                    value = transfer
                elif second_index == mode_count:
                    value = first_transfer[first_index] * -1
                else:
                    value = _frechet_second(
                        shifted_generator,
                        directions[first_index],
                        directions[second_index],
                        first_index == second_index,
                        arb_mat,
                    )
                second_transfer[first_index][second_index] = value
                second_transfer[second_index][first_index] = value
        parameter_log_persistence_transfer = []
        for parameter in range(parameter_count):
            if parameter == mode_count:
                mixed = log_persistence_first_transfer * -1
            else:
                mixed = _frechet_second(
                    shifted_generator,
                    directions[parameter],
                    log_persistence_direction,
                    False,
                    arb_mat,
                )
            parameter_log_persistence_transfer.append(mixed)

        q_first = []
        for derivative in first_transfer:
            q_first.append(
                (resolvent * derivative * resolvent)[0, 0]
            )
        q_second = [
            [arb(0) for _ in range(parameter_count)]
            for _ in range(parameter_count)
        ]
        for first_index in range(parameter_count):
            for second_index in range(parameter_count):
                first = first_transfer[first_index]
                second = first_transfer[second_index]
                mixed = second_transfer[first_index][second_index]
                q_second[first_index][second_index] = (
                    resolvent * mixed * resolvent
                    + resolvent * first * resolvent * second * resolvent
                    + resolvent * second * resolvent * first * resolvent
                )[0, 0]
        q_log_persistence = (
            resolvent * log_persistence_first_transfer * resolvent
        )[0, 0]
        q_parameter_log_persistence = []
        for parameter in range(parameter_count):
            first = first_transfer[parameter]
            mixed = parameter_log_persistence_transfer[parameter]
            q_parameter_log_persistence.append(
                (
                    resolvent * mixed * resolvent
                    + resolvent
                    * first
                    * resolvent
                    * log_persistence_first_transfer
                    * resolvent
                    + resolvent
                    * log_persistence_first_transfer
                    * resolvent
                    * first
                    * resolvent
                )[0, 0]
            )

        mass = -q_first[-1]
        molecular_modes = [-value for value in q_first[:-1]]
        odf_modes = [value / mass for value in molecular_modes]
        odf = [arb(1), *odf_modes]
        mass_derivatives = [-q_second[-1][index] for index in range(parameter_count)]
        mode_derivatives = [
            [-q_second[mode][index] for index in range(parameter_count)]
            for mode in range(mode_count)
        ]
        odf_derivatives = [
            [
                (
                    mode_derivatives[mode][index] * mass
                    - molecular_modes[mode] * mass_derivatives[index]
                )
                / mass**2
                for index in range(parameter_count)
            ]
            for mode in range(mode_count)
        ]
        mass_log_persistence_derivative = -q_parameter_log_persistence[-1]
        mode_log_persistence_derivatives = [
            -q_parameter_log_persistence[mode]
            for mode in range(mode_count)
        ]
        odf_log_persistence_derivatives = [
            (
                mode_log_persistence_derivatives[mode] * mass
                - molecular_modes[mode]
                * mass_log_persistence_derivative
            )
            / mass**2
            for mode in range(mode_count)
        ]

        mean_i = (1 + (1 + 4 * rho_i).sqrt()) / 2
        ratio_i = 1 - 1 / mean_i
        lambda_i_effective = -ratio_i.log()
        constant_i = 2 * rho_i * kappa[0]
        physical_i = lambda_i_effective - constant_i
        aggregate_i = rho_i / mean_i
        excluded_i = rho_i**2 * kappa[0]
        pressure_i = aggregate_i + excluded_i
        isotropic_gap_lower = _bounds(lambda_i_effective)[0]
        if isotropic_gap_lower <= 0.0:
            raise RuntimeError("isotropic aggregate spectrum is not normalizable")

        mean_i_derivative = 1 / (1 + 4 * rho_i).sqrt()
        ratio_i_derivative = mean_i_derivative / mean_i**2
        lambda_i_derivative = -ratio_i_derivative / ratio_i
        physical_i_derivative = lambda_i_derivative - 2 * kappa[0]
        aggregate_i_derivative = (
            1 / mean_i - rho_i * mean_i_derivative / mean_i**2
        )
        pressure_i_derivative = (
            aggregate_i_derivative + 2 * rho_i * kappa[0]
        )

        excluded_sum = sum(
            eigenvalue * coefficient**2
            for eigenvalue, coefficient in zip(kappa, odf)
        )
        excluded_n = rho_n**2 * excluded_sum
        pressure_n = aggregate + excluded_n
        physical_n = lambda_effective - 2 * rho_n * kappa[0]

        residuals = []
        for mode in range(mode_count):
            residuals.append(
                fields[mode]
                - 2 * rho_n * kappa[mode + 1] * odf_modes[mode]
            )
        residuals.append(mass / rho_n - 1)
        residuals.append(physical_i - physical_n)
        residuals.append(pressure_i - pressure_n)

        variable_count = mode_count + 3
        jacobian = [
            [arb(0) for _ in range(variable_count)]
            for _ in range(variable_count)
        ]
        for mode in range(mode_count):
            jacobian[mode][1] = -2 * kappa[mode + 1] * odf_modes[mode]
            for parameter in range(parameter_count):
                column = 2 + parameter
                jacobian[mode][column] = (
                    (1 if parameter == mode else 0)
                    - 2
                    * rho_n
                    * kappa[mode + 1]
                    * odf_derivatives[mode][parameter]
                )

        mass_row = mode_count
        jacobian[mass_row][1] = -mass / rho_n**2
        for parameter in range(parameter_count):
            jacobian[mass_row][2 + parameter] = (
                mass_derivatives[parameter] / rho_n
            )

        multiplier_row = mode_count + 1
        jacobian[multiplier_row][0] = physical_i_derivative
        jacobian[multiplier_row][1] = 2 * kappa[0]
        jacobian[multiplier_row][-1] = -1

        pressure_row = mode_count + 2
        jacobian[pressure_row][0] = pressure_i_derivative
        jacobian[pressure_row][1] = -2 * rho_n * excluded_sum
        for parameter in range(parameter_count):
            odf_sum_derivative = 2 * sum(
                kappa[mode + 1]
                * odf_modes[mode]
                * odf_derivatives[mode][parameter]
                for mode in range(mode_count)
            )
            pressure_n_derivative = (
                q_first[parameter]
                + rho_n**2 * odf_sum_derivative
            )
            jacobian[pressure_row][2 + parameter] = -pressure_n_derivative

        log_persistence_derivative = []
        for mode in range(mode_count):
            log_persistence_derivative.append(
                -2
                * rho_n
                * kappa[mode + 1]
                * odf_log_persistence_derivatives[mode]
            )
        log_persistence_derivative.append(
            mass_log_persistence_derivative / rho_n
        )
        log_persistence_derivative.append(arb(0))
        excluded_sum_log_persistence_derivative = 2 * sum(
            kappa[mode + 1]
            * odf_modes[mode]
            * odf_log_persistence_derivatives[mode]
            for mode in range(mode_count)
        )
        pressure_n_log_persistence_derivative = (
            q_log_persistence
            + rho_n**2 * excluded_sum_log_persistence_derivative
        )
        log_persistence_derivative.append(
            -pressure_n_log_persistence_derivative
        )

        gaunt_array = np.asarray(gaunt, dtype=object)
        kappa_array = np.asarray(kappa, dtype=object)
        residual_array = np.asarray(residuals, dtype=object)
        jacobian_array = np.asarray(jacobian, dtype=object)
        log_persistence_derivative_array = np.asarray(
            log_persistence_derivative,
            dtype=object,
        )
        gaunt_lower, gaunt_upper = _array_bounds(gaunt_array)
        onsager_lower, onsager_upper = _array_bounds(kappa_array)
        residual_lower, residual_upper = _array_bounds(residual_array)
        jacobian_lower, jacobian_upper = _array_bounds(jacobian_array)
        (
            log_persistence_derivative_lower,
            log_persistence_derivative_upper,
        ) = _array_bounds(log_persistence_derivative_array)
    finally:
        ctx.prec = previous_precision

    arrays = (
        gaunt_lower,
        gaunt_upper,
        onsager_lower,
        onsager_upper,
        residual_lower,
        residual_upper,
        jacobian_lower,
        jacobian_upper,
        log_persistence_derivative_lower,
        log_persistence_derivative_upper,
    )
    finite = all(np.all(np.isfinite(array)) for array in arrays)
    ordered = all(
        np.all(lower <= upper)
        for lower, upper in (
            (gaunt_lower, gaunt_upper),
            (onsager_lower, onsager_upper),
            (residual_lower, residual_upper),
            (jacobian_lower, jacobian_upper),
            (
                log_persistence_derivative_lower,
                log_persistence_derivative_upper,
            ),
        )
    )
    certified = bool(finite and ordered)
    return Chapter5WLCArbCoexistenceBox(
        center=vector.copy(),
        radii=widths.copy(),
        maximum_degree=degree,
        persistence_length=persistence,
        persistence_length_radius=persistence_radius,
        precision_bits=precision,
        gaunt_lower=gaunt_lower,
        gaunt_upper=gaunt_upper,
        onsager_lower=onsager_lower,
        onsager_upper=onsager_upper,
        residual_lower=residual_lower,
        residual_upper=residual_upper,
        jacobian_lower=jacobian_lower,
        jacobian_upper=jacobian_upper,
        log_persistence_derivative_lower=(
            log_persistence_derivative_lower
        ),
        log_persistence_derivative_upper=(
            log_persistence_derivative_upper
        ),
        isotropic_tail_gap_lower=isotropic_gap_lower,
        nematic_tail_gap_lower=nematic_gap_lower,
        exact_gaunt_enclosed=certified,
        exact_onsager_enclosed=certified,
        residual_interval_certified=certified,
        jacobian_interval_certified=certified,
        tails_normalizable=bool(
            isotropic_gap_lower > 0.0 and nematic_gap_lower > 0.0
        ),
        status=(
            "chapter5_wlc_arb_coexistence_box_closed"
            if certified
            else "chapter5_wlc_arb_coexistence_box_open"
        ),
    )


def certify_chapter5_wlc_arb_local_root(
    *,
    center: np.ndarray,
    radii: np.ndarray,
    maximum_degree: int,
    persistence_length: float,
    log_persistence_half_width: float = 0.0,
    precision_bits: int = 160,
) -> Chapter5WLCArbLocalRootCertificate:
    """Prove a unique finite-modal coexistence root in a centered box.

    The preconditioner is computed in binary64, but Krawczyk only requires it
    to be a fixed real matrix; every subsequent product is evaluated with
    directed Decimal interval arithmetic.  Arb independently encloses the
    center residual and the full-box Jacobian.
    """

    vector, widths, degree, persistence, precision = _validate_inputs(
        center,
        radii,
        maximum_degree,
        persistence_length,
        precision_bits,
    )
    if (
        isinstance(log_persistence_half_width, bool)
        or not isinstance(log_persistence_half_width, Real)
    ):
        raise TypeError("log_persistence_half_width must be a finite nonnegative real")
    log_half_width = float(log_persistence_half_width)
    if not math.isfinite(log_half_width) or log_half_width < 0.0:
        raise ValueError(
            "log_persistence_half_width must be finite and nonnegative"
        )
    persistence_radius = persistence * math.expm1(log_half_width)
    if persistence_radius >= persistence:
        raise ValueError("log_persistence_half_width is too large for this enclosure")
    point_radii = np.minimum(widths * 1e-12, np.full(widths.shape, 1e-30))
    point = evaluate_chapter5_wlc_arb_coexistence_box(
        center=vector,
        radii=point_radii,
        maximum_degree=degree,
        persistence_length=persistence,
        persistence_length_radius=persistence_radius,
        precision_bits=precision,
    )
    root_box = evaluate_chapter5_wlc_arb_coexistence_box(
        center=vector,
        radii=widths,
        maximum_degree=degree,
        persistence_length=persistence,
        persistence_length_radius=persistence_radius,
        precision_bits=precision,
    )
    midpoint_jacobian = 0.5 * (
        point.jacobian_lower + point.jacobian_upper
    )
    try:
        inverse = np.linalg.inv(midpoint_jacobian)
    except np.linalg.LinAlgError as error:
        raise RuntimeError("center Jacobian is singular") from error
    if np.any(~np.isfinite(inverse)):
        raise RuntimeError("center inverse is not finite")
    krawczyk = certify_krawczyk_root(
        center_residual=None,
        center_residual_lower=point.residual_lower,
        center_residual_upper=point.residual_upper,
        center_inverse=inverse,
        jacobian_lower=root_box.jacobian_lower,
        jacobian_upper=root_box.jacobian_upper,
        box_radii=widths,
        tail_gap_lower=min(
            root_box.isotropic_tail_gap_lower,
            root_box.nematic_tail_gap_lower,
        ),
    )
    certified = bool(
        point.residual_interval_certified
        and root_box.jacobian_interval_certified
        and root_box.tails_normalizable
        and krawczyk.certified_unique
    )
    return Chapter5WLCArbLocalRootCertificate(
        point_enclosure=point,
        root_box_enclosure=root_box,
        center_inverse=inverse,
        krawczyk=krawczyk,
        certified_unique=certified,
        status=(
            "chapter5_wlc_finite_modal_unique_root_certified"
            if certified
            else "chapter5_wlc_finite_modal_unique_root_open"
        ),
    )


def _fixed_interval_matvec_bounds(
    matrix_lower: np.ndarray,
    matrix_upper: np.ndarray,
    vector: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Outward binary64 bounds for one fixed-vector interval product."""

    dimension = vector.size
    lower = np.zeros(dimension, dtype=float)
    upper = np.zeros(dimension, dtype=float)
    for row in range(dimension):
        lo = 0.0
        hi = 0.0
        for column in range(dimension):
            products = (
                matrix_lower[row, column] * vector[column],
                matrix_upper[row, column] * vector[column],
            )
            product_lower = math.nextafter(min(products), -math.inf)
            product_upper = math.nextafter(max(products), math.inf)
            lo = math.nextafter(lo + product_lower, -math.inf)
            hi = math.nextafter(hi + product_upper, math.inf)
        lower[row] = lo
        upper[row] = hi
    return lower, upper


def certify_chapter5_wlc_arb_branch_tube(
    *,
    center: np.ndarray,
    log_persistence_tangent: np.ndarray,
    remainder_radii: np.ndarray,
    maximum_degree: int,
    persistence_length: float,
    log_persistence_half_width: float,
    precision_bits: int = 160,
) -> Chapter5WLCArbBranchTubeCertificate:
    """Prove one uniform finite-modal branch segment.

    In coordinates ``s=log(lp/lp0)`` and
    ``x=x0+t*s+y``, the residual at ``y=0`` is bounded by integrating
    ``F_x t + F_s``.  This preserves the first-order tangent cancellation that
    an uncorrelated interval box would otherwise lose.
    """

    vector, remainders, degree, persistence, precision = _validate_inputs(
        center,
        remainder_radii,
        maximum_degree,
        persistence_length,
        precision_bits,
    )
    tangent = np.asarray(log_persistence_tangent, dtype=float)
    if tangent.shape != vector.shape or np.any(~np.isfinite(tangent)):
        raise ValueError("log_persistence_tangent has the wrong shape")
    if (
        isinstance(log_persistence_half_width, bool)
        or not isinstance(log_persistence_half_width, Real)
    ):
        raise TypeError("log_persistence_half_width must be a finite positive real")
    half_width = float(log_persistence_half_width)
    if not math.isfinite(half_width) or half_width <= 0.0:
        raise ValueError("log_persistence_half_width must be finite and positive")
    persistence_radius = persistence * math.expm1(half_width)
    if persistence_radius >= persistence:
        raise ValueError("log_persistence_half_width is too large for this enclosure")

    point = evaluate_chapter5_wlc_arb_coexistence_box(
        center=vector,
        radii=np.minimum(remainders * 1e-12, np.full(vector.shape, 1e-30)),
        maximum_degree=degree,
        persistence_length=persistence,
        precision_bits=precision,
    )
    tube_radii = np.abs(tangent) * half_width + remainders
    tube = evaluate_chapter5_wlc_arb_coexistence_box(
        center=vector,
        radii=tube_radii,
        maximum_degree=degree,
        persistence_length=persistence,
        persistence_length_radius=persistence_radius,
        precision_bits=precision,
    )
    tangent_lower, tangent_upper = _fixed_interval_matvec_bounds(
        tube.jacobian_lower,
        tube.jacobian_upper,
        tangent,
    )
    derivative_lower = np.nextafter(
        tangent_lower + tube.log_persistence_derivative_lower,
        -math.inf,
    )
    derivative_upper = np.nextafter(
        tangent_upper + tube.log_persistence_derivative_upper,
        math.inf,
    )
    derivative_abs_upper = np.nextafter(
        np.maximum(np.abs(derivative_lower), np.abs(derivative_upper)),
        math.inf,
    )
    predictor_error = np.nextafter(
        half_width * derivative_abs_upper,
        math.inf,
    )
    predictor_residual_lower = np.nextafter(
        point.residual_lower - predictor_error,
        -math.inf,
    )
    predictor_residual_upper = np.nextafter(
        point.residual_upper + predictor_error,
        math.inf,
    )

    midpoint_jacobian = 0.5 * (
        point.jacobian_lower + point.jacobian_upper
    )
    try:
        inverse = np.linalg.inv(midpoint_jacobian)
    except np.linalg.LinAlgError as error:
        raise RuntimeError("center Jacobian is singular") from error
    krawczyk = certify_krawczyk_root(
        center_residual=None,
        center_residual_lower=predictor_residual_lower,
        center_residual_upper=predictor_residual_upper,
        center_inverse=inverse,
        jacobian_lower=tube.jacobian_lower,
        jacobian_upper=tube.jacobian_upper,
        box_radii=remainders,
        tail_gap_lower=min(
            tube.isotropic_tail_gap_lower,
            tube.nematic_tail_gap_lower,
        ),
    )
    certified = bool(
        point.residual_interval_certified
        and tube.jacobian_interval_certified
        and tube.tails_normalizable
        and krawczyk.certified_unique
    )
    return Chapter5WLCArbBranchTubeCertificate(
        center=vector.copy(),
        log_persistence_tangent=tangent.copy(),
        log_persistence_half_width=half_width,
        remainder_radii=remainders.copy(),
        point_enclosure=point,
        tube_enclosure=tube,
        predictor_residual_lower=predictor_residual_lower,
        predictor_residual_upper=predictor_residual_upper,
        center_inverse=inverse,
        krawczyk=krawczyk,
        certified_uniform_unique=certified,
        status=(
            "chapter5_wlc_finite_modal_branch_tube_certified"
            if certified
            else "chapter5_wlc_finite_modal_branch_tube_open"
        ),
    )


def assemble_chapter5_wlc_arb_branch_atlas(
    *,
    tubes: tuple[Chapter5WLCArbBranchTubeCertificate, ...],
    minimum_persistence_length: float,
    maximum_persistence_length: float,
) -> Chapter5WLCArbBranchAtlasCertificate:
    """Assemble certified tubes and expose every uncovered interval."""

    if not isinstance(tubes, tuple) or not tubes:
        raise ValueError("tubes must be a nonempty tuple")
    if any(
        not isinstance(tube, Chapter5WLCArbBranchTubeCertificate)
        for tube in tubes
    ):
        raise TypeError("tubes contain an invalid certificate")
    lower_persistence = _positive_real_for_atlas(
        minimum_persistence_length,
        "minimum_persistence_length",
    )
    upper_persistence = _positive_real_for_atlas(
        maximum_persistence_length,
        "maximum_persistence_length",
    )
    if lower_persistence >= upper_persistence:
        raise ValueError("atlas persistence bounds must be increasing")
    target_lower = math.log(lower_persistence)
    target_upper = math.log(upper_persistence)
    ordered = tuple(
        sorted(
            tubes,
            key=lambda item: item.tube_enclosure.persistence_length,
        )
    )
    intervals = []
    for tube in ordered:
        center_log = math.log(tube.tube_enclosure.persistence_length)
        half_width = tube.log_persistence_half_width
        left = max(target_lower, center_log - half_width)
        right = min(target_upper, center_log + half_width)
        if right >= target_lower and left <= target_upper and left <= right:
            intervals.append((left, right))
    gaps = []
    cursor = target_lower
    for left, right in intervals:
        if left > cursor:
            gaps.append((cursor, left))
        cursor = max(cursor, right)
    if cursor < target_upper:
        gaps.append((cursor, target_upper))
    all_certified = all(tube.certified_uniform_unique for tube in ordered)
    coverage = bool(all_certified and not gaps)
    first_gap = (
        (math.exp(gaps[0][0]), math.exp(gaps[0][1]))
        if gaps
        else None
    )
    return Chapter5WLCArbBranchAtlasCertificate(
        tubes=ordered,
        target_persistence_bounds=(lower_persistence, upper_persistence),
        covered_log_intervals=tuple(intervals),
        uncovered_log_intervals=tuple(gaps),
        first_uncovered_persistence_interval=first_gap,
        all_tubes_certified=all_certified,
        coverage_complete=coverage,
        status=(
            "chapter5_wlc_arb_branch_atlas_covered"
            if coverage
            else "chapter5_wlc_arb_branch_atlas_uncertified_tube"
            if not all_certified
            else "chapter5_wlc_arb_branch_atlas_has_gaps"
        ),
    )


def _positive_real_for_atlas(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite positive real")
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive real")
    return scalar
