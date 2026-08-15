"""Exact-center log-persistence derivative tail for the WLC semigroup."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Any

import numpy as np

from chromonic.chapter5_wlc_h4_semigroup import (
    Chapter5WLCH4AffineSemigroupEnvelope,
    Chapter5WLCH4AffineSemigroupFieldTail,
    Chapter5WLCH4SemigroupEnvelope,
    _arb_abs_upper,
    _arb_column,
    _arb_matrix_center,
    _arb_submatrix,
    _arb_vector_norm_upper,
    _exact_generator,
    _field_derivative_bounds,
    _field_signature,
    _load_flint,
)
from chromonic.chapter6_terminal_theorem import (
    chapter6_onsager_even_eigenvalue_closed_form,
)
from chromonic.chapter6_wlc_arb_block_jet import (
    chapter6_enclose_binary64,
)


@dataclass(frozen=True)
class Chapter5WLCPersistenceSemigroupDerivative:
    """Center ``H2`` derivative envelope and its P402+ energy image."""

    represented_maximum_degree: int
    first_remote_degree: int
    first_unretained_degree: int
    precision_bits: int
    log_persistence_half_width: float
    derivative_spectral_component_count: int
    derivative_remainder_gap_lower: float
    leading_leading_h2_prefactor_upper: float
    leading_source_remainder_h2_prefactor_upper: float
    projected_output_remainder_h2_prefactor_upper: float
    spectral_h2_multiplier_norm_upper: float
    output_remainder_h2_prefactor_upper: float
    double_remainder_h2_prefactor_upper: float
    semigroup_derivative_h2_prefactor_upper: float
    semigroup_multiplier_h2_prefactor_upper: float
    geometric_derivative_moment_upper: float
    normalized_population_h2_derivative_upper: float
    interaction_h2_ratio_upper: float
    remote_energy_derivative_upper: float
    unretained_interaction_h2_ratio_upper: float
    unretained_energy_derivative_upper: float
    required_remote_energy_derivative_upper: float
    exact_leading_direction_enclosed: bool
    spectral_remainder_enclosed: bool
    center_parameter_derivative_transfer: bool
    source_rectangle_transferred: bool
    continuum_branch_tube_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        return bool(
            self.represented_maximum_degree >= 20
            and self.first_remote_degree
            == self.represented_maximum_degree + 2
            and self.precision_bits >= 96
            and self.log_persistence_half_width > 0.0
            and self.derivative_spectral_component_count >= 6
            and self.derivative_remainder_gap_lower > 0.0
            and self.spectral_h2_multiplier_norm_upper > 0.0
            and self.semigroup_derivative_h2_prefactor_upper > 0.0
            and self.semigroup_multiplier_h2_prefactor_upper > 0.0
            and self.geometric_derivative_moment_upper > 0.0
            and self.normalized_population_h2_derivative_upper > 0.0
            and self.interaction_h2_ratio_upper > 0.0
            and self.unretained_interaction_h2_ratio_upper
            > self.interaction_h2_ratio_upper
            and self.unretained_energy_derivative_upper
            > self.remote_energy_derivative_upper
            and self.remote_energy_derivative_upper
            < self.required_remote_energy_derivative_upper
            and self.exact_leading_direction_enclosed
            and self.spectral_remainder_enclosed
            and self.center_parameter_derivative_transfer
            and not self.source_rectangle_transferred
            and not self.continuum_branch_tube_certified
            and self.status
            == "chapter5_wlc_center_persistence_derivative_enclosed"
        )


@dataclass(frozen=True)
class Chapter5WLCAffinePersistenceSemigroupDerivative:
    """Uniform P402+ derivative bound on one affine operator interval."""

    represented_maximum_degree: int
    first_remote_degree: int
    log_persistence_half_width: float
    molecular_density_interval: tuple[float, float]
    uniform_tail_gap_lower: float
    uniform_h2_semigroup_operator_norm_upper: float
    uniform_direction_h4_to_h2_norm_upper: float
    uniform_semigroup_derivative_h2_prefactor_upper: float
    uniform_semigroup_multiplier_h2_prefactor_upper: float
    uniform_geometric_derivative_moment_upper: float
    uniform_normalized_population_h2_derivative_upper: float
    uniform_interaction_h2_ratio_upper: float
    uniform_remote_energy_derivative_upper: float
    required_remote_energy_derivative_upper: float
    affine_remote_derivative_transferred: bool
    source_rectangle_transferred: bool
    continuum_branch_tube_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        density_lower, density_upper = self.molecular_density_interval
        return bool(
            self.represented_maximum_degree >= 20
            and self.represented_maximum_degree % 2 == 0
            and self.first_remote_degree
            == self.represented_maximum_degree + 2
            and self.log_persistence_half_width > 0.0
            and 0.0 < density_lower <= density_upper
            and self.uniform_tail_gap_lower > 0.0
            and self.uniform_h2_semigroup_operator_norm_upper > 1.0
            and self.uniform_direction_h4_to_h2_norm_upper > 0.0
            and self.uniform_semigroup_derivative_h2_prefactor_upper > 0.0
            and self.uniform_semigroup_multiplier_h2_prefactor_upper > 0.0
            and self.uniform_geometric_derivative_moment_upper > 0.0
            and self.uniform_normalized_population_h2_derivative_upper > 0.0
            and self.uniform_interaction_h2_ratio_upper > 0.0
            and 0.0 < self.uniform_remote_energy_derivative_upper
            < self.required_remote_energy_derivative_upper
            and self.affine_remote_derivative_transferred
            and not self.source_rectangle_transferred
            and not self.continuum_branch_tube_certified
            and self.status
            == "chapter5_wlc_affine_remote_derivative_enclosed"
        )


@dataclass(frozen=True)
class Chapter5WLCAffinePersistenceL2Derivative:
    """Uniform remote derivative using only a bounded full-field potential.

    This certificate deliberately avoids a Sobolev operator-semigroup norm.
    The fixed high-degree field tail enters by the self-adjoint bounded-
    perturbation theorem in ``L2``.  The complete source gains two angular
    derivatives from ``B exp(tB)1 = exp(tB) B1``; the differentiated source is
    needed only in ``L2``.  The first omitted Onsager eigenvalue then converts
    the population bound to the remote interaction-energy norm.
    """

    represented_maximum_degree: int
    first_remote_degree: int
    log_persistence_half_width: float
    molecular_density_interval: tuple[float, float]
    uniform_tail_gap_lower: float
    full_field_linf_upper: float
    full_potential_magnitude_upper: float
    uniform_source_h2_graph_prefactor_upper: float
    h2_to_linf_embedding_upper: float
    uniform_source_linf_prefactor_upper: float
    uniform_direction_source_l2_prefactor_upper: float
    uniform_geometric_first_moment_upper: float
    uniform_geometric_derivative_moment_upper: float
    uniform_normalized_population_l2_upper: float
    uniform_normalized_population_l2_derivative_upper: float
    uniform_interaction_l2_ratio_upper: float
    uniform_remote_energy_derivative_upper: float
    required_remote_energy_derivative_upper: float
    fixed_tail_l2_bounded_perturbation: bool
    full_field_h2_source_enclosed: bool
    affine_remote_derivative_transferred: bool
    source_rectangle_transferred: bool
    continuum_branch_tube_certified: bool
    status: str

    @property
    def closed(self) -> bool:
        density_lower, density_upper = self.molecular_density_interval
        return bool(
            self.represented_maximum_degree >= 20
            and self.represented_maximum_degree % 2 == 0
            and self.first_remote_degree
            == self.represented_maximum_degree + 2
            and self.log_persistence_half_width > 0.0
            and 0.0 < density_lower <= density_upper
            and self.uniform_tail_gap_lower > 0.0
            and self.full_field_linf_upper > 0.0
            and self.full_potential_magnitude_upper > 0.0
            and self.uniform_source_h2_graph_prefactor_upper > 1.0
            and self.h2_to_linf_embedding_upper >= math.sqrt(2.0)
            and self.uniform_source_linf_prefactor_upper > 1.0
            and self.uniform_direction_source_l2_prefactor_upper > 0.0
            and self.uniform_geometric_first_moment_upper > 0.0
            and self.uniform_geometric_derivative_moment_upper > 0.0
            and self.uniform_normalized_population_l2_upper > 0.0
            and self.uniform_normalized_population_l2_derivative_upper > 0.0
            and self.uniform_interaction_l2_ratio_upper > 0.0
            and 0.0 < self.uniform_remote_energy_derivative_upper
            < self.required_remote_energy_derivative_upper
            and self.fixed_tail_l2_bounded_perturbation
            and self.full_field_h2_source_enclosed
            and self.affine_remote_derivative_transferred
            and not self.source_rectangle_transferred
            and not self.continuum_branch_tube_certified
            and self.status
            == "chapter5_wlc_affine_l2_remote_derivative_enclosed"
        )


def _positive(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise TypeError(f"{name} must be a finite positive real")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite positive real")
    return result


def certify_chapter5_wlc_affine_persistence_l2_derivative(
    *,
    affine_semigroup: Chapter5WLCH4AffineSemigroupEnvelope,
    fixed_field_tail: Chapter5WLCH4AffineSemigroupFieldTail,
    field_log_persistence_tangent: object,
    lambda_log_persistence_tangent: float,
    molecular_density: float,
    nematic_density_log_persistence_tangent: float,
    density_remainder_radius: float,
    represented_maximum_degree: int,
    angular_excluded_scale: float,
    activity_prefactor: float,
    required_remote_energy_derivative_upper: float,
) -> Chapter5WLCAffinePersistenceL2Derivative:
    """Enclose the P402+ derivative without an H2/H4 operator bound.

    Let ``B=-D L-W-lambda`` on the normalized axisymmetric sphere.  The
    complete fixed field tail is a bounded self-adjoint multiplication
    operator, so Weyl's inequality lowers the P20 affine spectral gap by at
    most ``||W_tail||inf``.  For the full operator,

    ``||L exp(tB)1||2 <= 2 ||W+lambda||inf exp(-tau t) / D``.

    Thus the source has a uniform H2 graph bound.  Differentiating in
    ``s=log(lp/10)`` gives an L2 Duhamel source bounded by
    ``C_dir t exp(-tau t)``.  The segment population is a sum of products of
    two contour propagators; H2-to-Linf on the even axisymmetric sphere and
    the exact geometric first/second moments close its L2 derivative.  No
    source-specific Sobolev prefactor is used as an operator norm.
    """

    if not isinstance(affine_semigroup, Chapter5WLCH4AffineSemigroupEnvelope):
        raise TypeError("affine_semigroup must be a typed affine envelope")
    if not affine_semigroup.closed:
        raise ValueError("affine_semigroup must be closed")
    if not isinstance(fixed_field_tail, Chapter5WLCH4AffineSemigroupFieldTail):
        raise TypeError("fixed_field_tail must be a typed field-tail diagnostic")
    if fixed_field_tail.affine_semigroup is not affine_semigroup:
        raise ValueError("fixed_field_tail must extend the supplied affine envelope")

    tangent = np.asarray(field_log_persistence_tangent, dtype=float)
    expected_modes = affine_semigroup.interval_semigroup.source_maximum_degree // 2
    if tangent.shape != (expected_modes,) or np.any(~np.isfinite(tangent)):
        raise ValueError("field tangent must match the affine source modes")
    lambda_tangent = float(lambda_log_persistence_tangent)
    density_tangent = float(nematic_density_log_persistence_tangent)
    if not math.isfinite(lambda_tangent) or not math.isfinite(density_tangent):
        raise ValueError("parameter tangents must be finite")
    density = _positive(molecular_density, "molecular_density")
    density_remainder = float(density_remainder_radius)
    if not math.isfinite(density_remainder) or density_remainder < 0.0:
        raise ValueError("density_remainder_radius must be finite and nonnegative")
    represented = int(represented_maximum_degree)
    if represented < 20 or represented % 2:
        raise ValueError("represented_maximum_degree must be even and at least 20")
    angular_scale = _positive(angular_excluded_scale, "angular_excluded_scale")
    activity = _positive(activity_prefactor, "activity_prefactor")
    required = _positive(
        required_remote_energy_derivative_upper,
        "required_remote_energy_derivative_upper",
    )

    half_width = affine_semigroup.log_persistence_half_width
    density_radius = math.nextafter(
        abs(density_tangent) * half_width + density_remainder,
        math.inf,
    )
    density_interval = (
        math.nextafter(density - density_radius, -math.inf),
        math.nextafter(density + density_radius, math.inf),
    )
    density_lower, density_upper = density_interval
    if density_lower <= 0.0:
        raise ValueError("density interval crosses zero")

    tail_linf = fixed_field_tail.tail_field_value_linf_upper
    gap = math.nextafter(
        affine_semigroup.uniform_tail_gap_lower - tail_linf,
        -math.inf,
    )
    if gap <= 0.0:
        raise ValueError("fixed field tail closes the spectral gap")
    interval_source = affine_semigroup.interval_semigroup
    full_field_linf = math.nextafter(
        interval_source.field_linf_upper + tail_linf,
        math.inf,
    )
    lambda_magnitude = max(
        abs(affine_semigroup.lambda_effective_interval[0]),
        abs(affine_semigroup.lambda_effective_interval[1]),
    )
    potential = math.nextafter(full_field_linf + lambda_magnitude, math.inf)
    persistence_upper = affine_semigroup.persistence_length_interval[1]

    # ||u||_H2 <= ||u||_2 + ||L u||_2 and
    # D ||L u|| <= ||B u|| + ||(W+lambda)u||.
    source_h2 = math.nextafter(
        1.0 + 4.0 * persistence_upper * potential,
        math.inf,
    )
    # For normalized even Legendre coefficients, Cauchy--Schwarz and the
    # integral test give sum_l (2l+1)/(1+l(l+1))^2 <= 2.
    h2_embedding = math.nextafter(math.sqrt(2.0), math.inf)
    source_linf = math.nextafter(h2_embedding * source_h2, math.inf)
    tangent_linf = _field_derivative_bounds(tangent)[0]
    direction_source = math.nextafter(
        2.0 * potential + tangent_linf + abs(lambda_tangent),
        math.inf,
    )

    q = math.nextafter(math.exp(-gap), math.inf)
    if not 0.0 < q < 1.0:
        raise ValueError("uniform annealed geometric ratio is not normalizable")
    geometric_first = math.nextafter(1.0 / (1.0 - q) ** 2, math.inf)
    geometric_derivative = math.nextafter(
        2.0 / (1.0 - q) ** 3,
        math.inf,
    )
    base_population = math.nextafter(
        activity * source_linf * geometric_first / density_lower,
        math.inf,
    )
    population_derivative = math.nextafter(
        activity
        * direction_source
        * source_linf
        * geometric_derivative
        / density_lower
        + abs(density_tangent) / density_lower * base_population,
        math.inf,
    )

    first_remote = represented + 2
    onsager = -chapter6_onsager_even_eigenvalue_closed_form(first_remote)
    interaction_ratio = math.nextafter(
        2.0 * angular_scale * density_upper * onsager,
        math.inf,
    )
    remote_energy = math.nextafter(
        math.sqrt(interaction_ratio) * population_derivative,
        math.inf,
    )
    enclosed = bool(remote_energy < required)
    return Chapter5WLCAffinePersistenceL2Derivative(
        represented_maximum_degree=represented,
        first_remote_degree=first_remote,
        log_persistence_half_width=half_width,
        molecular_density_interval=density_interval,
        uniform_tail_gap_lower=gap,
        full_field_linf_upper=full_field_linf,
        full_potential_magnitude_upper=potential,
        uniform_source_h2_graph_prefactor_upper=source_h2,
        h2_to_linf_embedding_upper=h2_embedding,
        uniform_source_linf_prefactor_upper=source_linf,
        uniform_direction_source_l2_prefactor_upper=direction_source,
        uniform_geometric_first_moment_upper=geometric_first,
        uniform_geometric_derivative_moment_upper=geometric_derivative,
        uniform_normalized_population_l2_upper=base_population,
        uniform_normalized_population_l2_derivative_upper=(
            population_derivative
        ),
        uniform_interaction_l2_ratio_upper=interaction_ratio,
        uniform_remote_energy_derivative_upper=remote_energy,
        required_remote_energy_derivative_upper=required,
        fixed_tail_l2_bounded_perturbation=True,
        full_field_h2_source_enclosed=True,
        affine_remote_derivative_transferred=enclosed,
        source_rectangle_transferred=False,
        continuum_branch_tube_certified=False,
        status=(
            "chapter5_wlc_affine_l2_remote_derivative_enclosed"
            if enclosed
            else "chapter5_wlc_affine_l2_remote_derivative_open"
        ),
    )


def _direction_generator(
    *,
    maximum_degree: int,
    field_tangent: np.ndarray,
    persistence_length: float,
    lambda_tangent: float,
    arb: Any,
    arb_mat: Any,
) -> Any:
    """Exact retained direction ``partial_log(lp)(A-lambda)``."""

    zero_field = np.zeros_like(field_tangent)
    direction = _exact_generator(
        maximum_degree=maximum_degree,
        field_coefficients=zero_field,
        persistence_length=persistence_length,
        arb=arb,
        arb_mat=arb_mat,
    )
    # The helper has ``-D L`` on the diagonal; log-persistence
    # differentiation changes its sign.
    direction *= -1
    field_operator = _exact_generator(
        maximum_degree=maximum_degree,
        field_coefficients=field_tangent,
        persistence_length=persistence_length,
        arb=arb,
        arb_mat=arb_mat,
    )
    zero_operator = _exact_generator(
        maximum_degree=maximum_degree,
        field_coefficients=zero_field,
        persistence_length=persistence_length,
        arb=arb,
        arb_mat=arb_mat,
    )
    direction += field_operator - zero_operator
    for index in range(direction.nrows()):
        direction[index, index] -= chapter6_enclose_binary64(lambda_tangent)
    return direction


def _weighted_h2_norm_upper(vector: Any) -> float:
    total = 0.0
    for index in range(vector.nrows()):
        degree = 2 * index
        weight = 1 + degree * (degree + 1)
        total = math.nextafter(
            total + (weight * _arb_abs_upper(vector[index, 0])) ** 2,
            math.inf,
        )
    return math.nextafter(math.sqrt(total), math.inf)


def certify_chapter5_wlc_center_persistence_semigroup_derivative(
    *,
    field_coefficients: object,
    field_log_persistence_tangent: object,
    lambda_log_persistence_tangent: float,
    nematic_density_log_persistence_tangent: float,
    persistence_length: float,
    molecular_density: float,
    represented_maximum_degree: int,
    log_persistence_half_width: float,
    semigroup: Chapter5WLCH4SemigroupEnvelope,
    derivative_spectral_expansion: (
        Chapter5WLCH4SemigroupEnvelope | None
    ) = None,
    required_remote_energy_derivative_upper: float,
    precision_bits: int = 128,
) -> Chapter5WLCPersistenceSemigroupDerivative:
    """Enclose the center P402+ derivative without finite-degree sampling.

    In the eigenbasis of ``B=A-lambda``, every divided exponential obeys

    ``|exp[t alpha_j, t alpha_k]| <= t exp(-tau t)``.

    The leading double sum is evaluated with Arb trial eigenvectors.  A
    separate, compatible spectral expansion may contain more isolated
    components than the global source theorem.  It is used only here: the
    original closed source envelope remains the authority for the all-time
    H4 and pointwise population bounds.

    Let ``P`` be the expanded leading spectral projector, ``Q=I-P``, and let
    ``gamma-tau>0`` be the certified gap between the ``Q`` and leading decay
    rates.  The four Duhamel blocks are bounded separately.  ``PHP`` uses the
    ordinary ``t exp(-tau t)`` divided-exponential bound.  The mixed blocks
    gain ``1/(gamma-tau)`` because aggregate lengths satisfy ``n>=1``.  The
    ``QHQ`` block gains ``exp(-(gamma-tau))``.  The ``QHP`` vector is formed
    explicitly with Arb and corrected for both Ritz eigenvector errors and
    the difference between the trial and exact projectors.  Thus the coarse
    elliptic H2 multiplier is applied only to the actual projected remainder,
    not to the complete leading output.
    """

    if not isinstance(semigroup, Chapter5WLCH4SemigroupEnvelope):
        raise TypeError("semigroup must be a typed certificate")
    if not semigroup.closed:
        raise ValueError("semigroup must be closed")
    field = np.asarray(field_coefficients, dtype=float)
    if semigroup.field_signature != _field_signature(field):
        raise ValueError("semigroup does not match the supplied center field")
    expansion = (
        semigroup
        if derivative_spectral_expansion is None
        else derivative_spectral_expansion
    )
    if not isinstance(expansion, Chapter5WLCH4SemigroupEnvelope):
        raise TypeError("derivative_spectral_expansion must be a typed certificate")
    same_center = bool(
        expansion.source_maximum_degree == semigroup.source_maximum_degree
        and expansion.ritz_maximum_degree == semigroup.ritz_maximum_degree
        and expansion.exact_generator_maximum_degree
        == semigroup.exact_generator_maximum_degree
        and expansion.persistence_length == semigroup.persistence_length
        and expansion.lambda_effective == semigroup.lambda_effective
        and expansion.field_linf_upper == semigroup.field_linf_upper
        and expansion.field_gradient_linf_upper
        == semigroup.field_gradient_linf_upper
        and expansion.field_laplacian_linf_upper
        == semigroup.field_laplacian_linf_upper
        and expansion.field_signature == semigroup.field_signature
    )
    if not same_center:
        raise ValueError(
            "derivative spectral expansion must use the same center operator"
        )
    if not expansion.closed:
        raise ValueError("derivative_spectral_expansion must be closed")
    if expansion.spectral_component_count < semigroup.spectral_component_count:
        raise ValueError(
            "derivative spectral expansion cannot contain fewer components"
        )
    tangent = np.asarray(field_log_persistence_tangent, dtype=float)
    if (
        field.ndim != 1
        or tangent.shape != field.shape
        or np.any(~np.isfinite(field))
        or np.any(~np.isfinite(tangent))
    ):
        raise ValueError("field and tangent must be matching finite vectors")
    if semigroup.source_maximum_degree != 2 * len(field):
        raise ValueError("semigroup and field source degrees do not match")
    persistence = _positive(persistence_length, "persistence_length")
    density = _positive(molecular_density, "molecular_density")
    half_width = _positive(
        log_persistence_half_width,
        "log_persistence_half_width",
    )
    required = _positive(
        required_remote_energy_derivative_upper,
        "required_remote_energy_derivative_upper",
    )
    lambda_tangent = float(lambda_log_persistence_tangent)
    density_tangent = float(nematic_density_log_persistence_tangent)
    if not math.isfinite(lambda_tangent) or not math.isfinite(density_tangent):
        raise ValueError("parameter tangents must be finite")
    represented = int(represented_maximum_degree)
    if represented < 20 or represented % 2:
        raise ValueError("represented_maximum_degree must be even and at least 20")
    precision = int(precision_bits)
    if precision < 96:
        raise ValueError("precision_bits must be at least 96")

    value_tangent, gradient_tangent, laplacian_tangent = (
        _field_derivative_bounds(tangent)
    )
    diffusion = 1.0 / (2.0 * persistence)
    h2_to_l2 = math.nextafter(
        diffusion + value_tangent + abs(lambda_tangent),
        math.inf,
    )
    h4_to_h2 = math.nextafter(
        diffusion
        + 2.0 * value_tangent
        + 2.0 * gradient_tangent
        + laplacian_tangent
        + abs(lambda_tangent),
        math.inf,
    )

    arb, arb_mat, ctx = _load_flint()
    previous_precision = ctx.prec
    ctx.prec = precision
    try:
        exact_degree = expansion.exact_generator_maximum_degree
        ritz_dimension = expansion.ritz_maximum_degree // 2 + 1
        generator = _exact_generator(
            maximum_degree=exact_degree,
            field_coefficients=field,
            persistence_length=persistence,
            arb=arb,
            arb_mat=arb_mat,
        )
        finite = _arb_submatrix(
            generator,
            0,
            ritz_dimension,
            0,
            ritz_dimension,
            arb_mat,
        )
        finite_center = _arb_matrix_center(finite)
        finite_values, finite_vectors = np.linalg.eigh(finite_center)
        order = np.argsort(finite_values)[::-1]
        direction = _direction_generator(
            maximum_degree=exact_degree,
            field_tangent=tangent,
            persistence_length=persistence,
            lambda_tangent=lambda_tangent,
            arb=arb,
            arb_mat=arb_mat,
        )

        trials = []
        direction_outputs = []
        for rank in range(expansion.spectral_component_count):
            values = np.zeros(exact_degree // 2 + 1)
            values[:ritz_dimension] = finite_vectors[:, int(order[rank])]
            trial = _arb_column(
                values,
                normalize=True,
                arb=arb,
                arb_mat=arb_mat,
            )
            trials.append(trial)
            direction_outputs.append(direction * trial)

        leading_leading = 0.0
        projected_output = 0.0
        eigen_h2_square_sum = math.fsum(
            component.eigen_h2_graph_norm_upper**2
            for component in expansion.components
        )
        exact_projection_h2_norm = math.nextafter(
            1.0 + math.sqrt(eigen_h2_square_sum),
            math.inf,
        )
        trial_projector_error = math.nextafter(
            math.fsum(
                component.eigenvector_h2_graph_error_upper
                + component.trial_h2_graph_norm_upper
                * component.eigenvector_l2_error_upper
                for component in expansion.components
            ),
            math.inf,
        )
        for row, row_component in enumerate(expansion.components):
            row_h2 = row_component.eigen_h2_graph_norm_upper
            trial_output = direction_outputs[row]
            projected_trial_output = trial_output
            for trial in trials:
                projected_trial_output = projected_trial_output - trial * (
                    trial.transpose() * trial_output
                )[0, 0]
            exact_output_remainder = math.nextafter(
                _weighted_h2_norm_upper(projected_trial_output)
                + trial_projector_error
                * _arb_vector_norm_upper(trial_output)
                + exact_projection_h2_norm
                * h4_to_h2
                * row_component.eigenvector_h4_graph_error_upper,
                math.inf,
            )
            projected_output = math.nextafter(
                projected_output
                + row_component.eigen_projection_upper
                * exact_output_remainder,
                math.inf,
            )
            for column, column_component in enumerate(expansion.components):
                trial_element = (
                    trials[row].transpose()
                    * direction
                    * trials[column]
                )[0, 0]
                element_upper = _arb_abs_upper(trial_element)
                element_upper = math.nextafter(
                    element_upper
                    + h2_to_l2
                    * (
                        row_component.eigenvector_l2_error_upper
                        * column_component.eigen_h2_graph_norm_upper
                        + column_component.eigenvector_l2_error_upper
                        * row_component.trial_h2_graph_norm_upper
                    ),
                    math.inf,
                )
                leading_leading = math.nextafter(
                    leading_leading
                    + row_h2
                    * element_upper
                    * column_component.eigen_projection_upper,
                    math.inf,
                )
    finally:
        ctx.prec = previous_precision

    derivative_gap = math.nextafter(
        expansion.remainder_spectral_gap_lower - expansion.tail_gap_lower,
        -math.inf,
    )
    if derivative_gap <= 0.0:
        raise ValueError("derivative spectral expansion has no remainder gap")
    leading_source_remainder = math.nextafter(
        h2_to_l2
        * expansion.analytic_component_tail_upper
        * math.sqrt(eigen_h2_square_sum)
        / derivative_gap,
        math.inf,
    )
    # A bounded scalar multiplier in the B-eigenbasis is not automatically
    # contractive in the Laplacian H2 graph norm.  Elliptic equivalence gives
    # this rigorous fallback.  A sharper spectral-multiplier certificate can
    # later replace it without changing the decomposition.
    spectral_h2_multiplier = math.nextafter(
        2.0 + 2.0 * semigroup.field_linf_upper / diffusion,
        math.inf,
    )
    output_remainder = math.nextafter(
        spectral_h2_multiplier * projected_output / derivative_gap,
        math.inf,
    )
    fast_decay_factor = math.nextafter(
        math.exp(-derivative_gap),
        math.inf,
    )
    double_remainder = math.nextafter(
        spectral_h2_multiplier
        * h4_to_h2
        * expansion.analytic_component_tail_upper
        * fast_decay_factor,
        math.inf,
    )
    derivative_prefactor = math.nextafter(
        leading_leading
        + leading_source_remainder
        + output_remainder
        + double_remainder,
        math.inf,
    )

    multiplier_prefactor = math.nextafter(
        2.0 * semigroup.semigroup_value_linf_prefactor_upper
        + 2.0 * semigroup.semigroup_gradient_linf_prefactor_upper
        + semigroup.semigroup_laplacian_linf_prefactor_upper,
        math.inf,
    )
    gap = semigroup.tail_gap_lower
    q = math.exp(-gap)
    geometric_derivative = math.nextafter(
        2.0 * q / (1.0 - q) ** 3,
        math.inf,
    )
    geometric_first = math.nextafter(
        q / (1.0 - q) ** 2,
        math.inf,
    )
    base_population_h2 = math.nextafter(
        multiplier_prefactor
        * semigroup.semigroup_h2_prefactor_upper
        * geometric_first
        / density,
        math.inf,
    )
    population_derivative = math.nextafter(
        (
            multiplier_prefactor
            * derivative_prefactor
            * geometric_derivative
            / density
            + abs(density_tangent) / density * base_population_h2
        ),
        math.inf,
    )

    first_remote = represented + 2
    laplacian = first_remote * (first_remote + 1)
    onsager = -chapter6_onsager_even_eigenvalue_closed_form(first_remote)
    ratio = math.nextafter(
        2.0 * density * onsager / laplacian**2,
        math.inf,
    )
    energy = math.nextafter(
        math.sqrt(ratio) * population_derivative,
        math.inf,
    )
    first_unretained = semigroup.source_maximum_degree + 2
    unretained_laplacian = first_unretained * (first_unretained + 1)
    unretained_onsager = -chapter6_onsager_even_eigenvalue_closed_form(
        first_unretained
    )
    unretained_ratio = math.nextafter(
        2.0
        * density
        * unretained_onsager
        / unretained_laplacian**2,
        math.inf,
    )
    unretained_energy = math.nextafter(
        math.sqrt(unretained_ratio) * population_derivative,
        math.inf,
    )
    enclosed = bool(energy < required)
    return Chapter5WLCPersistenceSemigroupDerivative(
        represented_maximum_degree=represented,
        first_remote_degree=first_remote,
        first_unretained_degree=first_unretained,
        precision_bits=precision,
        log_persistence_half_width=half_width,
        derivative_spectral_component_count=(
            expansion.spectral_component_count
        ),
        derivative_remainder_gap_lower=derivative_gap,
        leading_leading_h2_prefactor_upper=leading_leading,
        leading_source_remainder_h2_prefactor_upper=(
            leading_source_remainder
        ),
        projected_output_remainder_h2_prefactor_upper=projected_output,
        spectral_h2_multiplier_norm_upper=spectral_h2_multiplier,
        output_remainder_h2_prefactor_upper=output_remainder,
        double_remainder_h2_prefactor_upper=double_remainder,
        semigroup_derivative_h2_prefactor_upper=derivative_prefactor,
        semigroup_multiplier_h2_prefactor_upper=multiplier_prefactor,
        geometric_derivative_moment_upper=geometric_derivative,
        normalized_population_h2_derivative_upper=population_derivative,
        interaction_h2_ratio_upper=ratio,
        remote_energy_derivative_upper=energy,
        unretained_interaction_h2_ratio_upper=unretained_ratio,
        unretained_energy_derivative_upper=unretained_energy,
        required_remote_energy_derivative_upper=required,
        exact_leading_direction_enclosed=True,
        spectral_remainder_enclosed=True,
        center_parameter_derivative_transfer=enclosed,
        source_rectangle_transferred=False,
        continuum_branch_tube_certified=False,
        status=(
            "chapter5_wlc_center_persistence_derivative_enclosed"
            if enclosed
            else "chapter5_wlc_center_persistence_derivative_open"
        ),
    )


def certify_chapter5_wlc_affine_persistence_semigroup_derivative(
    *,
    affine_semigroup: (
        Chapter5WLCH4AffineSemigroupEnvelope
        | Chapter5WLCH4AffineSemigroupFieldTail
    ),
    field_log_persistence_tangent: object,
    lambda_log_persistence_tangent: float,
    molecular_density: float,
    nematic_density_log_persistence_tangent: float,
    density_remainder_radius: float,
    represented_maximum_degree: int,
    angular_excluded_scale: float,
    required_remote_energy_derivative_upper: float,
) -> Chapter5WLCAffinePersistenceSemigroupDerivative:
    """Enclose the remote derivative over an affine log-``l_p`` segment.

    For ``B=A-lambda`` the Duhamel formula and the uniform spectral gap give

    ``||d_s exp(nB)1||_H2 <= C_op ||B_s||_(H4->H2) C_4
                               n exp(-tau n)``.

    The left semigroup operator constant follows from elliptic equivalence;
    the right source constant is the interval H4 certificate.  This is a
    uniform affine-path tail transfer, not a nonlinear source rectangle.
    """

    if not isinstance(
        affine_semigroup,
        (
            Chapter5WLCH4AffineSemigroupEnvelope,
            Chapter5WLCH4AffineSemigroupFieldTail,
        ),
    ):
        raise TypeError("affine_semigroup must be a typed affine envelope")
    if not affine_semigroup.closed:
        raise ValueError("affine_semigroup must be closed")
    base_affine = (
        affine_semigroup.affine_semigroup
        if isinstance(affine_semigroup, Chapter5WLCH4AffineSemigroupFieldTail)
        else affine_semigroup
    )
    tangent = np.asarray(field_log_persistence_tangent, dtype=float)
    expected_modes = (
        base_affine.interval_semigroup.source_maximum_degree // 2
    )
    if (
        tangent.shape != (expected_modes,)
        or np.any(~np.isfinite(tangent))
    ):
        raise ValueError("field tangent must match the affine source modes")
    lambda_tangent = float(lambda_log_persistence_tangent)
    density_tangent = float(nematic_density_log_persistence_tangent)
    if not math.isfinite(lambda_tangent) or not math.isfinite(density_tangent):
        raise ValueError("parameter tangents must be finite")
    density = _positive(molecular_density, "molecular_density")
    density_remainder = float(density_remainder_radius)
    if not math.isfinite(density_remainder) or density_remainder < 0.0:
        raise ValueError("density_remainder_radius must be finite and nonnegative")
    represented = int(represented_maximum_degree)
    if represented < 20 or represented % 2:
        raise ValueError("represented_maximum_degree must be even and at least 20")
    angular_scale = _positive(angular_excluded_scale, "angular_excluded_scale")
    required = _positive(
        required_remote_energy_derivative_upper,
        "required_remote_energy_derivative_upper",
    )

    half_width = base_affine.log_persistence_half_width
    density_radius = math.nextafter(
        abs(density_tangent) * half_width + density_remainder,
        math.inf,
    )
    density_interval = (
        math.nextafter(density - density_radius, -math.inf),
        math.nextafter(density + density_radius, math.inf),
    )
    density_lower, density_upper = density_interval
    if density_lower <= 0.0:
        raise ValueError("density interval crosses zero")

    persistence_lower, persistence_upper = (
        base_affine.persistence_length_interval
    )
    diffusion_maximum = math.nextafter(
        1.0 / (2.0 * persistence_lower),
        math.inf,
    )
    diffusion_minimum = math.nextafter(
        1.0 / (2.0 * persistence_upper),
        -math.inf,
    )
    value_tangent, gradient_tangent, laplacian_tangent = (
        _field_derivative_bounds(tangent)
    )
    direction_h4_to_h2 = math.nextafter(
        diffusion_maximum
        + 2.0 * value_tangent
        + 2.0 * gradient_tangent
        + laplacian_tangent
        + abs(lambda_tangent),
        math.inf,
    )
    interval_source = base_affine.interval_semigroup
    field_linf_upper = (
        affine_semigroup.full_field_linf_upper
        if isinstance(affine_semigroup, Chapter5WLCH4AffineSemigroupFieldTail)
        else interval_source.field_linf_upper
    )
    h2_operator = math.nextafter(
        2.0 + 2.0 * field_linf_upper / diffusion_minimum,
        math.inf,
    )
    derivative_prefactor = math.nextafter(
        h2_operator
        * direction_h4_to_h2
        * affine_semigroup.uniform_semigroup_h4_prefactor_upper,
        math.inf,
    )
    multiplier_prefactor = math.nextafter(
        2.0 * interval_source.semigroup_value_linf_prefactor_upper
        + 2.0 * interval_source.semigroup_gradient_linf_prefactor_upper
        + interval_source.semigroup_laplacian_linf_prefactor_upper,
        math.inf,
    )
    gap = affine_semigroup.uniform_tail_gap_lower
    q = math.nextafter(math.exp(-gap), math.inf)
    geometric_derivative = math.nextafter(
        2.0 * q / (1.0 - q) ** 3,
        math.inf,
    )
    geometric_first = math.nextafter(
        q / (1.0 - q) ** 2,
        math.inf,
    )
    base_population_h2 = math.nextafter(
        multiplier_prefactor
        * affine_semigroup.uniform_semigroup_h2_prefactor_upper
        * geometric_first
        / density_lower,
        math.inf,
    )
    population_derivative = math.nextafter(
        multiplier_prefactor
        * derivative_prefactor
        * geometric_derivative
        / density_lower
        + abs(density_tangent) / density_lower * base_population_h2,
        math.inf,
    )

    first_remote = represented + 2
    laplacian = first_remote * (first_remote + 1)
    onsager = -chapter6_onsager_even_eigenvalue_closed_form(first_remote)
    interaction_ratio = math.nextafter(
        2.0
        * angular_scale
        * density_upper
        * onsager
        / laplacian**2,
        math.inf,
    )
    remote_energy = math.nextafter(
        math.sqrt(interaction_ratio) * population_derivative,
        math.inf,
    )
    enclosed = bool(remote_energy < required)
    return Chapter5WLCAffinePersistenceSemigroupDerivative(
        represented_maximum_degree=represented,
        first_remote_degree=first_remote,
        log_persistence_half_width=half_width,
        molecular_density_interval=density_interval,
        uniform_tail_gap_lower=gap,
        uniform_h2_semigroup_operator_norm_upper=h2_operator,
        uniform_direction_h4_to_h2_norm_upper=direction_h4_to_h2,
        uniform_semigroup_derivative_h2_prefactor_upper=derivative_prefactor,
        uniform_semigroup_multiplier_h2_prefactor_upper=multiplier_prefactor,
        uniform_geometric_derivative_moment_upper=geometric_derivative,
        uniform_normalized_population_h2_derivative_upper=(
            population_derivative
        ),
        uniform_interaction_h2_ratio_upper=interaction_ratio,
        uniform_remote_energy_derivative_upper=remote_energy,
        required_remote_energy_derivative_upper=required,
        affine_remote_derivative_transferred=enclosed,
        source_rectangle_transferred=False,
        continuum_branch_tube_certified=False,
        status=(
            "chapter5_wlc_affine_remote_derivative_enclosed"
            if enclosed
            else "chapter5_wlc_affine_remote_derivative_open"
        ),
    )
