# Chapter 6 WLC Susceptibility-Normalized Stability

## Question

The raw full-sphere field Hessian remained nonnegative through harmonic degree
12, but its smallest physical curvature decreased from `0.1959` at degree 4
to `0.01316` at degree 12. That trend by itself did not distinguish a genuine
high-harmonic instability from the shrinking response of a semiflexible chain
to a rapidly oscillating orientational field.

This calculation changes to the response norm before extending the cutoff.
It addresses one precise Chapter 6 question: whether the observed terminal
`|m|=L` softening is a physical loss of local stability.

## Response-weighted operator

Let `h` be the nonconstant real-spherical-harmonic field, `m(h)` the segment
harmonics after scalar activity elimination, and `H` the existing symmetric
reduced Hessian. Define

```text
A = dm/dh,
S = -sym(A).
```

The field convention makes `S` positive for a stable WLC response. Physical
curvature is measured by the generalized problem

```text
H v = kappa S v,
K = S^(-1/2) H S^(-1/2).
```

The two analytic rotational tangents `T` are mapped to `S^(1/2) T` and removed
from `K` by an explicit orthogonal quotient. No eigenvalues are removed by
their sorted positions. An adversarial test inserts a negative direction
orthogonal to both rotation tangents and verifies that the procedure retains
and reports it.

## Terminal identity

The signed terminal sectors `m=+/-L` contain one coordinate each. Centered
activity-eliminated perturbations therefore give

```text
a_L = d m_LL / d h_LL,
b_L = d R_LL / d h_LL,
H_L = -M_N a_L b_L,
kappa_L = H_L / (-a_L) = M_N b_L.
```

The directional calculation is independently calibrated against the complete
dense response, residual Jacobian, and Hessian at degrees 4, 8, and 12.

## Production refinement

Parameters are `beta=1`, stacking energy `0.3`, excluded-volume scale `0.7`,
persistence length `10`, and Maier-Saupe strength `0.4`. Degrees 16 and 20 use
full-sphere quadratures `(40,128)` and `(48,160)`, respectively. Each axial
field is continued from the preceding cutoff by zero-padding its new modes.

| L | M_I | M_N | S2 | tail delta | min eig(S) | min physical kappa | a_L | H_L | kappa_L/M_N | L^2 H_L | -L^2 a_L |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1.669254488 | 2.261043689 | 0.645403362 | 0.322218389 | 0.086918293 | 1.333133781 | -0.086918293 | 0.195862500 | 0.996623567 | 3.133800000 | 1.390692682 |
| 8 | 1.625908776 | 2.727351577 | 0.768367170 | 0.405889373 | 0.009932162 | 1.865739747 | -0.009932162 | 0.027086774 | 0.999936372 | 1.733553533 | 0.635658365 |
| 12 | 1.625463142 | 2.745984325 | 0.771270703 | 0.407988042 | 0.004792998 | 1.875750297 | -0.004792998 | 0.013161372 | 0.999990436 | 1.895237585 | 0.690191745 |
| 16 | 1.625462288 | 2.746041505 | 0.771279283 | 0.407994250 | n/a | n/a | -0.002802789 | 0.007696557 | 0.999997582 | 1.970318640 | 0.717514065 |
| 20 | 1.625462286 | 2.746041583 | 0.771279295 | 0.407994259 | n/a | n/a | -0.001820586 | 0.004999401 | 0.999999183 | 1.999760297 | 0.728234395 |

The terminal values at both centered finite-difference steps are:

| L | a_L (2e-4) | a_L (1e-4) | H_L (2e-4) | H_L (1e-4) | kappa_L/M_N (2e-4) | kappa_L/M_N (1e-4) |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | -0.0869182942 | -0.0869182926 | 0.1958625035 | 0.1958625000 | 0.9966235673 | 0.9966235674 |
| 8 | -0.0099321620 | -0.0099321620 | 0.0270867742 | 0.0270867740 | 0.9999363716 | 0.9999363716 |
| 12 | -0.0047929983 | -0.0047929982 | 0.0131613722 | 0.0131613721 | 0.9999904356 | 0.9999904356 |
| 16 | -0.0028027893 | -0.0028027893 | 0.0076965572 | 0.0076965572 | 0.9999975824 | 0.9999975824 |
| 20 | -0.0018205860 | -0.0018205860 | 0.0049994008 | 0.0049994007 | 0.9999991834 | 0.9999991834 |

All five coexistence sources close their phase, pressure, multiplier, tail,
signed-pair, and centered-step gates. The largest signed-terminal pair errors
are below `3e-13`; the largest reported terminal step difference is below
`4e-9`; and the directional-vs-dense discrepancy is zero to the printed
precision at degrees 4, 8, and 12. At every complete-spectrum cutoff the
antisymmetric susceptibility defect decreases when the centered step is
halved, and both signed terminal branches individually satisfy `a_L<0` and
`H_L>0` at every cutoff.

## Established by finite-modal computation

1. `S` is positive definite at degrees 4, 8, and 12.
2. After quotienting the two rotational tangents in the susceptibility metric,
   every retained generalized curvature is positive at degrees 4, 8, and 12.
3. The terminal directional method reproduces the complete dense calculation
   at every cutoff where both are evaluated.
4. The annealed tails are normalizable and the nematic tail advantage remains
   positive through degree 20.
5. The original raw field-coordinate stability certificate remains intact;
   the generalized certificate is an additional norm-aware classification.

## Numerically supported terminal asymptotics

Across degrees 8 through 20,

```text
-a_L ~ L^(-2),
H_L  ~ L^(-2),
kappa_L / M_N -> 1.
```

The bounded positive windows for `-L^2 a_L` and `L^2 H_L`, together with the
ratio `kappa_L/M_N=0.999999183` at degree 20, support the mechanism

```text
raw gap closure = compact WLC response,
not a terminal response-normalized instability.
```

This is a numerical asymptotic statement over the tested cutoff window. It is
not promoted to a theorem about every full-sphere mode.

The checker requires the degree-20 ratio to lie within `1e-3` of one in
addition to requiring it not to move farther from one than the degree-4 value.

## Not established

- No uniform coercivity theorem is proved for the infinite-dimensional
  full-sphere operator.
- Degrees 16 and 20 certify only the signed terminal sectors, not their complete
  generalized spectra.
- The calculation does not exclude disconnected biaxial, spatially modulated,
  finite-diameter, or solvent-coupled phases.
- The parameter set is a theoretical WLC-Onsager-Maier-Saupe benchmark, not a
  material-specific chromonic fit.

## Reproduction

```bash
python -m pytest -q \
  tests/test_chapter6_spherical_wlc_generalized_stability.py \
  tests/test_chapter6_spherical_wlc_axisymmetric_stability.py
PYTHONPATH=src python \
  scripts/check_chapter6_spherical_wlc_generalized_stability.py --mode full
```

The authoritative checker ends with:

```text
terminal_scaled_window_bounded=true
terminal_density_ratio_approaches_one=true
terminal_density_ratio_endpoint_close=true
continuum_full_sphere_coercivity=OPEN/NOT PROVED
check=passed: generalized spectra and terminal continuation closed
```
