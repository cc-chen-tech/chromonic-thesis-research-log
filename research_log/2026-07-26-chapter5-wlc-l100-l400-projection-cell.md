# Chapter 5 WLC: central finite-L400 fixed-mass cell

## Result

For the central retained-low coordinate box

```text
P2,P4,P6,P8 in [-R/3,R/3],
R = 0.00207509192075417,
```

the aggregate-length sum, all paths that visit degrees 102 through 400, and
the difference between the degree-100 and degree-400 mass multipliers are
enclosed.  The resulting finite-L400 fixed-mass fourth tensor remains inside
the corrected Taylor allowance.  Thus this one central nonzero-volume cell
is certified.  It is still only a strict subset of the physical four-ball
and is not an angular-continuum certificate.

## Projected box

The box response is evaluated in the degree-100 projection.  Its interval
mass multiplier, all 35 normalized fourth-direction jets, and exact
all-length aggregate resolvent close under `PYTHONWARNINGS=error`:

```text
projected maximum degree              = 100
coordinate width per axis             = 2 R / 3
lambda residual domain radius         = 0.006
projected spectral gap lower          = 0.15048794410694938
projected fourth Frobenius upper       = 38765.8676186737
```

The large fourth bound is an interval-box upper bound, not the small
source-center tensor.  It remains below the corrected fourth-tensor allowance.

For comparison, the same box at degree 120 also closes its multiplier and
direction jets but returns the wider interval value `45595.7640278`, above
the allowance.  Increasing matrix dimension without controlling interval
dependency is therefore not a monotone proof strategy.

## Marked shell projection theorem

To lift the degree-100 result to the stored degree-400 source, the angular
space is partitioned into

```text
0..20, 22..40, 42..60, 62..80, 82..100, 102..400.
```

The comparison semigroup retains each of the first five shells.  A doubled
state marks the first visit to the last shell.  For every one of the 35
quartic interpolation directions, a fourth-order block-Toeplitz exponential
and the exact aggregate resolvent sum all paths that visit degrees above 100.
The multiplier derivative tensors are taken from the complete L100 box
reconstruction, so the marked response bound is uniform over the displayed
coordinate box along `lambda_100(h)`, rather than a center-only calculation.

All binary64 source blocks are enclosed by Arb.  Diagonal shell bounds use
the Arb spectral enclosure; off-diagonal and parameter-displacement blocks
use Arb Frobenius bounds.  The resulting positive comparison remains
contractive:

```text
comparison spectral upper                 = -0.34545057846174954
maximum directional projection error      = 6.10360769149691e-15
projection-error fourth Frobenius upper    = 7.495091799310259e-14
every block norm enclosed                  = true
every marked directional jet enclosed      = true
common-path L100-to-L400 response enclosed = true
```

This resolves the failure of the earlier coarse three-block departure
majorant for the same-multiplier-path problem.  The old bound put all degrees
through 60 into one endpoint block and lost the angular propagation distance.
Retaining the intermediate shells restores the strong WLC diffusion before
taking absolute block norms.

## Fixed-mass multiplier audit

The marked calculation compares

```text
A_400(h, lambda_100(h)) - A_100(h, lambda_100(h)).
```

The fixed-mass reduced free energies instead use

```text
F_400(h) = A_400(h, lambda_400(h)) + rho lambda_400(h),
F_100(h) = A_100(h, lambda_100(h)) + rho lambda_100(h).
```

Therefore the small marked response does not by itself bound
`D4 F_400-D4 F_100`.

The checker also performs a deliberately coarse independent calculation.  It bounds
the exterior mass residual and susceptibility, encloses the L400 multiplier
root inside the projected Newton domain, and recursively majorizes all four
multiplier Taylor coefficients.  Substituting those positive coefficient
bounds into the full six-shell comparison gives a direct fixed-mass L400
fourth-response enclosure.  This part closes:

```text
common_multiplier_path_projection_enclosed = true
full_multiplier_root_enclosed               = true
every_full_multiplier_majorant_enclosed     = true
full_l400_fixed_mass_tensor_enclosed         = true
```

The direct bound deliberately discards every sign cancellation.  The
authoritative run gives

```text
exterior mass residual upper             = 2.06690155801e-20
exterior susceptibility upper            = 1.80656814692e-19
full susceptibility lower                = 9.79288620129
lambda0 correction upper                 = 2.11061531353e-21
lambda0 Newton-domain margin lower       = 0.000307717433316
full positive-majorant fourth upper       = 4.52238382716e12
```

The last number is far above the corrected admissible fourth bound
`42744.4924770`.  Consequently:

```text
total Hessian variation upper    = 9057664.61864
remaining variation margin lower = -9057664.52215
fourth_response_budget_positive = false
finite_l400_cell_certified       = false
```

This is a rigorous no-go for this *positive-majorant proof route*.  It is not
a negative physical mode and is not evidence that the finite L400 Hessian is
unstable.

## Signed multiplier-difference bridge

The useful calculation retains the signed L100 response and majorizes only
terms containing at least one coefficient of

```text
delta lambda(h) = lambda_400(h) - lambda_100(h).
```

For each quartic interpolation direction, a doubled finite-shell system has
an unmarked copy following the L100 multiplier path and a marked copy
following the perturbed path.  The transition inserts the first
`delta lambda` coefficient.  Consequently the marked endpoint sums the
positive comparison of terms containing at least one multiplier difference;
it does not re-majorize the already enclosed L100 tensor.

The zeroth multiplier correction follows from the exterior mass residual and
the susceptibility lower bound over the complete projected multiplier
domain.  Orders one through four are then enclosed recursively: at order
`k`, all lower correction coefficients are inserted, the known order-`k`
mass residual is bounded, and division by the same positive full
susceptibility lower bound encloses the next coefficient.

The authoritative result is

```text
maximum directional signed correction upper = 3.23261558849e-10
signed correction Frobenius upper            = 3.18765107869e-09
full L400 fourth Frobenius upper              = 38765.8676187
fixed_mass_projection_error_certified         = true
every_signed_multiplier_correction_enclosed   = true
```

The sign-erasing `4.52238382716e12` bound remains a valid no-go diagnostic,
but it is superseded for the cell certificate by the small signed
correction.

## Corrected Hessian charge

The certified center cubic tensor

```text
C3 = 2.15062450208
```

and the lifted fourth bound gives

```text
R C3 + (R^2/2) C4              = 0.0879257821051
declared low-variation budget  = 0.0964917743151
remaining margin lower         = 0.00856599220997.
```

leaves positive Hessian-variation margin after the signed correction:

```text
total Hessian variation upper    = 0.0879257821051
remaining variation margin lower = 0.00856599220996
fourth_response_budget_positive  = true
finite_l400_cell_certified        = true
```

## Claim boundary

Established:

- one central nonzero-radius four-dimensional box at the authoritative finite
  L400 source;
- exact aggregate-length summation in the projected response and marked
  common-path projection response;
- a rigorous degree-100 to degree-400 fourth-tensor bound along the L100
  multiplier path;
- an enclosed L400 multiplier root and a direct all-positive fixed-mass fourth
  tensor majorant;
- an enclosed signed L100-to-L400 multiplier correction through order four;
- a positive corrected Hessian-variation margin for this finite L400 cell.

Not established:

```text
complete physical P2468 ball covered = false
degrees above L400 source enclosed   = false
continuum stationary source          = false
continuum angular coercivity          = false
```

The central box is a strict subset of the physical four-ball; boundary cells
still require adaptive coverage.  The L400 source itself remains the
authoritative finite source, and this record does not replace the separate
stationary-source angular-tail gate.

## Reproduction

```bash
PYTHONPATH=src PYTHONWARNINGS=error .venv/bin/python \
  scripts/check_chapter5_wlc_arb_l100_projection_cell.py --mode full

PYTHONPATH=src PYTHONWARNINGS=error PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  .venv/bin/python -m pytest -q \
    tests/test_check_chapter5_wlc_arb_l100_projection_cell.py \
    tests/test_chapter5_wlc_arb_low_ball.py \
    tests/test_chapter6_wlc_projection_exterior.py
```
