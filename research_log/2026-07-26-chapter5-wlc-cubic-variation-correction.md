# Chapter 5 WLC: cubic correction to the retained-low variation theorem

## Question

The preconditioned continuum-source reduction requires a uniform bound on the
change of the retained-low Hessian over the physical energy ball

```text
||h|| <= R,
R = 0.00207509192075417.
```

The earlier target ledger divided the trial Hessian-variation allowance

```text
B = 0.09649177431506893
```

by `R`, producing the historical scalar `B/R ~= 46.5`.  That reduction would
be valid only if the cubic response at the expansion center vanished.

## Correct Taylor formula

At the ordered nematic source, the fixed-mass reduced free energy is not even
under perturbations about that source.  Its cubic derivative is therefore not
forced to vanish.  Along a unit direction `u` and `h=R u`,

```text
D2 F(h) - D2 F(0)
  = D3 F(0)[h] + integral_0^1 (1-t) D4 F(t h)[h,h] dt.
```

Consequently the Frobenius tensor bounds

```text
C3 >= ||D3 F(0)||_F,
C4 >= sup_(||h||<=R) ||D4 F(h)||_F
```

give the valid operator-norm enclosure

```text
||D2 F(h)-D2 F(0)||
  <= R C3 + (R^2/2) C4.                         (1)
```

The Frobenius norms dominate the multilinear operator norms needed in (1).
The code now applies directed rounding to both charges and fails closed unless
the center cubic and uniform fourth inputs are independently certified.

## Exact all-length L400 cubic tensor

The retained coordinates are the interaction-energy-normalized
`P2,P4,P6,P8` directions.  A symmetric cubic in four variables has 20
independent coefficients.  The new durable runner evaluates an exact
interpolation frame and reconstructs the full tensor rather than taking a
sampled maximum.

All 20 fixed-mass jets were evaluated at the authoritative `L=400`,
`l_p=10` source with:

```text
aggregate lengths                 = exact infinite resolvent
angular generator                 = authoritative L400 source
Arb precision                     = 128 bits
warnings                          = errors
completed directions              = 20/20
every direction jet closed        = true
center cubic Frobenius upper       = 2.15062450208
center cubic tensor certified      = true
```

A direct scalar `P2` diagnostic illustrates why the correction matters:

```text
D2 = 0.4552200671958966
D3 = 0.7715281369351024
D4 = 1.652377407631958
```

The nonzero `D3` is a property of expansion about an ordered source, not a
numerical warning or a length-cutoff artifact.

## Corrected fourth-tensor budget

Substituting the certified cubic tensor into (1) leaves the following maximum
uniform fourth-tensor bound:

```text
C4 < 2 (B - R C3) / R^2
   = 42744.492477038526.
```

For example, a finite projected central box returned the diagnostic value

```text
C4_projected = 28242.8001776,
R C3                         = 0.00446274352884,
(R^2/2) C4_projected         = 0.0608068402831,
total projected variation   = 0.0652695838119,
remaining projected margin  = 0.0312221905032.
```

This showed that the corrected finite-ball target was numerically plausible.
A later marked-shell calculation has now enclosed the degree-100 to
degree-400 response difference along the L100 multiplier path, with
conditional lifted fourth bound `38765.8676187` and conditional
Hessian-variation margin `0.00856599220997`.  The full L400 multiplier root
and a direct fixed-mass tensor majorant also close, but the sign-erasing
fourth bound `4.52238382716e12` is much too large for the Taylor budget.  A
subsequent marked signed-difference calculation bounds only
`lambda_400-lambda_100` and the exterior paths by `3.18765107869e-9`, so the
central finite-L400 cell does close with positive margin.  Both the
positive-majorant no-go and the signed completion are recorded in
`2026-07-26-chapter5-wlc-l100-l400-projection-cell.md`.  The complete physical
ball and angular continuum remain open.

## Projection-bridge audit

A three-shell marked-departure comparison was tested as a possible rigorous
bridge from the finite `L=60` projection to the authoritative angular source:

```text
low       = degrees 0..60
buffer    = degrees 62..120
tail      = degrees >=122.
```

The base comparison matrix retained strong diffusion, with largest eigenvalue
near `-0.1492`, but entrywise absolute path bounds destroyed the signed and
correlated cancellations.  They produced departure Frobenius bounds of order

```text
1.10e8  using the cell multiplier envelope,
1.21e8  using direction-specific center multiplier coefficients.
```

Both exceed the corrected `42744.49` allowance by several orders of
magnitude.  This is a reproducible no-go for that coarse positive comparison,
not evidence of a physical instability.

The next valid route must retain more structure, for example a higher finite
projection with a signed Schur/Feshbach remainder or a nested-projection
interval theorem.  Merely quoting the `L=60` box or the coarse departure
majorant cannot close the continuum source.

## Claim boundary

Established:

- the old standalone `R sup ||D4 F||` variation statement is incomplete at
  the ordered source;
- the correct center-cubic plus fourth-remainder formula (1);
- a rigorous exact-in-length, finite-angular L400 center cubic tensor with
  Frobenius upper bound `2.15062450208`;
- the corrected conditional uniform-fourth allowance `42744.492477...`;
- a fail-closed no-go for the tested coarse three-shell absolute departure
  bridge.

Not established:

```text
uniform fourth tensor on the physical low ball = false
finite L400 retained-low variation certificate = false
continuum stationary source                    = false
continuum angular coercivity                    = false
```

## Reproduction

```bash
PYTHONPATH=src PYTHONWARNINGS=error \
  python scripts/run_chapter5_wlc_cubic_directions_l400.py

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src PYTHONWARNINGS=error \
  python -m pytest -q \
    tests/test_chapter5_wlc_cubic_runner.py \
    tests/test_chapter5_wlc_arb_low_ball.py \
    tests/test_chapter6_wlc_arb_fixed_mass_p2.py
```
