# Chapter 5 continuous-angle coexistence root design

## Goal

Prove one isotropic--nematic coexistence pair for the baseline

```text
beta = 1, J = 0, d = 1, U = 0, l_p = 10
```

with the nematic endpoint represented by the continuous angular WLC problem.
The first theorem is local: existence and uniqueness in one explicitly
declared neighborhood of the recorded P20 coexistence root.  It is not a
global uniqueness or continuum-coercivity theorem.

## Existing certified components

1. The P20 exact-in-length finite-modal residual has 13 unknowns:
   `rho_I`, `rho_N`, ten nematic field coefficients, and `lambda_N`.
   Its equations are ten nematic stationarity equations, the nematic mass
   equation, equality of physical multiplier, and equality of pressure.
   Arb encloses the residual and full Jacobian; Krawczyk proves one unique
   root in the recorded radius-`1e-6` box.
2. S24 proves that, at its recorded baseline nematic density, a continuous
   angular axisymmetric stationary source lies in a low/high energy rectangle
   around the degree-400 center.
3. The parent lever rule is an exact affine equation.  Once the endpoint root
   exists and `rho_N-rho_I>0`, its Jacobian in phase fraction is nonzero and
   the parent equation is a block-triangular downstream solve.

These statements are individually useful but do not yet prove a continuous
angular coexistence root.

## Missing transfers

Two new enclosures are necessary.

### Density-parameterized nematic source tube

S24 is a stationary-source theorem at one fixed `rho_N`.  The coexistence
root varies `rho_N`, so the source theorem must be extended over a nonzero
density interval and must enclose the corresponding multiplier and field
response.  A point certificate cannot be relabeled as this tube.

### Thermodynamic endpoint transfer

The continuous source tube must provide outward intervals for the changes in

```text
mu_N, Pi_N
```

relative to the P20 finite-modal residual.  Those intervals must be inserted
into the same coexistence residual and Jacobian used by Krawczyk.  Center
agreement or a truncation trend is not an error bound.

## First minimal closure: compatibility ledger

The first implementation creates one fail-closed bridge object.  It consumes
the actual P20 local-root certificate and the actual S24 source evidence and
checks:

- identical baseline model parameters;
- the S24 density lies strictly inside the P20 `rho_N` root interval;
- the S24 multiplier lies strictly inside the P20 `lambda_N` root interval;
- the finite root is unique and both length tails are normalizable;
- S24 is a genuine continuous stationary-source enclosure;
- the endpoint density gap has a positive lower bound;
- the exact parent lever reduction therefore has a nonzero phase-fraction
  Jacobian.

This object may report `interface_compatible=true`.  It must continue to
report

```text
density_parameterized_source_tube=false
thermodynamic_transfer=false
joint_interval_newton=false
continuous_coexistence_root=false
continuum_coercivity=false
```

until independently typed evidence for each missing transfer is supplied.

## Planned root certificate

Let `x` denote the P20 endpoint/source variables and let `R_20(x)` be the
finite-modal residual.  The continuous residual is represented as

```text
R_cont(x) = R_20(x) + E_tail(x),
```

where `E_tail` contains the continuous-source, chemical-potential, and
pressure transfers.  On a box `X`, the final certificate requires:

1. an interval enclosure of `E_tail(X)`;
2. an interval enclosure of `D E_tail(X)`;
3. positive isotropic and nematic aggregate-length tail gaps;
4. a Krawczyk image for `R_cont` strictly inside `X`.

The parent phase fraction is then added as one affine row.  Its derivative is
`rho_N-rho_I`, so it preserves local uniqueness whenever the endpoint density
gap is positive.

## Claim boundary

The compatibility ledger is an auditable interface result, not the final
coexistence theorem.  Continuous full-sphere stability, the infinite angular
response tail, and the exact Goldstone quotient remain separate.  In
particular, `continuum_coercivity` remains false throughout this work unless
those later gates are independently closed.
