# Chapter 5 persistence/source product rectangle at `l_p=10`

## Scope

This record concerns the continuous-angle, axisymmetric, annealed-length
WLC--Onsager nematic stationary source near the certified `l_p=10`
coexistence root.  The tested log-persistence half-width is `1e-5`, with a
nematic-density half-width of `5e-6`.  No thermodynamic common-tangent or
continuous coexistence branch tube is promoted here.

## Uniform response evidence that closes

The structured persistence diagonal, density interval, S24 source rectangle,
and projection-exterior tail are now evaluated on one common product box.
The following directed interval upper bounds were reconstructed in the pinned
Python 3.9/NumPy 2.0.2/python-flint runtime:

- low linear response: `0.5761143375689813 < 1`;
- complete `P10+` high response: `0.04012192957551959 < 0.1`;
- low cubic response: `28.39489097143602`;
- low quartic response: `925.8972360258867`;
- one-high cubic response: `24.95338252954635`;
- one-high quartic response: `2666.2820525947805`;
- two-high quartic response: `1098.3803974702403`.

The tensor values are enclosures, not separate smallness theorems.  Their
combined size must be tested by the two-block radii theorem.  The source
completion interface therefore now distinguishes the proposed root radii
from the larger variation radii that also cover motion of the affine source
predictor.

## Fixed high-field-tail obstruction

The L400 numerical source has fixed coefficients above P20.  Passing all 200
coefficients directly to the finite-band H4 Ritz theorem is not feasible: its
validated construction requires the Ritz degree to be at least the source
degree and the exact generator degree to be at least five times that degree.

A first Duhamel/Gronwall diagnostic split the field into a P20 affine base and
a fixed P22+ tail.  This does **not** certify transfer.  The available H2/H4
semigroup prefactors are source-specific bounds for `exp(tB)1`, not operator
norms on the full Sobolev spaces, and hence cannot multiply a general
perturbation in a Gronwall argument.  The typed diagnostic consequently keeps

```text
operator_semigroup_bound_available=false
fixed_high_field_tail_transferred=false
source_rectangle_transferred=false
continuum_branch_tube_certified=false
```

For orientation only, the P20 affine diagnostic gave a base tail gap
`0.35310845277676856`; the orthonormal P22+ field tail has a nonzero H4 graph
norm, and the naive source-specific H4 charge is far too large.  This is a
rigorous fail-closed boundary, not evidence that the physical stationary
source or coexistence branch ceases to exist.

## Next mathematical requirement

The remaining source-rectangle step needs one of the following independent
inputs:

1. an H2/H4 **operator** semigroup bound uniform on the affine persistence
   interval, followed by a valid bounded-perturbation theorem for the fixed
   P22+ field tail; or
2. a heat-semigroup smoothing estimate that treats the diffusion derivative
   and the high-frequency multiplication tail without charging the global
   source-specific H4 prefactor.

Only after that input closes may the affine remote derivative be combined
with the already enclosed low/high responses and nonlinear tensors to set
`source_rectangle_transferred=true`.  Thermodynamic value/derivative transfer
and the joint common-tangent Krawczyk step remain later gates.
