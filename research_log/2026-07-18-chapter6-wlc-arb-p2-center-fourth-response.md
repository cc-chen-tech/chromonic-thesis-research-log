# Chapter 6 Arb P2 center fourth response

## Identity

Let

```text
A(t) = z sum_(n>=1) Q_n(t)
M(t) = z sum_(n>=1) n Q_n(t) = rho
Psi(t) = A(t) + rho lambda(t).
```

The fixed-mass interaction-whitened response is the second derivative of the
Legendre-transformed potential `Psi/rho`.  Along the whitened P2 coordinate,
the center fourth response is therefore

```text
Psi''''(0)/rho = 4! [A_4 + rho lambda_4] / rho.
```

The same coefficient-block recurrence used for the mass constraint now sums
`A_k^200=z sum_(n<=200) P_k^(n)[0,0]`.  Its `n>200` remainder uses the exact
geometric moments one order below the corresponding mass tail.  All terms,
including the fixed-mass multiplier coefficient, remain Arb balls.

## Result

At the authoritative L60 source and 128-bit precision,

```text
normalized P2 fourth response
  = [0.6857599002185732, 0.6857600921771116]

polarized fourth upper bound
  = (4^4/4!) 0.6857600921771116
  = 7.314774316555857

working energy radius
  = 0.012319963762320953

P2 center charge
  = 0.09011775450952417

available finite outward allowance
  = 28.3361150295

remaining allowance
  = 28.245997274990476.
```

The center P2 fourth derivative is therefore much smaller than the available
budget even after applying the conservative real polarization constant.

## Claim boundary

Established:

```text
p2_fixed_mass_multiplier_jet_enclosed=1
p2_center_fourth_response_enclosed=1
p2_outward_budget_positive=1
```

Not established:

```text
source_specific_p2_certified=0
finite_length_interval_certified=0
finite_angular_interval_certified=0
finite_low_tensor_certified=0
finite_low_block_certified=0
low_projection_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

This is a center derivative.  The mean-value bound needed by the outward ball
requires a supremum of the fourth response for every point on the P2 segment,
not only its value at zero.  The positive numerical margin does not replace
that supremum.  It shows that interval continuation across the P2 segment has
roughly two orders of magnitude of room before it threatens the current
outward budget.

## Next step

Construct an interval implicit-function tube for `lambda(t)` on
`|t|<=0.012319963762320953`, subdivide only if the interval Newton image no
longer contracts, and evaluate the fourth block jet on every subinterval.  The
maximum interval upper endpoint can then replace the center diagnostic and
promote the source-specific P2 segment flag.
