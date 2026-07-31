# Chapter 6 fixed-mass P242+ exterior transport

## Question

The componentwise Schur package proved that scalar positive-semidefinite data
cannot determine the signs of the four low corrections. It also derived the
sharp necessary cross-magnitude ceiling

```text
b_max = 0.0211110079512079
```

and showed that the conditional principal channel reaches

```text
0.0185399661727937
```

at the `L120/P242` separation. That result did not include the fixed-mass
envelope multiplier or the transverse all-chain-length response.

This package asks whether the complete fixed-mass cross response from the
`P2468` low sector into the strictly exterior `P242+` sector satisfies the
same sharp magnitude target.

## Fixed-mass identity

Write the constrained free energy as

```text
F(v) = A(v, lambda(v)) + rho lambda(v),
```

where the molecular-mass constraint is `A_lambda=-rho`. Differentiating first
in a high direction `h` gives `F_h=A_h`, and one subsequent low derivative
gives

```text
F_hv = A_hv + A_hlambda lambda_v.
```

No high-direction multiplier derivative appears.

For the one-step annealed transfer and aggregate resolvent

```text
B = exp(G-lambda I),
R = (I-B)^(-1),
```

the one-high all-length response is

```text
R (D_h B) R.
```

The order-one Arb jet differentiates this expression along the already
constrained low path. Thus every chain length is summed before absolute values
are taken.

## Multiplier Lipschitz lemma

For a self-adjoint direction `V`,

```text
G-t||V||I <= G+tV <= G+t||V||I.
```

Molecular mass is monotone in the scalar shift. Therefore the unique
mass-matching multiplier obeys

```text
|lambda(t)-lambda(0)| <= |t| ||V||,
|D lambda[V]| <= ||V||.
```

For a unit low direction, the constrained generator derivative
`V-lambda_v I` consequently has diagonal shell norm at most `2` and
off-diagonal shell norm at most `1`.

## Three-shell comparison

Split the axisymmetric even-Legendre space into

```text
L: P0,...,P60
B: P62,...,P120
T: P122 and higher.
```

The low direction lies in `P2468`, so the Legendre triangle rule gives no
direct `L-T` block. The fixed-mass common-direction majorant is

```text
C = [[2,1,0],
     [1,2,1],
     [0,1,2]].
```

For every exterior direction of degree at least `242`, normalized in
multiplication-operator norm,

```text
P_L V_h P_L = 0,
P_L V_h P_B = 0,
P_B V_h P_B = 0.
```

The uniform high-direction majorant is therefore

```text
H = [[0,0,1],
     [0,0,1],
     [1,1,1]].
```

This is the same operator-norm convention used by the frozen
`L120/P242` principal-channel bound. It does not treat an unembedded
coefficient-space norm as an operator norm.

The base comparison matrix contains:

1. Arb spectral uppers for the shifted source on `L` and `B`;
2. the exact diffusion upper on the infinite `T` shell;
3. Arb Frobenius bounds on the source `L-B` and `B-T` blocks;
4. the structured stationary-source angular tail through `P240` plus its
   analytic remainder;
5. the radius-`0.0045` low-mode operator ball, mapped by the certified
   interaction embedding and the multiplier Lipschitz lemma.

The resulting operator-ball radius is

```text
0.00913152036567405.
```

The comparison spectral upper is

```text
-0.225069497822735,
```

so its transfer and all aggregate resolvents decay.

## Authoritative result

At 128-bit Arb precision, the full checker returns

```text
authoritative_source_evaluated=1
operator_ball_radius=0.00913152036567405
base_comparison_spectral_upper=-0.225069497822735
fixed_mass_cross_upper=0.00708784626637902
maximum_cross_response=0.0211110079512079
target_margin=0.0140231616848289
conditional_stationary_source_angular_tail_enclosed=1
p242_plus_selection_zeros_certified=1
fixed_mass_p242_plus_cross_certified=1
fixed_mass_tensor_certified=0
componentwise_correction_localized=0
continuum_source=0
continuum_coercivity=0
full_sphere=0
```

An independent refinement that moves the explicit stationary-source tail from
`P240` to `P360` reduces the cross upper from

```text
0.00708784626637902
```

to

```text
0.00577863472298910.
```

The refinement is a sensitivity check and is not needed by the authoritative
certificate.

## Claim boundary

Closed:

```text
fixed-mass envelope identity                   = 1
fixed-mass multiplier one-Lipschitz            = 1
P2468 three-shell bandwidth                    = 1
P242+ exterior selection zeros                 = 1
structured stationary-source angular tail     = 1
all-chain-length block resolvent               = 1
fixed-mass P242+ cross below sharp target      = 1
```

Open:

```text
full fixed-mass P10-P240 tensor                = 0
componentwise correction localization          = 0
localized transport                            = 0
finite angular transport                       = 0
uniform L200 low block                         = 0
nonzero P10 base                               = 0
nonzero P12+ base                              = 0
solved continuum source                        = 0
continuum coercivity                            = 0
full-sphere orientation                         = 0
coexistence or phase selection                  = 0
```

The correct theorem statement is:

> On the certified radius-`0.0045` low-mode operator neighborhood, every
> normalized strictly exterior `P242+` direction has complete fixed-mass,
> all-chain-length cross response at most `0.00708785`, below the sharp Schur
> magnitude ceiling `0.0211111`. This does not determine the low-coordinate
> signs or close the intervening `P10-P240`, continuum-source, coercivity, or
> full-sphere gates.

## Reproduction

```bash
PYTHONPATH=src:. .venv/bin/python \
  scripts/check_chapter6_wlc_fixed_mass_one_high_transport.py --mode full
```
