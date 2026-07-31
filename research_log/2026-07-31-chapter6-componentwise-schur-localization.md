# Chapter 6 componentwise Schur localization boundary

## Question

The `L60-L200` transport package certifies the fixed-mass `P2468` response on
one preselected asymmetric box and obtains a conditional scalar Schur
correction below `R=0.0045`.  It does not prove that the correction lies in
that box.

This package asks two narrower questions:

1. Can scalar positive-semidefinite two-block data ever determine membership
   in the asymmetric four-coordinate box?
2. If not, does harmonic separation at least make the strictly exterior
   high-mode principal channel smaller than the narrowest coordinate
   magnitude?

No new `P14`, `P16`, or broad high-mode grid is introduced.

## Scalar information theorem

Write the response majorant as

```text
K = [[K_LL, K_LH],
     [K_HL, K_HH]]
```

with scalar bounds

```text
||K_LL|| <= a,
||K_HH|| <= d,
||K_LH|| <= b,
b^2 <= a d.
```

For any unit vector `u` in the four-dimensional low space, the block operator

```text
K_LL = a u u^T,
K_LH = b u,
K_HH = d
```

is positive semidefinite.  Under a pure-high residual `(0,y)`, solving
`r=y+Kr` gives

```text
r_L = [b y / ((1-a)(1-d)-b^2)] u.
```

The scalar data therefore allow every low direction and every sign pattern.
They certify a Euclidean ball, not a one-sided or asymmetric coordinate box.
This is an information obstruction, not a numerical-resolution problem.

In particular, no positive scalar norm bound can prove that the `P2`, `P4`,
or `P6` coordinate has the sign required by the preselected box.

## Sharp magnitude target

Although scalar data cannot prove the signs, they give a necessary magnitude
target.  Requiring the low correction norm to stay below `s` gives

```text
b y / ((1-a)(1-d)-b^2) <= s
```

or equivalently

```text
s b^2 + y b - s(1-a)(1-d) <= 0.
```

The sharp nonnegative ceiling is

```text
b_max =
  (-y + sqrt(y^2 + 4 s^2 (1-a)(1-d))) / (2s).
```

Using the frozen `L200` inputs

```text
a                                  = 0.700919034715969
d                                  = 0.00437167343111419
y                                  = 0.0039611299337343588
R                                  = 0.0045
s = R/16                           = 0.00028125
```

gives, with 100-digit Decimal evaluation and downward conversion,

```text
generic PSD cross sqrt(a d)        = 0.0553551182947883
sharp magnitude cross ceiling      = 0.0211110079512079
```

The earlier value `0.02111100795120718` came from cancellation in a direct
binary64 evaluation of `-y+sqrt(y^2+...)`; it is not used in the certificate.

## Harmonic exterior split

The identical `P60` source field was padded with zero coefficients.  For each
cutoff `L`, the existing conditional projected-generator isolation and
high-row resolvent theorem were recomputed.  The exterior direction starts at
degree `2L+2`, so

```text
P_L V_high P_L = 0
```

by the exact Legendre triangle rule.

The resulting one-high mixed principal second-derivative factors are

```text
cutoff   exterior   source Linf tail     conditional gap   cross bound
L100     P202       0.0378787051985984   0.566457420431008 0.0271414108888358
L120     P242       0.0316434560740176   0.578937045611924 0.0185399661727937
```

Thus:

```text
L100/P202 negative control          = 1
L120/P242 principal target met      = 1
L120 margin below b_max             = 0.00257104177841422
```

This identifies `L120/P242` as the first tested cutoff that crosses the
necessary magnitude threshold.  It is a targeted harmonic separation lemma,
not a higher-mode base-state scan.

## Fixed-mass boundary

The harmonic theorem controls the principal-eigenvalue channel.  The physical
response is the fixed-molecular-mass, all-chain-length envelope Hessian.
For

```text
F(f) = A(f, lambda(f)) + rho lambda(f),
```

the envelope identity for one high direction `h` and one low direction `v`
has the form

```text
D_h D_v F = A_hv + A_h_lambda lambda_v.
```

No high-direction multiplier derivative is needed, but the second term and
the transverse all-length semigroup contribution still require independent
uniform bounds.  The existing principal localization theorem does not supply
them and therefore retains

```text
fixed_mass_tensor_certified=0.
```

A finite `L400` centered-difference diagnostic gives a whitened fixed-mass
`P242 -> P2/P4/P6/P8` response norm near `4.15e-11`, with a multiplier
correction norm near `9.40e-12`.  This supports the physical expectation that
the true cross response is very small, but it is not interval-enclosed and is
not used by the theorem.

## Claim boundary

Closed:

```text
scalar PSD information insufficiency       = 1
sharp magnitude cross target derived       = 1
L100/P202 negative control                  = 1
L120/P242 principal exterior target met     = 1
```

Open:

```text
fixed-mass all-length one-high response     = 0
componentwise correction localization       = 0
localized transport                         = 0
finite angular transport                    = 0
uniform L200 low block                       = 0
nonzero P10 base                             = 0
nonzero P12+ base                            = 0
continuum source                             = 0
continuum coercivity                         = 0
full-sphere orientation                      = 0
```

The correct theorem statement is:

> Scalar PSD Schur data cannot certify the asymmetric `P2468` box.  The
> strictly exterior `P242+` principal channel satisfies the sharp necessary
> magnitude target at cutoff `L120`, but fixed-mass all-length transport and
> the component signs remain unproved.

## Reproduction

```bash
PYTHONPATH=src:. .venv/bin/python \
  scripts/check_chapter6_wlc_componentwise_schur_localization.py --mode full
```

The authoritative run returned:

```text
authoritative_source_evaluated=1
scalar_psd_information_insufficient=1
generic_psd_cross_response=0.0553551182947883
maximum_cross_response=0.0211110079512079
l100_principal_cross_bound=0.0271414108888358
l100_negative_control_confirmed=1
l120_principal_cross_bound=0.0185399661727937
l120_cross_margin=0.00257104177841422
principal_exterior_cross_target_met=1
fixed_mass_tensor_certified=0
componentwise_correction_localized=0
localized_transport_certified=0
finite_angular_transport_certified=0
uniform_l200_low_block=0
nonzero_p10_base=0
nonzero_p12_plus_base=0
continuum_source=0
continuum_coercivity=0
full_sphere=0
check=passed: conditional P242 principal-channel target met; fixed-mass componentwise transport remains open
```

The checker exits zero because it reproduces the conditional principal-channel
theorem and the open fixed-mass boundary.  It does not treat the open physical
transport claim as a passed theorem.
