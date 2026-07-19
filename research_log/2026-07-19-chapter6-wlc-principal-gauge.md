# Chapter 6 principal gauge and angular mixing gap

## Exact cancellation

Let `G(x)` be the self-adjoint angular transfer generator and `lambda(x)` the
annealed fixed-mass multiplier.  For every chain length `n`, the population
weight contains

```text
exp[n (G(x) - lambda(x) I)].
```

Write `kappa(x)` for the simple principal eigenvalue of `G(x)` and define

```text
C(x)  = G(x) - kappa(x) I,
mu(x) = lambda(x) - kappa(x).
```

Then, identically and at every parameter value,

```text
G(x) - lambda(x) I = C(x) - mu(x) I.              (1)
```

This is the missing cancellation behind the numerical Taylor improvement.
All derivatives of the extensive principal exponent `n kappa(x)` are absorbed
by the chemical multiplier.  The fixed-mass response depends on the normalized
shape operator `C`, the reduced chemical gap `mu`, and endpoint amplitudes; it
does not contain an independent `n kappa` amplification.

## Finite-flexibility regularization

At the authoritative L60 source,

```text
kappa_0                         = 1.6400724307794383
lambda_0                        = 1.8949782222625713
mu_0                            = 0.25490579148313297
angular principal gap Delta_0  = 1.5453070030993445
interaction embedding E        = 2.0292267479275656
energy radius r_E               = 0.012319963762320953
field radius E r_E              = 0.025
```

For any point in the physical energy ball, Weyl's inequality gives

```text
Delta(x) >= Delta_0 - 2 E r_E
         = 1.4953070030993445.                    (2)
```

Therefore the transverse reduced resolvent satisfies

```text
||R_x|| <= 1 / Delta(x) <= 0.6687589892425339.    (3)
```

This is the analytic regularizer supplied by finite WLC flexibility.  The
bound becomes singular only when the angular mixing gap closes, which is the
precise mathematical form of the rigid-chain singular limit.

## Fourth-order Kato recursion

For a unit energy direction with operator norm at most `E`, write

```text
G(t) = G + t V,
kappa(t) = sum_(j>=0) kappa_j t^j,
v(t) = sum_(j>=0) v_j t^j,
<v_0,v_j> = 0 for j>=1.
```

The finite-dimensional recursion implemented in the checker is

```text
kappa_j = <v_0, V v_(j-1)>,
v_j = R [V v_(j-1) - sum_(i=1)^(j-1) kappa_i v_(j-i)].
```

It yields the uniform derivative majorants

```text
|kappa'|    <= E,
|kappa''|   <= 2 E^2 / Delta,
|kappa'''|  <= 12 E^3 / Delta^2,
|kappa''''| <= 120 E^4 / Delta^3,
```

which evaluate on the full ball to

```text
(2.02922674793, 5.50757962876, 44.8448159844, 608.572687165).
```

These are bounds on the part that cancels through (1), not a bound on the
remaining fixed-mass tensor.

The same transverse recursion also bounds the derivatives of the normalized
principal projector.  Writing `x=E/Delta`, the implemented bounds are

```text
||P'||     <= 2 x,
||P''||    <= 12 x^2,
||P'''||   <= 120 x^3,
||P''''||  <= 1680 x^4.                            (4)
```

On the complete ball these are

```text
(2.71412725778, 22.0994603142, 299.903738105, 5697.83837209).
```

The checker constructs the projector Taylor polynomial explicitly from the
transverse eigenvector coefficients and verifies, coefficient by coefficient,
both `P(t)^2=P(t)` and `G(t)P(t)=kappa(t)P(t)` through fourth order.  Hence the
nondecaying part of the normalized semigroup is now controlled independently
of chain length.

For the source P2 direction, the directly reconstructed projector derivative
norms are

```text
(0.172019120892, 0.158943346514,
 0.265526289021, 0.664607163880),
```

showing that the universal resolvent constants are deliberately conservative.

For the source P2 direction, the exact finite-modal principal derivatives are

```text
(-1.44628996872, 0.0923621549069,
  0.0962488359210, 0.173951534558).
```

The multiplier derivatives reconstructed independently from Arb are
approximately

```text
(-1.39459501817, 0.148646560045,
  0.206401633953, 0.477408436841).
```

Thus the principal contribution is substantial and cancels exactly, but the
reduced multiplier `mu` still has nonzero derivatives.  Those residual terms,
together with derivatives of the principal projector and endpoint amplitude,
are the actual connected response that remains to bound.

## Claim boundary and next lemma

Established:

```text
exact principal-gauge identity
positive uniform angular gap on the complete P246 energy ball
uniform reduced-resolvent bound
fourth-order finite-modal Kato recursion and source P2 check
```

Not established:

```text
fixed_mass_tensor_certified=0
finite_low_tensor_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The next lemma must bound derivatives through order four of the normalized
semigroup matrix element

```text
<b, exp[n C(x)] b>
```

using (2)-(3), plus the reduced multiplier `mu(x)` from the mass constraint.
Because `C` has principal eigenvalue zero and a uniform transverse gap, its
connected derivatives have one extensive insertion and geometrically summed
separations, giving `O(n)` rather than `O(n^4)`.  Summing those bounds over the
annealed length distribution is the remaining route to a one-shot full P246
ball certificate.
