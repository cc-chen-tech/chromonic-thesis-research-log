# Chapter 6 WLC: dimension-free transverse theorem and absolute-bound no-go

## Result

A transverse-semigroup derivative bound can be made independent of the
finite angular truncation dimension.  The resulting theorem is rigorous, but
its generic absolute-value charge is far too large for the current
fixed-mass fourth-response budget:

```text
remaining transverse allowance =     71.0661231653
generic transverse charge       = 206553.958595.
```

The failure factor is about `2.9e3`.  Optimizing contour constants cannot
close this gap.  The next proof must retain the correlated total fixed-mass
response, harmonic selection rules, or both.

## Dimension-free theorem

Let `G` be self-adjoint with simple top eigenvalue `kappa`, normalized
principal projector `P0`, and spectral gap at least `Delta`.  For a complex
perturbation `W` satisfying

```text
||W|| <= a Delta,    0 < a < 1/4,
```

use the circle of radius `Delta/2` around `kappa`.  The resolvent identity
gives

```text
||P(W)-P0|| <= eta,
eta = 2a/(1-2a).                                      (1)
```

If `x` belongs to `Ran Q(W)`, where `Q(W)=I-P(W)`, then

```text
||P0 x|| <= eta ||x||.
```

The source spectral gap therefore implies

```text
Re <x,Gx> <= [kappa-Delta(1-eta^2)] ||x||^2.
```

The isolated analytic eigenvalue obeys
`Re kappa(W) >= kappa-||W||`.  Adding the perturbation once more in the
numerical range gives

```text
Re <x,[G+W-kappa(W)]x>
 <= -gamma ||x||^2,

gamma = Delta(1-eta^2-2a).                            (2)
```

Whenever `gamma>0`, invariance of `Ran Q(W)` yields

```text
||exp[n(G+W-kappa(W))] Q(W)||
 <= (1+eta) exp(-n gamma).                            (3)
```

There is no rank or angular-dimension factor in (3).

For mixed directions `V1,...,Vk`, allocate the multivariate Cauchy radii so
that

```text
r_i ||V_i|| = a Delta/k.
```

Then, for `S_n=exp[n(G-kappa)]-P`,

```text
||D^k S_n[V1,...,Vk]||
 <= (1+eta)
    [k/(a Delta)]^k
    product_i ||V_i||
    exp(-n gamma).                                    (4)
```

Equation (4) is implemented through order four.

## WLC evaluation

Using the sharp physical-ball gap and aggregate embeddings

```text
Delta = 1.36900898089404
E_high = 0.718335285742859
E_full = 2.02922674792757,
```

the near-optimal tested value `a=0.1743` gives

```text
eta   = 0.535155050660117
gamma = 0.499700697337610

T0 =      4.62142342820
T1 =    157.203657808
T2 =   9023.88004922
T3 = 727606.229886.
```

Here `Tj` bounds one high derivative and `j` common derivatives before the
factor `exp(-n gamma)`.  Substitution into the exact fixed-mass product rule,
with the currently transported reduced-multiplier bounds, gives the
`206553.958595` transverse charge above.

## Interpretation

The source transverse residual is `O(1)`, while the generic theorem charges
`O(1e5)`.  The issue is not physical growth and not angular dimension.  It is
the loss of:

1. cancellation between principal/projector and transverse terms;
2. fixed-mass multiplier correlation;
3. Legendre bandwidth and diffusion localization.

Therefore the generic independent decomposition

```text
principal absolute bound + projector absolute bound
  + transverse absolute bound
```

is excluded as a route to the final tensor theorem.

## Verification

```bash
PYTHONPATH=src:. python3 -m pytest -q \
  tests/test_chapter6_wlc_principal_gauge.py \
  tests/test_check_chapter6_wlc_dimension_free_transverse.py

PYTHONPATH=src:. python3 \
  scripts/check_chapter6_wlc_dimension_free_transverse.py
```

The focused suite reports `25 passed`.

## Claim boundary

Established:

- a dimension-free complex-disk transverse-semigroup derivative theorem
  through fourth order;
- a quantitative exclusion of the generic independent absolute-bound route.

Not established:

```text
transverse_semigroup_certified=0
fixed_mass_tensor_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The next constructive route is a correlated total-response enclosure over
the P2468 base cells, followed by diffusion-localized control of one genuinely
high harmonic insertion.
