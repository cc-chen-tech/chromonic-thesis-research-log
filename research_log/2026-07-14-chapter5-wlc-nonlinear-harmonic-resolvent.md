# Chapter 5 nonlinear-WLC / matched-harmonic source resolvent

## Result in one sentence

Matching the nonlinear WLC dominant angular state by the variational harmonic
localization parameter does not determine the excited source resolvent on the
validated nine-point binodal branch: the two finite-modal resolvent vectors
remain separated, and the separation increases across the tested rigidity
window.

This is a finite-branch negative result. It does not prove a nonzero asymptotic
gap or divergence of the nonlinear resolvent constant.

## Exact finite-modal comparison

For a symmetric even-Legendre generator `A`, let `gamma_d` be the dominant
eigenvalue, `v_i` its orthonormal eigenvectors, `p_i=<e_0,v_i>`, and
`g=gamma_d-gamma_(d-1)`. Define

```text
u_A
 =g/|p_d| sum_(i<d) p_i/(gamma_d-gamma_i) v_i
 =g/|p_d| (gamma_d I-A)^(-1) Q_d e_0.             (1)
```

The construction is invariant under eigenvector sign choices and scalar shifts
of `A`, and it obeys the exact identity

```text
||u_A||_2^2=kappa_R(A).                            (2)
```

At each authoritative nonlinear WLC endpoint, the existing variational trial
selects `alpha_var`. A spherical harmonic generator is then built at exactly the
same `alpha_var`, maximum Legendre degree `L`, and quadrature order. No new fit
or physical parameter enters. The paired vectors obey

```text
||u_WLC-u_harm||^2
 =kappa_WLC+kappa_harm
  -2 sqrt(kappa_WLC kappa_harm) cos(u_WLC,u_harm). (3)
```

Equations (1)-(3), source dimensions, degree, quadrature, and all three source
certificates are recomputed fail-closed.

## Authoritative endpoint evidence

The exact-in-length annealed coexistence continuation supplies the nonlinear
generators. Here `C=L/sqrt(alpha_var)` records the actual angular-cutoff path.

| `l_p` | `L` | `alpha_var` | `C` | `kappa_WLC` | `kappa_harm` | vector gap | relative gap | cosine |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 20 | 6.57125171 | 7.802000 | 1.92532243 | 1.19206426 | 0.41779184 | 0.30109824 | 0.97125797 |
| 20 | 24 | 11.30737335 | 7.137241 | 2.39944866 | 1.35190443 | 0.54836800 | 0.35401068 | 0.95794735 |
| 30 | 28 | 15.79792179 | 7.044628 | 2.58414995 | 1.42247495 | 0.59709128 | 0.37143419 | 0.95190678 |
| 50 | 40 | 24.17201897 | 8.135861 | 2.78502798 | 1.48872838 | 0.65471695 | 0.39231851 | 0.94418123 |
| 70 | 42 | 31.97021854 | 7.428079 | 2.90558530 | 1.52133947 | 0.69236077 | 0.40617729 | 0.93879120 |
| 100 | 44 | 42.94029205 | 6.714601 | 3.02669316 | 1.54854180 | 0.73238936 | 0.42097648 | 0.93278397 |
| 150 | 56 | 59.92779500 | 7.233923 | 3.15833266 | 1.57228421 | 0.77803922 | 0.43779677 | 0.92561016 |
| 200 | 58 | 75.81911697 | 6.660988 | 3.24910586 | 1.58549742 | 0.81052461 | 0.44966002 | 0.92031751 |
| 300 | 62 | 105.25395659 | 6.043277 | 3.38183222 | 1.60008371 | 0.85833758 | 0.46674760 | 0.91246869 |

All nine population, harmonic-Galerkin, and paired-comparison certificates
close. No monotonicity, fitted exponent, or limiting value is a pass condition.

## Finite logical conclusion

The dominant-state trial compresses the angular shape to one localization
parameter. The annealed population remainder instead samples the inverse-square
excited spectral measure through `u_A`. The table proves that these are distinct
pieces of information on the validated branch:

```text
matched dominant localization
 does not imply
matched source-driven excited resolvent.
```

In particular, the nonlinear increase `kappa_R=1.9253 -> 3.3818` is not
reproduced by the same-`alpha_var`, same-`L`, same-quadrature harmonic generator,
whose values are `1.1921 -> 1.6001`. Therefore the discrepancy cannot be
attributed solely to using a different dominant width or angular cutoff at these
endpoints.

The remaining information must reside in the nonlinear generator's excited
levels and constant-source weights. Physically, a Gaussian description can
capture the leading nematic cone while missing how annealed length fluctuations
couple to non-Gaussian angular excitations.

## Mechanism of the finite separation

The follow-up affine-homotopy theorem now resolves this finite-endpoint
mechanism. Along

```text
A_s=H+s(l_p A_WLC-H),
```

the exact derivative of the source vector separates into top-two gap,
dominant-source overlap, and excited-resolvent deformation channels. At all
nine endpoints the signed deformation projection is greater than one, while
the gap and overlap projections are negative:

```text
l_p:                 10        -> 300
gap projection:      -0.2680   -> -0.0772
overlap projection:  -0.0365   -> -0.0177
deformation:          1.3046   ->  1.0949.
```

Thus the nonlinear excited-resolvent deformation supplies the finite branch
difference and the other two channels partially cancel it. This conclusion is
exact in each finite basis and quadrature-certified; uniform rigid-limit
control remains open. See
`2026-07-14-chapter5-wlc-source-resolvent-homotopy.md` for the derivation and
full table.

## What remains open

The finite data do not establish any of the following:

- `liminf ||u_WLC-u_harm||>0` as `l_p -> infinity`;
- divergence or uniform boundedness of `kappa_R(WLC)`;
- a fixed-`C` or increasing-`C` Galerkin limit;
- a uniform nonlinear-binodal error theorem.

The next analytic target is no longer generic dominant-shape convergence. It is
a source-weighted nonlinear spectral-measure theorem:

1. bound the exact deformation integral on a specified growing Galerkin path;
2. control its action on `Q_d e_0` through the differentiated resolvent;
3. prove a uniform source-weighted excited-tail bound;
4. determine whether the correction has a finite limit or produces the
   observed growth of `kappa_R`.

## Reproduction

```bash
PYTHONPATH=src:. python \
  scripts/check_chapter5_wlc_nonlinear_harmonic_resolvent.py --mode smoke
PYTHONPATH=src:. python \
  scripts/check_chapter5_wlc_nonlinear_harmonic_resolvent.py --mode full
PYTHONPATH=src:. pytest -q \
  tests/test_chapter5_wlc_nonlinear_harmonic_resolvent.py \
  tests/test_chapter5_wlc_population_resolvent.py \
  tests/test_chapter5_wlc_harmonic_galerkin_resolvent.py
```

Recorded fresh verification:

```text
authoritative rows: 9/9 closed
asymptote_status: closed
population_status: 9/9 closed
harmonic_status: 9/9 closed
comparison_status: 9/9 closed
focused and adjacent tests: 111 passed
asymptotic_nonconvergence=OPEN/NOT PROVED
```

## Independent review

The first read-only review found one Important provenance gap: the checker bound
the downstream `alpha_var` but did not independently close the rigid-asymptote
seed or the trial's stored predicted localization. The checker now:

- recomputes every asymptote prefactor on the fixed `(beta,J,d)=(1,0,1)` line;
- binds each trial's source dimension, predicted localization, localization
  ratio, and interior-optimum flag to its endpoint;
- reports `asymptote_status` separately from the population, harmonic, and
  comparison statuses.

Injected wrong-seed and wrong-asymptote tests fail closed. The authoritative
full checker then returned `asymptote_status=closed`, and the independent
re-review verdict was `Approved` with no remaining Critical or Important issue.

## Claim boundary

May claim:

- exact finite-modal source-resolvent identities;
- dominant-state matching is insufficient to identify the excited source
  resolvent at all nine validated endpoints;
- the matched harmonic baseline does not reproduce the nonlinear WLC
  `kappa_R` increase over the tested window.

May not claim:

- asymptotic nonconvergence or divergence;
- uniform control in the rigid or angular-cutoff limit;
- Chapter 6 arbitrary-orientation closure;
- a chromonic material fit or any salt, solvent, counterion, or crowding result.
