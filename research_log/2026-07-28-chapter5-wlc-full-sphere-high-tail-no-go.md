# Chapter 5 full-sphere high-tail comparison audit

Date: 2026-07-28

## Question

S28 transfers the certified S24 stationary-source rectangle to every retained
real-harmonic response block through degree 12 and leaves the nonrotational
separation

\[
\gamma_{\mathrm{ret}}\ge 0.377207476411.
\]

This audit asks whether the remaining even degrees \(l\ge14\) can be closed
by combining:

1. a dimension-free multiplication bound for every normalized real harmonic;
2. the existing S24 three-shell positive comparison;
3. an Arb sum over every aggregate length; and
4. the exact Onsager shell tail.

The answer is no for this direct comparison route.

## Full-sphere insertion bound

For real spherical harmonics orthonormal in \(d\Omega/(4\pi)\), the addition
theorem gives

\[
\sum_{m=-l}^{l}Y_{lm}(\Omega)^2=2l+1.
\]

Therefore

\[
\left\|\frac{Y_{lm}}{\sqrt{2l+1}}\right\|_{\infty}\le1
\]

for every signed order \(m\). Multiplication by this normalized harmonic has
\(L^2\) operator norm at most one, and every orthogonal block of that
multiplication operator has norm at most one. This part of the proposed
full-sphere reduction is closed.

## All-length block response

For a supplied symmetric Metzler comparison \(M\) and nonnegative insertion
matrix \(H\), the new Arb kernel evaluates both ordered insertion paths in

\[
\sum_{n\ge1} e^{n(M+sH)}
\]

and returns the endpoint second derivative. In the scalar check
\(M=-\tau\), \(H=h\), it reproduces outwardly

\[
\frac{a}{\rho}h^2
\frac{q(1+q)}{(1-q)^3},
\qquad q=e^{-\tau}.
\]

An independent noncommuting two-block finite sum is also enclosed. The
fixed-mass response is bounded above by this grand response because the mass
constraint subtracts a positive Schur complement.

At the authoritative S24 source the reused three-shell matrix is

```text
[[-0.14099675626965438,  0.6008381630220478, 0],
 [ 0.6008381630220478, -196.17483741456752, 0.6007967477144549],
 [ 0,                    0.6007967477144549, -749.9229420993685]]
```

with certified spectral upper bound

```text
-0.13915521711392195
```

and activity/density

```text
activity = 1
rho      = 2.365513476625477.
```

Putting the unit block-norm insertion in every block gives

```text
normalized_grand_response_upper = 317.903923752019.
```

## Exact shell sum and failed target

An Arb enclosure of the exact Onsager recurrence, followed by its analytic
remainder bound, gives

\[
\sum_{\substack{l\ge14\\l\ {\rm even}}}
(2l+1)(-\kappa_l)
\]

and, after restoring the physical factor \(2\rho\),

```text
physical_shell_tail_upper = 0.35116827358382824.
```

The candidate high-response trace bound is therefore

```text
high_response_trace_upper = 111.63777206952147,
```

so the resulting separation target is

```text
0.377207476410873 - 111.63777206952147
  = -111.26056459311062  (directed lower bound).
```

The comparison misses the required target by almost three orders of
magnitude. It is not a near-threshold numerical failure.

## A second, independent open premise

The S24 three-shell matrix was constructed in the axisymmetric \(m=0\)
representation. The real-harmonic insertion bound is uniform in \(m\), but
this audit has not proved that the same three-shell generator matrix
dominates every signed-order WLC block. The production certificate therefore
records

```text
full_sphere_generator_comparison_enclosed=false
```

and cannot promote the candidate trace calculation to a full-sphere response
upper bound.

This distinction is important. The calculation proves that the *direct reuse*
of the S24 positive comparison with a dimension-free unit insertion is far
too loose. It does not prove that every sharper degree-dependent or
signed-order comparison must fail.

## Reproducible outcome

Run

```bash
PYTHONWARNINGS=error PYTHONPATH=src:. .venv/bin/python \
  scripts/check_chapter5_wlc_full_sphere_high_tail.py
```

The checker succeeds only when it reconstructs S24 and S28 from their
authoritative sources, matches their source signatures, encloses the supplied
all-length block response, reproduces the directed shell arithmetic, and
prints:

```text
comparison_route_no_go=true
full_sphere_generator_comparison_enclosed=false
continuum_high_tail_enclosed=false
continuum_goldstone_quotient=false
continuum_coercivity=false
```

## Claim boundary and next route

This is a proof-route no-go, not a negative WLC fluctuation mode and not
evidence of a physical instability. It does not close:

- the degree-14-and-above full-sphere response tail;
- the continuum rotational Goldstone quotient;
- continuum coercivity;
- any finite-wavevector stability statement; or
- exclusion of disconnected competing phases.

The next viable route must preserve degree dependence. Two concrete options
remain:

1. construct signed-order generator comparisons and retain diffusion
   smoothing shell by shell; or
2. prove a source-specific heat-semigroup/Sobolev response inequality whose
   high-degree constant decays before the Onsager shell sum is taken.

The uniform unit-block envelope should not be refined further without adding
one of those degree-dependent mechanisms.
