# Chapter 6 Schur source slaving

## Question

The degree-200 projected WLC source has a certified omitted-mode residual, but
the previous contraction budget treated low and high angular sectors as one
block:

```text
energy correction <= residual / (1 - low response - high response).
```

This discards the decisive structure that the Galerkin source residual lies
in the omitted high sector. The question is whether the high correction can
be solved first and its induced low correction bounded through a Schur
complement, without claiming a continuum source before the low response is
controlled on a neighborhood.

## Positive two-block theorem

Let the derivative majorant on one product ball be

```text
K = [[a, b],
     [b, d]],
```

where `a,d >= 0`, `b >= 0`, and positivity of the self-adjoint response gives
`b^2 <= a d`. If the residual bounds are `y = (y_L,y_H)` and

```text
Delta = (1-a)(1-d) - b^2 > 0,
```

then the minimal componentwise invariant correction is

```text
r_L = ((1-d)y_L + b y_H) / Delta,
r_H = (b y_L + (1-a)y_H) / Delta.
```

Indeed, `(I-K)r=y`; positivity of `(I-K)^{-1}` then gives
`y+Kr=r`, so the corresponding product box is invariant. The spectral radius

```text
rho(K) = (a+d + sqrt((a-d)^2 + 4b^2)) / 2
```

is below one exactly when the two diagonal margins and `Delta` close.

For the projected source, `y_L=0`. Under the sharp positive-form cross bound
`b=sqrt(a d)`,

```text
Delta = 1-a-d,
r_L = sqrt(a d) y_H / (1-a-d),
r_H = (1-a) y_H / (1-a-d).
```

This is a rigorous algebraic reduction. It becomes a nonlinear source theorem
only when `a`, `b`, and `d` are uniform derivative bounds on the entire
correction ball.

## Authoritative center calculation

The full checker recomputed the degree-200 Sobolev source row and obtained

```text
high-sector energy residual y_H      = 0.00396112993373436
center low response a_0              = 0.316943695245875
center high response d_0             = 0.00332750233448344
positive-form cross sqrt(a_0 d_0)    = 0.0324750809980584
Schur energy correction              = 0.00398501727218
one-block energy correction          = 0.00582751520847
one-block / Schur improvement        = 1.46235632381.
```

The reduction is material: it lowers the candidate center correction by about
31.6 percent. This number is still a center diagnostic because `a_0` has not
been proved uniform on the nonzero correction ball.

## Exact remaining low-block target

The existing occupation estimate does bound the high response on the working
field ball:

```text
working field radius                 = 0.07
interaction embedding                = 2.02922674792757
working energy radius R              = 0.0344958985345
uniform high response d_ball         = 0.0714245754529.
```

For a pure-high residual and `b <= sqrt(a d_ball)`, requiring the Schur
correction norm to remain below `R` can be inverted analytically. Set

```text
q = R / y_H,
x = 1 - a - d_ball.
```

At the limiting radius,

```text
(q^2 - 1)x^2 - d_ball x - d_ball = 0,

x_min =
  (d_ball + sqrt(d_ball^2 + 4 d_ball (q^2 - 1)))
  / (2(q^2 - 1)),

a_max = 1 - d_ball - x_min.
```

The authoritative values are

```text
maximum admissible uniform low response, Schur = 0.897201722294
maximum admissible uniform low response, old   = 0.813746412925
additional admissible low-response budget      = 0.083455309369.
```

Thus the next continuum-source task is no longer an unspecified contraction
problem. It is the concrete inequality

```text
sup on the working energy ball of the fixed-density low response
    < 0.897201722294,
```

together with the already used positive-form cross estimate. The center value
`0.316943695246` is far below this threshold, but that numerical separation
does not prove the supremum bound.

## Reproduction

```bash
PYTHONPATH=src:. .venv/bin/python \
  scripts/check_chapter6_wlc_schur_source_slaving.py --mode full
```

The command recomputes the degree-200 source and exited with status zero.

## Claim boundary

The closed result is:

> Conditioned on uniform two-block derivative bounds, a projected high-sector
> WLC source residual has the explicit Schur correction above. At the
> authoritative degree-200 source, the Schur structure improves the center
> error bound by a factor of 1.462 and reduces the missing ballwise low-block
> task to the explicit ceiling `0.897201722294`.

The current ledger is

```text
projected high-sector residual bound     = 1
high response on the working ball        = 1
conditional Schur source slaving         = 1
uniform low response on that ball        = 0
nonzero P10 base                          = 0
nonzero P12-or-higher base                = 0
continuum source                          = 0
continuum coercivity                      = 0
full-sphere stability                     = 0.
```

No new angular grid was introduced. The result does not alter chemical
potentials or pressure and does not promote the P10/P12 zero-high-base
certificates to nonzero high base. Its contribution is to isolate one
quantitative missing condition between the finite projected source and a
continuum source theorem.
