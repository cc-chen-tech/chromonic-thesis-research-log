# Chapter 6 P246 multiplier-Taylor box

## Result

The fixed-mass multiplier was reparameterized through fourth order as

```text
lambda(x) = lambda_source + s dot x + p2(x) + p3(x) + p4(x) + nu(x).
```

The affine part remains merged with the transfer generator as
`D_j - s_j I`.  The higher-order predictor is evaluated as an affine
remainder, so interval arithmetic never forms the wide and formally
cancelling difference `p1(X) - s dot X`.

For the authoritative L60 source and the source-adjacent negative P246 box
with relative counts `(32,4,2)`, `lambda` domain radius `0.005`, length cutoff
`200`, and Arb precision `128` bits, the complete 15-direction result is:

```text
center Frobenius upper       = 0.774947545143
box Frobenius upper          = 464.809438586
physical radius              = 0.012319963762320953
tensor variation charge      = 5.72643543976
outward allowance            = 28.3361150295
cell spectral gap lower      = 0.206678749908
box cell enclosed            = 1
box budget positive          = 1
```

The previous entrywise `(32,4,2)` result without the fourth-order multiplier
predictor was `16032.4372`, with charge `197.5190`.  The Taylor predictor first
reduced the Frobenius enclosure to `1632.4940979`.  Replacing the sequential
finite-length recurrence by the exact binary matrix-polynomial identities then
reduced it further to `464.809438586`.  Both changes reduce interval dependency;
neither changes the represented finite sum or its strict all-length tail.

The authoritative replay used Python 3.12, python-flint 0.9.0, and completed
in `54.31` seconds.  The previous sequential replay required `226.04` seconds,
so the binary recurrence gives a `4.16` wall-clock improvement on this gate.

## Bugs excluded

Two Flint-specific dependency failures were found and covered by regression
tests:

1. On the installed backend, an Arb interval crossing zero can return `nan`
   under `x ** 1`; all small polynomial powers now use explicit multiplication.
2. Evaluating `p1(X)` and `s dot X` separately destroys their exact affine
   correlation.  The code now evaluates only the tiny coefficient remainder
   `p1-s` plus the homogeneous orders two through four.

At the source center, all reconstructed multiplier coefficients overlap the
original 15 directional jets, the residual multiplier coefficients contain
zero, and the transformed fourth response overlaps the center certificate.

## Claim boundary

Established:

```text
exact multiplier Taylor reconstruction through degree four
strict source-center consistency
one authoritative source-adjacent (32,4,2) P246 box enclosed
that box fits the available tensor-variation budget
```

Not established:

```text
p246_ball_tensor_tube_enclosed=0
source_specific_p246_ball_certified=0
finite_low_tensor_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

This result proves that the dominant wrapping was multiplier correlation, not
a physical singularity.  It does not make a brute-force whole-ball cover the
preferred final proof: one authoritative box took several minutes, and a full
cover would still require many sign-resolved cells.  The next theorem-level
step is a self-adjoint resolvent/connected-cumulant majorant that uses the
finite angular spectral gap to bound the fourth fixed-mass response uniformly
on the complete P246 ball.  The Taylor box remains an independent quantitative
check and a local sharpness benchmark.
