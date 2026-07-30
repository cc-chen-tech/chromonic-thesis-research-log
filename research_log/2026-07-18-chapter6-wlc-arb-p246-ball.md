# Chapter 6 P246 ball-cover feasibility

## Objective

Promote the source-center P246 fourth tensor to a uniform theorem on

```text
B_E = {x in R^3 : ||x||_2 <= 0.012319963762320953}
```

by covering the ball with parameterized Arb boxes.  Each box proves its own
fixed-mass multiplier graph, all 15 directional fourth jets, and a direct
Frobenius tensor bound.

## Implemented certificate path

The generic box evaluator now:

1. encloses the full three-coordinate box in the source generator;
2. charges both the full coordinate displacement and the entire multiplier
   domain against the certified source spectral gap;
3. proves strict interval-Newton inclusion for one multiplier graph;
4. reuses that graph for 15 exactly normalized integer directions;
5. reconstructs the complete symmetric fourth tensor; and
6. keeps ball, source, finite-low-tensor, and continuum flags false.

The adaptive cover uses an exact rational box-ball intersection test for the
represented binary64 endpoints.  Failed leaves remain in an explicit ledger;
no failed box can disappear through refinement.  The split axis maximizes
`||D_j|| times box_width_j`; this affects efficiency only, not the proof.

## Authoritative feasibility measurements

The whole bounding cube fails before high-order evaluation because its
susceptibility or Newton intervals are too wide.  A short base-graph probe
found that the center box first enters high-order jets at approximately
`(16,2,2)` anisotropic counts.

Full L60 box evaluations then gave:

| Relative counts | Lambda domain radius | Frobenius upper | Radius charge | Result |
|---|---:|---:|---:|---|
| `(16,2,2)` | `0.005` | `77503.6779` | `954.8425` | budget fails |
| `(32,4,2)` | `0.005` | `16032.4372` | `197.5190` | budget fails |
| `(64,8,4)` | `0.005` | `3542.6307` | `43.6451` | budget fails |
| `(64,8,8)` | `0.005` | `2617.3780` | `32.2460` | budget fails |
| `(64,16,8)` | `0.005` | `1566.3625` | `19.2975` | budget passes |
| `(64,8,4)` | `0.002` | `3413.8097` | `42.0580` | budget fails |

An exact affine multiplier reparameterization was then tested:

```text
lambda(x) = lambda_source + s dot x + nu(x),
s = (-1.39459501817, -0.328398387312, -0.110178994049).
```

The slopes are enclosed source-center fixed-mass derivatives.  Replacing each
direction by `D_j-s_j I` is an identity, not a model approximation.  On the
coarse `(8,2,2)` center box it reduced the Frobenius upper bound from the
uncentered `10^4--10^5` scale to `15372.7821`, but the radius charge remained
`189.3921` and the runtime increased to 265 seconds.  First-order correlation
is therefore real and useful, but insufficient for a practical whole-ball
cover.

The available finite-response allowance is `28.3361150295`.  Thus a local
box can pass every theorem gate, but the entrywise interval representation
requires widths comparable to `(64,16,8)` near the source.  A uniform mesh at
that scale intersects the ball in roughly four thousand boxes.  At 76--85
seconds per authoritative box, a sequential proof would require several days
and would mostly certify interval wrapping rather than reveal new physics.

## Conclusion and claim boundary

Established:

```text
generic three-coordinate box certificate implemented
strict full-domain spectral-gap accounting implemented
adaptive exact-intersection cover and failed-leaf ledger implemented
at least one authoritative local box passes the tensor budget
```

Not established:

```text
p246_ball_tensor_tube_enclosed=0 for the authoritative source
source_specific_p246_ball_certified=0
finite_low_tensor_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The obstacle is not evidence of a physical singularity: the source-center
tensor norm is only `0.77495`, while coarse-box interval norms grow to
`10^3--10^5`.  This is a representation-induced wrapping problem.

## Next analytic route

First preserve the complete multiplier Taylor correlation through order four:

```text
lambda(x) = lambda_source + p_1(x) + p_2(x) + p_3(x) + p_4(x) + nu(x).
```

The 15 source-center jets already determine every symmetric coefficient of
the homogeneous polynomials `p_k`.  Subtracting this scalar polynomial from
the generator is exact; its known fourth derivative must be added back to the
Legendre potential.  The residual `nu` begins at fifth order at the center,
which should remove the dominant dependency inflation.

If that still requires an impractical mesh, replace the exhaustive entrywise
cover by a self-adjoint operator-norm majorant.  For every base point `x` in
`B_E` and every unit P246 direction `u`, bound the diagonal fixed-mass fourth
response using:

```text
||sum_j x_j D_j|| <= r_E ||D||,
||sum_j u_j D_j|| <= ||D||,
spectral decay >= source_gap - base_shift - multiplier_shift,
```

plus geometric length moments and recursively bounded multiplier derivatives.
If the resulting uniform diagonal bound is below approximately `215`, the
real fourth-order polarization factor `4^4/4!` still fits the current
allowance.  The existing P2 segment maximum `188.66` shows that this target is
plausible.  A successful norm majorant would prove the entire P246 ball with
one analytic certificate and retain the box cover only as an independent
diagnostic.
