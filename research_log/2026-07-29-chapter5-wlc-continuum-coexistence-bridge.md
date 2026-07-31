# Chapter 5 continuous-angle coexistence bridge

## Objective

The next Chapter 5 theorem is deliberately local.  At the baseline

```text
beta=1, J=0, d=1, U=0, l_p=10
```

the target is one continuous-angular isotropic--nematic coexistence root,
unique in a declared neighborhood.  This record audits the first connection
between the exact-in-length `P20` coexistence root, the S24 continuous
stationary source, and the exact parent lever rule.

## P20--S24 compatibility

The certified `P20` root box has radius `1e-6` in all 13 variables.  The S24
continuous-source center differs from the `P20` root center by

```text
rho_N offset      1.90934872357e-08
lambda_N offset   2.18226301474e-08
```

so both coordinates lie strictly inside the finite-modal root box.  The
outward lower bound on the endpoint density gap is

```text
rho_N-rho_I >= 0.393932556916.
```

Consequently the exact affine lever equation has a nonzero phase-fraction
Jacobian.  For every parent density strictly between the two endpoints, the
phase fraction is therefore uniquely determined after the endpoint root is
known.

These facts close an interface audit only.  A stationary source at one
density is not yet a source tube, and agreement of two center values does not
bound continuous-angular corrections to chemical potential or pressure.

## Density-interval source step

The fixed-mass Arb evaluator now accepts a target-density ball.  Its
multiplier domain is enlarged using the rigorous lower bound

```text
d rho / d lambda >= rho,
```

which follows because the mass susceptibility is the second aggregate-length
moment and `n^2>=n`.

For the retained-low L400 Hessian over

```text
rho_N = 2.365513476625477 +/- 1e-6
```

all ten reconstruction rays close.  The first interval Newton step reports

```text
lambda domain radius       6.081419996917248e-06
lambda image radius        about 2.67e-07
normalized second response [0.4552 +/- 5.15e-5]
closed                     true
```

The complete reconstruction reports

```text
completed directions                     10/10
row-sum operator upper                    0.759759371591
midpoint spectral upper                   0.575349184611
interval perturbation upper               0.000146918631800
spectral operator upper                   0.575496103243 < 1
```

The runner uses a new checkpoint and signature for this density-tube
calculation.  It does not overwrite the earlier fixed-density checkpoint.
This closes the center retained-low block over the density interval.  It
does not yet control the combined density-plus-source-rectangle variation.

The same density ball has also been propagated through the P2468 correlated
response cell and the three-shell source comparison:

```text
correlated cell closed            true
source cross enclosed             true
source support exhausted          true
spectral-gap lower                0.14099675601345532
lambda interval-Newton image      about 1.32 +/- 0.00667
```

The multiplier image is deliberately reported: it is valid but much too
wide for the final coexistence Krawczyk box.  This comparison therefore
closes a high-mode interface, not the fine source-multiplier transfer.

## Source invariance budget

The formula in this original audit omitted the moving right-hand side of the
mass constraint.  It is retained here as provenance only and is superseded
by the mass-target-corrected identity near the end of this record.

In interaction-energy coordinates the source map obeys the componentwise
estimate

```text
|partial_rho Phi|
  <= (|Phi| + |D Phi| |x|) / (2 rho).
```

Combining this identity with the existing positive low/high block majorant
charges the density variation against the S24 source invariance slack.  At
half-width `1e-6`, the resulting low and high image charges are respectively
below `1e-6` and `1e-7`, while both original invariance slacks exceed
`3e-4`.

This original algebra had ample margin, but it was incomplete even after the
listed conditional inputs because it omitted the mass-target term.  The
corrected production calculation is recorded below.  Independently, the
original calculation was only conditional until the mass
Newton and response bounds are enclosed uniformly over the same density
interval.  The production certificate therefore remains fail closed unless
both independent interval gates are present.

## Density--source product transfer

The fixed-density source theorem already encloses the retained-low response
on the complete low/high source rectangle.  It is not necessary to recompute
every low-mode atlas leaf at both density endpoints.  In interaction-energy
coordinates, differentiating the fixed-mass response `B` gives

```text
|partial_rho B| <= (|B| + |D B[x]|) / (2 rho).
```

The certified source Taylor variation is a sum of positive cubic and quartic
charges.  Its radial derivative is at most twice the variation itself.
Directed arithmetic therefore transfers the complete fixed-density low
response across the density interval.

For the complete high block, the density equation integrates exactly:

```text
Phi(rho,x) = s Phi(rho_0,sx),
s = sqrt(rho/rho_0),
D Phi(rho,x) = (rho/rho_0) D Phi(rho_0,sx).
```

This scaling is valid for the field argument at a fixed mass target.  It
does not by itself differentiate the physical path whose mass target also
equals `rho`; the missing target derivative is supplied by equation (2)
below.

The scaled low/high source radii remain inside the tensor domain, so the
fixed-density high response transfers with only the outward factor
`rho/rho_0`.

The original response evidence covers half-width `1e-6`.  Because the S24
center is offset from the P20 center by `1.9093e-8`, that full interval
slightly protrudes beyond the P20 root box.  The joined theorem therefore
uses the restricted half-width `9e-7`, which is strictly contained in both
certificates.  The authoritative checker now reports

```text
density_interval_mass_newton_enclosed  true
combined_low_response_uniform          true
complete_high_response_uniform         true
density_parameterized_source_tube      true
continuum_coercivity                    false
```

An exploratory density-aware leaf atlas was stopped after one successful
leaf because it would duplicate this analytic transfer at much higher
computational cost.  Its distinct checkpoint was not used to promote any
claim.

## Off-shell pressure identity

An attempted pressure-only transfer exposed an important constraint.  If
`A(x,lambda)` is the aggregate density, eliminating the mass multiplier at
fixed molecular density gives

```text
d A_bar = partial_x A dx - rho d lambda.
```

The source equation cancels the direct field derivative of the interaction
term, but it does not cancel `-rho d lambda`.  Therefore pressure is not the
stationary functional at fixed density; the reduced free energy is.  A
pressure transfer that drops the multiplier derivative is invalid.

The implementation consequently does not expose a pressure-only
certificate.  Multiplier and pressure transfer must be enclosed together in
the joint coexistence residual.

## Multiplier checkpoint provenance repair

The durable degree-400 quartic checkpoint and the newer anchored P2468
interpolation use two different exact 35-ray frames.  Equal direction counts
do not imply equal direction order or even equal direction sets.  The old
replay path paired checkpoint entries directly with the anchored frame and
therefore attached some directional multiplier intervals to the wrong rays.
The most visible symptom was the P8 linear coefficient:

```text
incorrect index-aligned replay  -0.6122167
direct L400 finite difference   -0.0179761716
reframed checkpoint replay      -0.0179761716.
```

The physical replay now reconstructs each homogeneous polynomial in the
checkpoint's own exact rational frame, evaluates that polynomial on the
anchored normalized rays, and only then reconstructs the anchored tensor.
A regression fixture with the hand-specified linear polynomial
`x_2+2x_4+3x_6+4x_8` detects any future direction-order substitution.

The existing v3 low-ball atlas is not silently reinterpreted.  It used the
historical index-aligned object only as a predictor inside an independent
cellwise interval-Newton mass solve.  A separately named legacy replay
preserves deterministic verification of that atlas, while its result is
explicitly barred from multiplier-transfer evidence.

## Quantitative multiplier precision audit

For a preconditioned source displacement `r`, the S24 positive majorant gives

```text
r <= y + M r,
r <= (I-M)^(-1) y.
```

The complete density--source P2468 cell gives the uniform retained-low
multiplier derivative bound

```text
affine slope norm                 1.12935583950506
cell remainder derivative        0.0205185803333709
retained-low Lipschitz upper      1.14987441983843.
```

Using the current complete high-generator norm for the unresolved block,
directed rational arithmetic then reports

```text
available P20 lambda-box slack    9.78177369992394e-7
current multiplier-error upper    0.0015577493215847
required high-residual ceiling    6.95015820249124e-7
current Sobolev high residual      0.00110684269465972
required bound-reduction factor   1592.5431657987.
```

This is an audited no-promotion result.  It says that the present generic
two-block source enclosure is not sharp enough to force the continuum
multiplier into the old componentwise radius-`1e-6` P20 box.  It does **not**
say that a joint continuum coexistence root is absent: that small box was
chosen for the finite-modal local-root certificate, whereas a joint
Krawczyk calculation may use a different anisotropic neighborhood.

The audit deliberately keeps

```text
density_parameterized_multiplier_transfer = false
thermodynamic_tail_transfer                = false.
```

## Joint thermodynamic value transfer

The old pressure-only route has now been replaced by an exact triangular
thermodynamic ledger.  With the Chapter 5 sign convention
`mu=-lambda_phys`, define

```text
L = lambda_I-lambda_N,
P = Pi_I-Pi_N,
T = F_N-F_I+lambda_I(rho_N-rho_I).
```

For two on-shell phases,

```text
F_alpha = -lambda_alpha rho_alpha-Pi_alpha,
T = P + rho_N L.                                      (1)
```

The map `(L,P) -> (L,T)` has matrix

```text
[[1,     0],
 [rho_N, 1]]
```

and determinant one.  Thus multiplier plus pressure equality is exactly
equivalent to multiplier plus common-tangent equality.  Off shell, the
defect in (1) is exactly the nematic shell defect minus the isotropic shell
defect; the implementation tests this identity explicitly rather than
silently assuming stationarity.

The density--source P2468 Arb cell supplies a uniform retained-low
mass-multiplier Lipschitz bound on the same density interval as the source
tube.  The complete high-generator embedding supplies the complementary
high bound.  Integrating the fixed-mass reduced-free-energy Hessian from the
exact stationary source to the finite center gives

```text
|delta F_N|
 <= rho_max (1+||B||) ||delta x||^2 / 2.
```

Equation (1) then forces the joint pressure charge

```text
|delta Pi_N| <= |delta F_N| + rho_max |delta lambda_N|.
```

The authoritative warnings-as-errors replay reports

```text
uniform low multiplier Lipschitz       1.14987441983843
uniform high multiplier Lipschitz      0.0233684080221946
multiplier tail upper                  0.00141370938330455
reduced-free-energy tail upper         8.62138137202877e-6
common-tangent tail upper              8.62138137202877e-6
pressure tail upper                    0.00335277125194928
thermodynamic_tail_transfer            true
joint_interval_newton                  false
continuous_coexistence_root_certified  false.
```

This closes a value-transfer theorem, not the joint root.  In particular the
generic source ball starts at `P10`, so it charges the `P10--P20` modes that
are already variables of the finite coexistence root.  The resulting
multiplier bound is intentionally valid but too broad for the old
componentwise density box.

## P20-relative tail diagnostic

The correct root comparison splits the already retained `P2--P20` source
from the genuine continuum tail `P22+`.  Embedding the saved P20 coexistence
center into the degree-400 exact-in-length evaluator gives

```text
relative mass residual               3.12222e-12
retained P2--P20 residual norm        1.10373e-11
P22--P400 residual norm               1.13711e-9
P22 residual                          1.12812e-9
P24 residual                          1.41587e-10.
```

These numbers explain why the P20 and S24 centers agree to about `2e-8`
despite the much wider generic source-ball estimate.  They are numerical
diagnostics only: the remote `P402+` residual and a density-uniform
P20-relative derivative envelope have not yet been enclosed.  The next
certificate must retain this P20/tail split and prove a monotone remote-tail
bound; it must not reuse the full `P10+` norm as if every such mode were
omitted.

## Remaining theorem gap

The following statements remain false:

```text
joint_interval_newton
continuous_coexistence_root_certified
continuum_goldstone_quotient
continuum_coercivity
```

The immediate next steps are:

1. certify the P20-relative `P22+` source residual, including the remote
   infinite angular tail;
2. transfer its multiplier and reduced-free-energy derivatives over the
   density interval;
3. enclose the resulting coexistence-box value and derivative corrections;
4. rerun Krawczyk on the joined `(L,T)` residual.

No claim about a continuous-angular coexistence root is made before step 4.

## Moving-mass correction to the density source tube

The first density-tube derivation differentiated the square-root field
weight but inadvertently held the right-hand side of the mass constraint
fixed.  That is not the physical coexistence derivative: when the nematic
density changes from `rho` to `rho+d rho`, the target molecular density in
the mass equation changes by the same amount.

Let `x` be the interaction-energy source, `B=D_x Phi` the fixed-mass source
response, and `a=D_x lambda` the fixed-mass multiplier gradient.  Eliminating
the mass multiplier before differentiating gives the exact identity

```text
partial_rho Phi
  = (Phi + B x)/(2 rho) + (a-x)/rho.                 (2)
```

The first term is the old square-root scaling contribution.  The second is
the moving-mass-target contribution.  It follows by differentiating
`M(s x,lambda)=rho`, with `s=sqrt(rho/rho_0)`, and using
`a=-M_x/M_lambda`.  Equation (2) is also equivalent to the mixed-derivative
identity

```text
(partial_lambda Phi)/M_lambda = (a-x)/rho.
```

At the finite P20 coexistence center, an independent Schur-complement
derivative gives

```text
uncorrected map-derivative L2 defect    5.55999580316e-2
corrected map-derivative L2 defect      2.01e-16
||d_rho x_(P2...P8)||                   0.887517587
||d_rho x_(P10...P20)||                 0.0113697762
lambda_N,eff'                           1.14298308164
lambda_N,phys'                         -0.427813245157
lambda_I,phys'                         -1.74094359141
reduced common-tangent determinant      0.293401956700.
```

The nonzero determinant is a finite-center diagnostic, not yet the
continuous-angle root theorem.  The production source-tube constructor now
fails closed unless uniform low/high multiplier-gradient bounds accompany
the mass interval Newton and response evidence.  It then charges the
additional `(a-x)/rho` term through the same directed two-block
preconditioner.  A second directed solve of `(I-M)u<=q` records a norm
envelope for the derivative of the stationary source.  Signed thermodynamic
derivative transfer and the joint Krawczyk step remain separate gates.

The authoritative warnings-as-errors replay gives

```text
low multiplier-gradient upper              1.14987441983843
high multiplier-gradient upper             0.707159345330349
low moving-mass correction upper            0.909335433106974
high moving-mass correction upper           0.300852603008198
low stationary-source derivative upper      4.14039014061641
high stationary-source derivative upper     1.04593673579632
mass-target density correction enclosed     true
stationary density derivative enclosed      true
density-parameterized source tube           true.
```

The last two derivative bounds deliberately use only block norms and are far
wider than the signed P20-center values.  They establish differentiability
and a safe narrow-tube displacement budget, but they do not preserve the
sign of `lambda_N,phys'`.  The next step must combine the signed retained-low
matrix with the small P20-relative source displacement and treat the high
block only as an error term.

## Follow-up: complete high multiplier trace and signed derivative transfer

The generic high-gradient norm above is no longer the controlling estimate.
At fixed mass, the response before and after eliminating the scalar mass
multiplier differs by the positive rank-one Schur correction

```text
C_direct - C_fixed = chi a a^T,
```

where `a=D_x lambda` and `chi` is the mass susceptibility.  The Arb
two-high jets already contain this correction.  Summing its diagonal entries
for P10--P120 and enclosing every remaining even degree with the marked
projection-exterior certificate gives, over the complete density--source
product rectangle,

```text
explicit correction trace upper        0.00259820606182436
projection correction trace upper      0.0000509753166536684
complete correction trace upper        0.00264918137847803
normalized susceptibility lower        4.85124758630991
complete high multiplier gradient      0.0233684080221946.
```

This is a summed high-space estimate, not an extrapolation from the last
computed angular degree.  Substituting it into the moving-mass identity
sharpens the density-tube replay to

```text
low moving-mass correction upper        0.909335433106975
high moving-mass correction upper       0.011785893295914
low stationary-source derivative upper  3.98752943382045
high stationary-source derivative upper 0.719197990860172.
```

For the sign calculation, the P20 retained response is first transformed
correctly into interaction-energy coordinates.  The low L400 Hessian
interval, the complete high-gradient trace, and the positive two-block
majorant then enclose the difference between the finite P20 source derivative
and the continuous one.  The production replay gives

```text
low derivative displacement upper       0.143255451862988
high derivative displacement upper      0.236597824964551
nematic physical derivative upper       -0.149991526286844
isotropic physical derivative interval  [-1.74094371643407,
                                          -1.74094346660678]
endpoint density-gap lower               0.393932676009524
reduced Jacobian determinant lower       0.102866366391747.
```

Thus the two physical multiplier derivatives keep their negative signs and
the reduced common-tangent Jacobian is nondegenerate throughout the stated
overlap box.  This closes the thermodynamic derivative-transfer gate.  It
does **not** close the joint interval-Newton gate: the complete residual image
still has to be enclosed and shown to map strictly inside one common box.

Reproduce with warnings promoted to errors:

```bash
PYTHONWARNINGS=error PYTHONPATH=src:. \
  /Users/luicy/AI/thesis/.worktrees/chapter5-analytic-binodal/.venv/bin/python \
  scripts/check_chapter5_wlc_signed_thermodynamic_derivative.py --mode full
```

## Follow-up: local continuous common-tangent root at `l_p=10`

The density tube was first enlarged from radius `1e-6` to `4e-6` around the
nematic endpoint.  Rather than reusing a density-specific low-Hessian
checkpoint, the low response is transported analytically with density from
the source-completion cell.  The full replay gives

```text
retained-low multiplier gradient upper     1.14987551526587
complete-high multiplier gradient upper    0.0233692254366037
low moving-mass correction upper            0.909337087874085
high moving-mass correction upper           0.0117862542966569
low stationary-source derivative upper      3.98753629894302
high stationary-source derivative upper     0.719199568840131
density-parameterized source tube            true.
```

A first attempt to make the signed derivative uniform charged the entire S24
source rectangle to the retained low response.  It produced a positive
nematic derivative upper bound near `0.089` and therefore failed closed.  The
repair does not shrink that rectangle heuristically.  It uses the already
certified C3/C4 response coefficients, the actual root-box displacement, the
P20-to-L400 offset, and the stationary-source density derivative to localize
the low-response variation to the tube used by the root theorem.  The
resulting two-sided derivative enclosure is

```text
mu_N'                              [-0.627949943357313,
                                    -0.228151365548734]
mu_I'                              [-1.74094371643407,
                                    -1.74094346660678]
rho_N-rho_I                         >= 0.393929576009523
reduced Jacobian determinant        >= 0.156468287611813.
```

The residual seed is evaluated independently at degree 400 with Arb.  A
scalar fixed-mass interval Newton step encloses the mass multiplier and gives

```text
multiplier residual                [8.16876879825e-9,
                                    8.16877328177e-9]
pressure residual                  [-1.76335996310e-8,
                                    -1.76335790478e-8]
common-tangent residual            [1.68973304872e-9,
                                    1.68976423768e-9].
```

The much smaller last interval is not a pressure-only cancellation.  It is
the exact triangular thermodynamic residual

```text
T=(Pi_I-Pi_N)+rho_N(mu_I-mu_N),
```

which is the reduced-free-energy common tangent.  The center source
displacement and the density tube enlarge that seed to the complete
continuous residual image.  A directed two-dimensional Krawczyk calculation
on the box

```text
rho_I = 1.97157890061595 +/- 1e-6
rho_N = 2.36551347662548 +/- 4e-6
```

then returns

```text
multiplier correction upper             5.67284645889422e-7
reduced-free-energy correction upper    1.76581801071675e-12
Krawczyk isotropic radius ratio          0.00250735678923251
Krawczyk nematic radius ratio            0.800627813408198
joint interval Newton                    true
continuous coexistence root certified   true.
```

Both Krawczyk ratios are strictly below one.  The result therefore proves
existence and uniqueness of one axisymmetric continuous-angular I/N
coexistence root inside this declared local box at `l_p=10`.  It does not
prove uniqueness outside the box, persistence in `l_p`, full-sphere
coercivity, finite-wavevector stability, or absence of disconnected
competing phases.

Reproduce with warnings promoted to errors:

```bash
PYTHONWARNINGS=error PYTHONPATH=src:. \
  /Users/luicy/AI/thesis/.worktrees/chapter5-analytic-binodal/.venv/bin/python \
  scripts/check_chapter5_wlc_continuum_common_tangent_root.py --mode full
```
