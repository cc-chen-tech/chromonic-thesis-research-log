# Ordering, Fractionation, and the Singular Rigid Limit of Annealed Semiflexible Aggregates

## Abstract

We close a minimal version of the unresolved Chapter 5 problem for a
homogeneous, apolar, axisymmetric fluid of equilibrium-polymerizing wormlike
chains (WLCs) interacting through Onsager second-virial exclusion. Chain
length is annealed and summed without a maximum-length cutoff by a spectral
resolvent. Five results form the contribution. First, the isotropic `P2`
spinodal is controlled by an exact single-chain susceptibility that grows as
chain length for a rigid aggregate but saturates at a persistence-controlled
scale for a long WLC. Second, a finite-amplitude reduced free energy eliminates
the mass constraint and stable angular modes, making the nonlinear binodal an
exact implicit common-tangent problem. Third, the spectral population gives an exact-in-length
fractionation identity; a positive difference between the nematic and
isotropic tail exponents forces eventual long-chain enrichment in the nematic
phase. Fourth, a positive population-pole gap makes every validated finite-
persistence endpoint normalizable, whereas a controlled high-rigidity balance
predicts `<n>_N ~ l_p^(1/2)` and a closing gap `tau ~ l_p^(-1/2)`. Fifth, the
complete finite-modal coexistence Jacobian is numerically nondegenerate at all
nine sampled endpoints, while explicit fail-closed tests show that these
pointwise results do not yet certify uniqueness between samples or across the
whole bounded search domain. Fresh
calculations at 8 spinodal and 9 coexistence endpoints support the analytic
structure. The result is a mechanism theorem package for the stated model,
not a quantitative chromonic material fit.

> Along the validated binodal where `Delta t>0`, nematic ordering in an equilibrium-polymerizing semiflexible chain fluid produces calculable long-chain enrichment; whenever a finite-persistence endpoint has a positive tail gap, flexibility cuts off rigid-chain orientational amplification, while the controlled rigid-limit balance recovers singular growth.

## 1. Problem and Relation to Recent Work

Reversibly associating rods couple aggregation, orientational order, and phase
coexistence. A 2019 second-virial theory already showed that associating rods
can form polymeric nematics and that flexibility makes the order intrinsically
length dependent [Wensink (2019)](https://doi.org/10.1021/acs.macromol.9b01421).
Recent density-functional and simulation work on *quenched* semiflexible
polymer blends found strong composition fractionation and isotropic-nematic or
nematic-nematic coexistence [Milchev et al. (2020)](https://doi.org/10.1021/acsmacrolett.0c00668)
and [Milchev et al. (2021)](https://doi.org/10.3390/polym13142270). WLC field
theory in a spherical-harmonic basis also makes clear that persistence length,
rather than total contour length, controls several long-chain orientational
responses [MacPherson (2022)](https://arxiv.org/abs/2207.07188). For ordinary
rod ODFs, natural iteration now has precise free-energy descent conditions,
but its ability to recover every stable branch remains open
[Berger (2024)](https://doi.org/10.1039/D4CP02217C). A recent WLC
self-consistent field theory unifies density-order coupling and
isotropic-nematic coexistence for chains of fixed contour length
[Qing and Vinals (2026)](https://arxiv.org/abs/2606.31009).

The gap addressed here is narrower and different: chain length itself is an
annealed thermodynamic variable, the complete length population must remain
normalizable, and coexistence must determine length fractionation without a
phase-selective fitted tail term. The contribution is therefore not another
ODF solver. It is an analytic connection between flexibility-renormalized
onset, an exact length-resolved fractionation law, and the singular limit in
which finite-flexibility regularization disappears.

## 2. Fixed Model and Logical Structure

The central comparison line is

```text
beta=1, J=0, d=1, U=0
```

Here `J` is the stacking end contribution, `d` fixes the second-virial
excluded-volume scale, and `U` is a Maier-Saupe coupling. The active degrees of
freedom are the aggregate populations `rho_n` and a homogeneous, apolar,
axisymmetric WLC orientational field. The free-energy ledger contains ideal
aggregate translation/mixing, WLC bending and orientational entropy, and the
Onsager second virial. There is no phase-dependent osmotic offset or fitted
length penalty. Aggregate length runs over every integer `n >= 1` through the
spectral geometric resolvent.

The stationarity problem has two levels. In each phase the aggregate
population and orientational field are stationary. Between phases, the
physical monomer multiplier and osmotic pressure are equal. The isotropic
spinodal, however, is only a local loss of stability. The finite-amplitude
coexistence endpoints are roots of the two-phase conditions. **The spinodal is not the binodal**, and the arrows between the propositions below express a
shared mechanism rather than a continuous solution branch.

## Proposition A: Flexibility-Renormalized Ordering Threshold

Let `rho_n` be the isotropic number density of aggregates of length `n`. The
`P2` response of one WLC is

```text
chi_n(a) = 2/a - 2[1-exp(-a n)]/(a^2 n),   a=3/l_p.
```

Diagonalizing the isotropic angular kernel in even Legendre modes gives the
exact `P2` instability criterion

```text
(d pi/16) sum_(n>=1) n rho_n chi_n(3/l_p) = 1.          (2)
```

The two controlled limits are

```text
a n << 1:  chi_n = n - a n^2/3 + O(a^2 n^3),
n >> l_p:  chi_n -> 2 l_p/3.
```

Thus a rigid chain contributes orientational response in proportion to its
full length, but a chain longer than its tangent-correlation scale cannot keep
amplifying the response linearly. This is the first, local regularization
mechanism. The all-length isotropic sum is analytic because the annealed
isotropic population is geometric. For the fixed model, the rigid all-length
spinodal is `rho_spinodal(infinity)=1.78505624826`; the finite-persistence
threshold approaches it with the derived first high-stiffness correction and
an `O(l_p^-2)` remainder.

![Figure 1: flexibility-renormalized spinodal](figures/figure1-spinodal.svg)

**Figure 1.** The exact all-length `P2` threshold and its leading
high-stiffness approximation. Lines connect computed endpoints and are not
material fits. The plotted source is [data/spinodal.csv](data/spinodal.csv).

Equation (2) is an exact local-stability criterion in the stated WLC-Onsager
model. It does not locate the first-order coexistence densities.

## Proposition D: Finite-Amplitude Common-Tangent Reduction

Fix an even angular basis, but retain every aggregate length through the
spectral resolvent.  Prescribe the leading nematic field `w=w_2`.  When the
tail is normalizable and the Jacobian of the mass plus `P4,P6,...` equations
is invertible, those equations locally determine

```text
lambda_eff=lambda_eff(rho,w),
w_k=w_k(rho,w),  k>=4.
```

Substitution into the exact-in-length variational functional defines a
two-variable reduced free energy `Fbar(rho,w)`.  Its off-shell Legendre
correction is essential: it restores the correct free energy before the `P2`
field equation has been imposed.  On the constrained manifold,

```text
partial_w Fbar=0  if and only if  R_2=0,
```

provided the remaining constrained `P2` response is nonzero.  The complete
finite-amplitude binodal is therefore the exact implicit root

```text
partial_w Fbar_N(rho_N,w_N)=0,
mu_I(rho_I)=mu_N(rho_N,w_N),
Pi_I(rho_I)=Pi_N(rho_N,w_N).                         (D)
```

At a stationary phase `mu=-lambda_phys` and `Pi=rho mu-Fbar`, so the last two
equations state that one tangent touches the isotropic free-energy curve and
the stationary nematic sheet.  Equation (D) is equivalent to the complete
nonlinear field, mass, multiplier, and pressure residuals.  It is an analytic
implicit reduction, not an elementary closed-form expression for `rho_I` and
`rho_N`, and it is conditional on local nondegeneracy rather than a global
existence or uniqueness theorem.  The derivation and independent numerical
identity check are recorded in the
[finite-amplitude common-tangent record](../../research_log/2026-07-18-chapter5-wlc-infinite-common-tangent.md).

### Parent composition on a solved tie line

The parent molecular density is not an additional endpoint condition in this
one-conserved-density annealed model.  Once a normalizable pair
`rho_I<rho_N` has solved (D), any parent `rho_0` inside the tie line has

```text
phi_N=(rho_0-rho_I)/(rho_N-rho_I),  phi_I=1-phi_N,
rho_0=phi_I rho_I+phi_N rho_N.                         (D1)
```

Equivalently, append the lever equation to the complete endpoint system:

```text
R_parent=(R_N, R_mu, R_Pi,
          (1-phi_N)rho_I+phi_N rho_N-rho_0)=0.         (D2)
```

The endpoint blocks do not depend on `phi_N`, while the derivative of the
last equation with respect to `phi_N` is `rho_N-rho_I>0`. The Jacobian is
therefore block triangular in the endpoint and phase-fraction variables.
Solving the endpoint system first and then applying (D1) is exactly the
Schur reduction of the monolithic parent-controlled system; it is not an
after-the-fact fit. The baseline checker assembles every nematic internal,
chemical, mechanical, and lever residual and obtains a maximum absolute
residual of `7.22e-9`.

Thus changing the parent inside a fixed tie line changes the phase amounts,
not the binodal endpoints.  Aggregate lengths are not separately conserved
components: internal annealed aggregation equilibrium and equality of the
physical monomer multiplier already transmit chemical equilibrium to every
length.  The exact-in-length parent-state checker reconstructs the two
endpoints and the midpoint with zero displayed lever residual.  This algebraic
phase-fraction uniqueness does not imply global uniqueness of the endpoint
pair.  Details and fail-closed input gates are in the
[parent tie-line record](../../research_log/2026-07-25-chapter5-wlc-infinite-parent-tie-line.md).

For a parent-controlled section of the continued binodal, we fixed
`rho_0=2.0` before evaluating the results and applied the same exact Schur
reduction to the final angular cutoff at every `l_p=10,...,300`.  The parent
lies strictly inside all nine tie lines.  The resulting nematic fraction is
`0.07215` at `l_p=10`, rises to `0.61568` at `l_p=30`, and is `0.41894` at
`l_p=300`; no monotonicity claim is made between or beyond the sampled points.
Across the table the largest complete parent residual is `1.33e-5`, the
displayed lever residual is zero, both spectral tail gaps remain positive,
the pressure crossing is physical, and the paired-modal error is below
`5e-4`.  These phase fractions are derived from the already solved endpoints,
not obtained by a second continuation or a parent-dependent fit.  The
deterministic source table is
[data/parent-branch.csv](data/parent-branch.csv), with derivation and claim
limits in the
[fixed-parent branch record](../../research_log/2026-07-25-chapter5-fixed-parent-branch.md).

## Proposition E: Pointwise Nondegeneracy and Global-Certificate No-Go

Write the complete finite-modal coexistence variables as

```text
x=(rho_I,rho_N,w_2,w_4,...,lambda_eff)
```

and collect every nematic field equation, mass equation, multiplier equality,
and pressure equality into the square residual `G(x,l_p)=0`.  If both spectral
tails are normalizable and the full Jacobian

```text
J_x = partial G / partial x
```

is nonsingular at an exact root, the implicit-function theorem gives one
locally unique smooth binodal branch `x(l_p)` in some neighborhood of that
point.  Its tangent is fixed by

```text
d x / d log(l_p) = -J_x^(-1) partial_(log l_p) G.       (E)
```

This is a conditional analytic statement.  Numerically, the complete
Jacobians at the nine retained endpoints `l_p=10,...,300` have positive
minimum singular values.  Across the schedule those values decrease from
`3.502e-2` to `1.740e-2`; the condition number grows from about `338` to
`1.38e4`.  Centered-difference step comparisons, residuals, angular errors,
and both tail gaps pass the stated pointwise tolerances.  No sampled endpoint
is therefore a detected fold or repeated root in its retained basis.

That evidence is not a uniform theorem over `10<=l_p<=300`.  Intervals drawn
around the sampled points overlap geometrically, but their radii have not been
proved to lie inside quantitative implicit-function neighborhoods.  Likewise,
multistart at `l_p=10` recovers a candidate in the coordinate box

```text
1<=rho_I<=2.2,  2<=rho_N<=3.5,
-3<=w_2<=-0.05,  -1<=w_4,...,w_L<=1,
0.05<=lambda_eff<=5.
```

The observable conditions `0.3<=S_N<0.999` and `tau>=0.02` are applied only
as a post-solve filter.  The coordinate box is therefore not identical to a
complete physical-domain parameterization.  Moreover, the subdivision code
uses binary64 NumPy arithmetic without directed outward rounding.  Its
multistart and cell calculations are numerical diagnostics: they cannot set
rigorous interval-enclosure or coverage flags.  Consequently the bounded
calculation cannot certify global uniqueness or the absence of a disconnected
branch.  Even a future rigorous root-box cover would still require interval
bounds on the thermodynamic potential and a common-control convex-envelope
construction; comparing free energies only at approximate root centers is a
diagnostic, not a certificate.  The checker returns this negative result
deliberately.  The complete construction and the distinction between
pointwise evidence, geometric coverage, and a true interval certificate are
recorded in the
[branch-certificate record](../../research_log/2026-07-18-chapter5-wlc-branch-certificates.md).

## Proposition F: Angular-Continuum Gate and Spatial-Kernel No-Go

At zero wavevector, response normalization writes the full-sphere Hessian as

```text
G=M(I+C),
```

with `C` a compact self-adjoint interaction correction.  This reduces a
continuum proof to a finite physical quotient plus an outward operator-error
bound, but it does not make finite Galerkin stability a continuum theorem.  A
valid positive certificate must supply

```text
||G_phys/M-G_L,aug/M|| <= epsilon_L < m_L,
```

where `m_L` is an interval-certified finite quotient lower bound and
`epsilon_L` encloses the stationary source, angular tail, low-block transfer,
and rotational Goldstone projector.  The baseline degree-12 calculation has
positive finite curvature and a conditional numerical margin after its
finite-source high-tail estimate, but none of those four continuum transfer
errors is presently enclosed.  The checker therefore reports the angular
continuum verdict as open rather than inferring it from convergence.
The reconstructed 88-dimensional binary64 quotient has separately passed a
192-bit Arb interval `LDL^T` test with lower bound `0.42` and two ulps around
every displayed entry.  This closes the arithmetic of that displayed matrix,
not its upstream construction from the stationary source or its transfer to
the continuum Goldstone quotient.
For the same baseline source, a fresh `L=80,120,160,200` heat-semigroup and
Sobolev refinement opens the finite contraction target at `L=200`: the
candidate field correction is `0.02853` inside a fixed radius `0.04`, the
occupation radius is `0.12586`, and the remaining low-response variation
budget is `0.05657`.  The last number is a budget for a future outward
low-block derivative enclosure, not by itself an enclosure.  This earlier
Sobolev calculation therefore did not yet close the continuum stationary
source.
An Arb fixed-mass jet sharpens this boundary.  Along the whitened `P2`
direction the fourth response lies in `[1.57574,1.72902]`, so its direct
variation charge `0.03588` fits the `0.05657` budget.  The generic
four-linear polarization factor raises the charge to `0.38271`; hence a
one-direction bound cannot certify the mixed low tensor.  This is a no-go for
that proof route, not a negative physical mode.

The raw contraction bottleneck can instead be removed analytically by applying
the inverse center low-block Jacobian only to the retained low residual and
leaving the high sector unpreconditioned.  Positivity bounds the cross response
by the geometric mean of the two diagonal bounds, reducing source existence to
two directed-rounding radii inequalities.  At the real `L=400` scale these
inequalities close for the observed low-variation diagnostic, but that
diagnostic currently contains only four retained directions and is not an
interval enclosure.  We therefore originally recorded the
[preconditioned-source reduction](../../research_log/2026-07-19-chapter5-wlc-preconditioned-source.md)
as a conditional theorem rather than a source certificate.
On that same real `L=400` source, the complete physical
`P2,P4,P6,P8` energy ball has now been covered by 81 source-bound Arb cells.
Each cell sums all aggregate lengths exactly in a degree-100 projection and
is lifted to degree 400 with a signed multiplier-difference enclosure.  The
largest complete fourth-tensor Frobenius upper bound is `39957.89169`.
Together with the independently certified center cubic norm
`2.15062450208`, the ordered-source Taylor formula gives

```text
sup_ball ||D2F(h)-D2F(0)|| <= 0.09049221380,
```

leaving strict margin `0.005999560515` below the declared `0.096491774315`
variation budget.  All 81 cells close under warnings-as-errors, with no
failed or adaptively split leaf.  This establishes the finite-L400 retained
four-mode variation gate; it does not include `P10` through `P400`, degrees
above `L400`, or the continuum stationary source.  The full ledger and
reproduction command are recorded in the
[finite-low-ball atlas](../../research_log/2026-07-26-chapter5-wlc-l400-low-ball-atlas.md).

The most direct dimension-free extension of this certificate to
`P10,P12,...` does not close.  This is not merely a poorly chosen numerical
Cauchy radius.  In the inherited transverse-semigroup estimate the
fourth-order scalar factor is
`1/[a^4(1-2a)]` for `0<a<1/4`, whose infimum is 512.  Giving the estimate
every further advantage—using the source angular gap `1.15836672` as the
largest possible uniform gap and decay rate, and omitting all other
nonnegative product-rule terms—still gives the lower bound
`43171.07887`, above the complete available fourth-response budget
`42744.49248`.  Thus analytic-radius tuning of the current
embedding-plus-Cauchy route is rigorously excluded.  Sharper WLC
degree-dependent smoothing or correlated mode estimates are required.

The correlated route does close the missing source gate.  On the rectangle
with retained-low radius `0.00135` and complete `P10+` radius `0.0017`,
all-length Arb jets and marked projection-exterior estimates give

```text
one-high cubic upper        = 24.57150584
one-high quartic upper      = 2610.61112227
two-high quartic upper      = 1075.51151745
complete P10+ response      = 0.03978051684.
```

The last number uses positivity of the fixed-mass covariance Schur
complement: its high-block operator norm is at most its trace.  Explicit
diagonal responses from `P10` through `P120` contribute `0.00872829844`;
the rigorous projection exterior, multiplied by the complete infinite
Onsager weight sum, contributes `0.03105221840`.  Combining this high block
with the ten-ray retained-low Hessian bound `0.575391903397`, the 81-cell
low-ball tensor, the finite-root defect, and the recomputed `L>400` Sobolev
residual closes the two-block radii inequalities at

```text
r_low  = 0.001195
r_high = 0.001695
weighted contraction upper = 0.726638001831
low invariance slack       = 0.000326667573
high invariance slack      = 0.000327836934.
```

Thus, for the baseline `l_p=10` axisymmetric model, a continuum-angular
stationary source exists and is locally unique in the declared rectangle
around the authoritative `L=400` approximation.  This is a source theorem,
not a full-sphere coercivity theorem: biaxial perturbations, the rotational
Goldstone quotient, finite wavevectors, and disconnected competing phases
remain outside this result.

Harmonic localization does, however, recover a constructive part of the high
sector.  An Arb top-two enclosure of the `L=400` source block, followed by a
quadratic min--max coupling to the continuum tail, improves the rigorous
source angular gap from `0.54635365` to `1.13474841`; the complete working
ball retains gap `1.12674841`.  A nested `P10+` resolvent then combines this
sharp gap with the exact finite source field.  For directions supported on
`P18` and above, the Legendre triangle rule separates the insertion from the
retained `P2,...,P8` block.  The resulting aggregate principal and projector
fourth-order bounds are `572.60477` and `508.19221`, respectively, far below
the fourth-response budget.  This certifies those two `P18+` channels, but
not the transverse fixed-mass response and not the finite intermediate modes
`P10,P12,P14,P16`.

The remaining `P18+` transverse failure is also not repaired by retuning the
Cauchy radius after the sharp-gap improvement.  Covering the entire
positive-decay radius domain by 256 directed intervals, and optimistically
setting every multiplier-derivative charge to zero, gives the uniform lower
bound `335057.76713` for the current fourth transverse absolute-value
estimate.  This exceeds the available `42744.49248` budget by
`292313.27465`.  Thus the complete current `P18+` Cauchy family is excluded.
This still does not imply a physical high-mode instability: it says that the
proof must use degree-dependent WLC smoothing or a correlated response
identity rather than this dimension-free absolute bound.

The same conclusion extends partly to tensors with several high harmonic
arguments.  The exact Onsager square tail above `P14` gives
`Q<=0.30570459`.  After assigning the entire fourth-response budget to each
high multiplicity separately, a directed normalized audit excludes the
generic Cauchy routes with two and three high arguments by factors `5.85` and
`1.37`.  It fails closed for four high arguments, whose lower-bound ratio is
only `0.197`.  None of these route tests certifies a physical multihigh
sector; they identify which generic estimates cannot supply the missing
continuum lift.

Direct correlated calculations are much smaller than those generic
majorants.  At the authoritative source center, an exact-in-length P14
reconstruction gives repeated-degree normalized constants
`C2=0.00755083`, `C3=0.00245880`, and `C4=0.000800526`; the complete one-high
P14 sector is bounded by `0.00695408`.  All 35 low, 20 one-high, and 15
multihigh production rays close.  This certifies the repeated-P14 center
sectors only.  It does not cover distinct high degrees or transport the
tensor over the retained low-mode ball.

The matched P16 reconstruction closes as well.  Its repeated-degree
normalized constants are `C2=0.00482969`, `C3=0.000944104`, and
`C4=0.000344931`, while the complete one-high P16 sector is bounded by
`0.00367768`.  These values continue the decrease seen from P12 to P14 to
P16 and are constructive evidence that the generic Cauchy no-go loses
important correlated cancellations.  The calculation still certifies three
isolated repeated degrees at the source center, not a uniform all-degree
bound, distinct high-degree combinations, or transport across the retained
low-mode ball.

The first genuinely distinct high-degree calculation also closes at this
source center.  Combining `P14` and `P16`, 21 exact-in-length Arb direction
jets reconstruct every fourth-order coefficient containing both high modes.
The resulting distinct-high Frobenius upper bound is `0.00105656`, compared
with the locked finite-center fourth-response target `46.5`.  This establishes
the `P14/P16` cross sector, rather than inferring it from the two repeated-mode
calculations.  It remains one degree pair at one source point: it does not
provide a uniform comparison over all high degrees, transport over the
retained low-mode ball, or an angular-continuum source or coercivity theorem.

There is now an exact route that preserves the cancellations lost by a
termwise absolute-value estimate. If the one-step transfer operator is
`B=exp(G-lambda I)` and `R=(I-B)^(-1)`, the annealed all-length sum is
`R-I`, and its derivative in one high angular direction is exactly

```text
D_h sum_(n>=1) B^n = R (D_h B) R.
```

After the fixed-mass envelope theorem is applied, three additional common
field derivatives require only the pure-common multiplier jet
`lambda_f,lambda_ff,lambda_fff`; no multiplier derivative containing the high
direction occurs. A block-Toeplitz Arb implementation encloses this
correlated finite-modal, infinite-length response and passes a commuting
exact test. This closes the algebraic and interval kernel needed for a future
mixed-direction enclosure. It does not yet supply the common-path coefficient
blocks over the whole retained low-mode ball, a uniform fixed-mass tensor
norm, or a continuum source/coercivity certificate. The identity,
implementation, and precise open gates are recorded in the
[correlated-response record](../../research_log/2026-07-25-chapter6-wlc-correlated-one-high-identity.md).

At the baseline Chapter 5 source, the matched exact-in-length replay is now
complete for the repeated `P12` sectors.  Exact rational reconstruction from
35 pure-low rays and 15 multihigh rays gives normalized bounds
`C2=0.0129701`, `C3=0.00663961`, and `C4=0.00211124`, all below the
predeclared single-sector targets.  The earlier `C2=83.18` enclosure was
therefore an interval-subtraction loss caused by combining exact-in-length
mixed rays with a less precise pure-low ledger, not evidence for a large
physical response.  This closes one repeated degree at the source center; it
does not yet control distinct high degrees, transport the tensor across the
finite low ball, or prove a uniform all-degree comparison.

The unresolved high-angular block can now be reduced more sharply. If the
ordered fixed-mass response satisfies the Sobolev estimate
`<g,Sg> <= C_WLC <g,(-Delta)^(-1)g>`, positivity and the exact Onsager
recurrence bound the sector above retained degree `L` by
`C_WLC 2 d rho (-kappa_(L+2))/((L+2)(L+3))`. This is an exact conditional
`O(L^-5)` theorem: WLC rotational smoothing supplies two inverse angular
derivatives on top of the `O(L^-3)` Onsager spectrum. At the baseline density
the unit-gate admissible constant is already `344.48` for retained `P2` and
grows to `2.64e4` for retained `P8`. The finite `L=40` center diagnostic is
`380.80`; if it transferred to the continuum, retained `P8` would give high
block `0.01443`, inside the declared `0.1` radii target. The current checker
does not certify a continuum ordered-source value of `C_WLC`, so these
numbers choose a precise next lemma
but do not yet close the production high block or continuum coercivity. The
derivation and fail-closed scan are recorded in the
[smoothed high-sector record](../../research_log/2026-07-24-chapter5-wlc-smoothed-high-sector.md).

The finite-wavevector question has a stronger negative conclusion.  The
homogeneous theory contains only the spatially integrated excluded-volume
kernel and therefore specifies its Fourier transform at `q=0`, not at
`q>0`.  Explicit positive normalized Gaussian and slab real-space kernels can
be chosen to agree on the same homogeneous Hessian while giving respectively
a positive all-q scalar curvature and a negative finite-q scalar mode.  The
current model consequently cannot exclude continuous smectic- or
columnar-type instabilities without an additional spatial kernel.  This is an
identifiability theorem, not a claim that either completion describes DSCG,
and it says nothing about disconnected first-order competing phases.  The
construction and exact claim boundary are recorded in the
[continuum-competitor record](../../research_log/2026-07-19-chapter5-wlc-continuum-competitors.md).

## Proposition B: Exact-in-Length Fractionation Law

At a finite-modal nematic coexistence endpoint, let `gamma_i` be eigenvalues
of the WLC angular generator and `a_i >= 0` the squared projections of the
isotropic boundary vector. Define

```text
t_i = gamma_i - lambda_eff,N < 0,
t_N = max_i t_i,
t_I = log r_I < 0.
```

Stationarity gives the complete populations

```text
rho_n^N = exp(-beta J) sum_i a_i exp(n t_i),
rho_n^I = exp(-beta J) exp(n t_I).
```

Their ratio therefore obeys the exact finite-basis identity

```text
L_n = log(rho_n^N/rho_n^I)
    = log[sum_i a_i exp(n t_i)] - n t_I.                (3)
```

The common stacking factor cancels. If both populations are normalizable and

```text
Delta t = t_N - t_I > 0,
```

the dominant spectral term gives

```text
L_n = log A_0 + n Delta t + o(1).
```

Hence sufficiently long aggregates are necessarily enriched in the nematic
phase. This is a tail theorem, not a claim that every chain length is enriched.
Short chains can remain depleted because they pay the nematic density and
excluded-volume cost before gaining enough orientational partition advantage.

![Figure 2: exact-in-length fractionation](figures/figure2-fractionation.svg)

**Figure 2.** Positive tail enrichment `Delta t` and the nematic/isotropic
mean-length ratio on the validated binodal. The first enriched integer stays
near four or five over the branch, although the nematic mean length grows.
Lines connect computed endpoints and are not material fits. The plotted source
is [data/fractionation.csv](data/fractionation.csv).

All nine validated endpoints, `l_p=10,...,300`, satisfy `t_I<0`, `t_N<0`, and
`Delta t>0`. The mean-length ratio grows from `1.42952` to `6.23737`. Equation
(3) is exact in aggregate length within each retained angular basis. Endpoint
existence and angular convergence are numerical facts, not a uniform theorem
over all persistence lengths.

## Proposition C: Pointwise Regularization and Singular Rigid Limit

Let

```text
tau = lambda_eff,N - gamma_max = -t_N.
```

For any finite endpoint with `tau>0`, every spectral ratio is strictly below
one. The infinite aggregate-length population is then normalizable and its
mean length is finite. This implication has no maximum-chain-length cutoff.

The exponent chain can be kept explicit. Let `k` be the curvature of the
self-consistent polar field and `alpha` the harmonic localization parameter.
The narrow angular kernel gives

```text
k = d rho_N sqrt(pi alpha),
alpha = sqrt(k l_p),
```

and hence

```text
alpha = (d rho_N sqrt(pi))^(2/3) l_p^(2/3).         (4)
```

For the dominant annealed spectral tail, with `q=exp(-beta J)` and
`m_N=1/(1-exp(-tau))`, geometric mass balance is

```text
rho_N = q (2/alpha) m_N(m_N-1).                    (5)
```

The narrow-nematic pressure is

```text
Pi_N = rho_N/m_N + d rho_N^2 sqrt(pi/(2 alpha)).   (6)
```

Assume the continued branch enters this one-pole harmonic regime and its
coexisting isotropic pressure tends to a finite nonzero limit. If
`rho_N ~ l_p^p`, equations (4) and (6) make the excluded pressure scale as
`l_p^((5p-1)/3)`. Pressure equality therefore requires `p=1/5`. Equation (4)
then gives `alpha~l_p^(4/5)`; equation (5) gives
`m_N~(rho_N alpha)^(1/2)~l_p^(1/2)`; and
`tau~m_N^(-1)`, while the harmonic WLC has `1-S_N~alpha^(-1)`. Thus

```text
rho_N  ~ l_p^(1/5),
<n>_N  ~ l_p^(1/2),
tau    ~ l_p^(-1/2),
1-S_N  ~ l_p^(-4/5).
```

Under this conditional high-rigidity balance, finite flexibility regularizes
the all-length distribution pointwise, but not uniformly:

```text
l_p -> infinity: tau -> 0, <n>_N -> infinity, S_N -> 1.
```

![Figure 3: rigid-limit scaled observables](figures/figure3-rigid-scaling.svg)

**Figure 3.** Observables divided by their predicted leading powers. Residual
drift makes the preasymptotic status of the prefactors visible. Lines connect
computed endpoints and are not material fits. The plotted source is
[data/rigid-scaling.csv](data/rigid-scaling.csv).

On the high window `l_p=100,...,300`, the effective powers are `0.16659` for
`rho_N`, `0.47812` for `<n>_N`, `-0.49886` for `tau`, and `-0.90303` for
`1-S_N`, compared with the derived values `0.2`, `0.5`, `-0.5`, and `-0.8`.
The independent mean-length fractionation ratio has power `0.50924`. These
data support the exponent balance but do not establish converged prefactors or
a uniform nonlinear error bound.

## 3. Numerical Protocol and Reproducibility

The calculation does not sum chains to a chosen `n_max`. The finite angular
generator is diagonalized, and its geometric spectral moments sum all lengths
analytically. Coexistence is found by continuing an ordered branch and solving
equality of the physical monomer multiplier and pressure. Every retained
endpoint must have finite roots, normalizable tails, the physical pressure
crossing direction, and independently converged angular truncations.
The high-rigidity route continues adaptively in `log(l_p)`, prolongs through
successive even angular degrees when required, and retains every failed and
successful attempt in a continuation trace.

Five fail-closed source checkers establish the minimum evidence:

1. [bifurcation checker](../../scripts/check_chapter5_wlc_bifurcation.py):
   leading `P2` mode, residual closure, all-length sum, and high-stiffness
   remainder;
2. [common-tangent checker](../../scripts/check_chapter5_wlc_infinite_common_tangent.py):
   stable-mode Jacobian invertibility, nonzero constrained `P2` response,
   finite-amplitude stationarity, and the two tangent identities;
3. [fractionation checker](../../scripts/check_chapter5_wlc_infinite_fractionation.py):
   nine physical roots, positive `Delta t`, fractionation reconstruction, and
   paired-modal convergence;
4. [rigid-limit checker](../../scripts/check_chapter5_wlc_infinite_rigid_limit.py):
   positive finite tail gaps, growing modal schedule, and bounded high-window
   exponent tests;
5. [branch-certificate checker](../../scripts/check_chapter5_wlc_branch_certificates.py):
   complete coexistence Jacobians at nine endpoints, geometric sample
   coverage, multistart recovery, and explicit rejection of unsupported
   uniform or bounded-global uniqueness claims.

The deterministic builder accepts only checker output containing every success
marker, selects the final angular degree at repeated endpoints, writes the
three CSV tables, and renders the three SVGs using the Python standard library.
Full commands and artifact ownership are in the [reproduction README](README.md).

## 4. Physical Interpretation

The five propositions close one feedback loop. Nematic order gives a larger
partition advantage to long chains, so the nematic tail decays more slowly
than the isotropic tail. Those longer chains strengthen alignment, but only up
to the persistence-controlled tangent-correlation scale. At every validated
finite persistence length the self-consistent population pole remains at a
positive distance `tau`, so the enriched tail still decays. The controlled
rigid-limit balance predicts that this distance closes as `l_p^(-1/2)` and the
mean nematic length diverges as `l_p^(1/2)`. Flexibility is therefore a
pointwise regularizer with a singular limiting balance.

This mechanism also distinguishes annealed fractionation from quenched blend
demixing. Here no species composition is imposed externally: association,
dissociation, orientation, and phase coexistence determine the full
length-resolved population together.

## 5. Chapter 6 Robustness Check

The axisymmetric branch has separately been embedded in a full real-spherical-
harmonic space through degree 12. After projecting the two analytic rotational
tangent directions, all retained physical curvatures are positive. This is a
supporting finite-modal local-stability check only. It is not part of the five
central propositions and does not establish a continuum or global Chapter 6
phase-selection theorem. See the [Chapter 6 stability record](../../research_log/2026-07-14-chapter6-wlc-axisymmetric-stability.md).

As a stronger truncation check, the certified P2468 low-mode ball also passes
the complete exactly-one-high P10/P12+ response gate on all 478 source leaves.
This rules out one specific false-stability mechanism at zero high-mode base
coordinate. It does not establish nonzero high-mode bases, continuum
coercivity, full-sphere stability, coexistence chemical potentials, or pressure
equality. See the [P10/P12 C1 record](../../research_log/2026-07-28-chapter6-p10-p12-complete-c1.md).

<<<<<<< HEAD
The retained response statement has also been upgraded from a floating-point
trend to an interval certificate at the displayed, symmetry-canonicalized
degree-12 projection of the authoritative degree-400 center.  Across 25
signed-order blocks reconstructed from 245
exact-in-length Arb directional jets, every nonrotational block and every
eigenvalue below the leading eigenvalue in `m=+/-1` has normalized
`I-B_m` separation at least `0.4`.  The rotational sectors are treated by
covariance positivity and a trace-minus-Rayleigh bound, not by declaring a
floating quotient projector exact.  Because the displayed center still has a
small nonzero residual, identifying its leading rotational eigenvalue with
the exact Goldstone value one requires the still-open source-transfer gate.
The calculation likewise does not control the unresolved full-sphere angular
tail.  See the
[finite-atlas record](../../research_log/2026-07-28-chapter5-wlc-arb-full-sphere-finite-atlas.md).

The retained-coefficient provenance has now been closed separately. The
real-harmonic azimuthal selection is evaluated exactly, the associated
Legendre polar product is integrated as a rational polynomial, and Arb
encloses the remaining algebraic normalization. All `129766` independent
triple products through degree 12 are contained in the one-ULP input balls.
The axial generator is recentered only after the exact coefficients are
contracted with the source field, and the Onsager weights are formed from
their exact factorial formula. Repeating all 245 response rays with these
inputs leaves the same `0.4` separation in every signed-order block and makes
the angular selection defects exactly zero. This proves the analytic Gaunt
and operator coefficients of the retained projection; it still does not move
the displayed nonstationary center to the enclosed exact source or bound the
response of degrees 14 and above. See the
[exact retained-Gaunt record](../../research_log/2026-07-28-chapter5-wlc-exact-retained-gaunt.md).

The enclosed continuum stationary source can nevertheless be moved one exact
step further.  For retained degrees at most 12, the Gaunt triangle rule makes
every axisymmetric source degree above 24 vanish from the projected
generator.  Applying Cauchy--Schwarz separately to the certified
`P2,...,P8` and `P10+` source energy balls gives a maximum generator-entry
uncertainty `8.56491e-4` and row-sum uncertainty `0.00313578`; the retained
spectral-gap lower bound remains positive at `0.363179`.  This rigorously
transfers the exact stationary-source rectangle to a retained generator
tube.  It does not yet transfer the response curvature.  A direct Arb replay
that treats the matrix-entry intervals independently loses their common
source-coefficient correlations, inflates the largest response-entry radius
to `1.69828`, and fails the `m=0,+/-1,+/-2` curvature gates at trial
separation `0.2`.  No negative mode is produced by this calculation.  A
correlation-preserving response perturbation argument is still required.
See the
[exact source-generator transfer record](../../research_log/2026-07-28-chapter5-wlc-exact-source-generator-transfer.md).

That correlation-preserving retained response step can be closed directly.
For every signed-order block and every exact axisymmetric source degree
`l=2,4,...,24`, we enclose the mixed tensor `D_(u_l)B_m` uniformly over the
complete retained-generator tube.  The common test-path multipliers are
enclosed by the fixed-mass response jets; the source leg needs no additional
source-multiplier derivative by the fixed-mass envelope identity.  Exact axes
and pair sums reconstruct each symmetric mixed tensor, so no finite
difference cancellation is used.  Integrating these tensors against the
original correlated low/high source balls gives maximum retained response
variation `0.0227925235891`, in `m=0`, and therefore leaves separation
`0.377207476411`.  For `m=+/-1`, the statement applies to all eigenvalues
below the leading rotational one.  The finite leading mode has not been
identified with the exact continuum Goldstone tangent, and no degree-14-and-
above response tail is included.  This is consequently an exact-source
retained-space result, not continuum coercivity. See the
[correlated source-response record](../../research_log/2026-07-28-chapter5-wlc-correlated-source-response.md).

A direct attempt to sum the omitted full-sphere response is decisively too
coarse.  The real-harmonic addition theorem does give a dimension-free unit
operator bound for multiplication by
\(Y_{lm}/\sqrt{2l+1}\), and an Arb lifted resolvent sums the corresponding
two-insertion grand response over every aggregate length.  When this unit
insertion is combined with the existing S24 three-shell positive comparison,
however, its normalized response upper bound is \(317.9039\).  The exact
Onsager sum over even \(l\ge14\), including the physical factor \(2\rho\), is
at most \(0.3511683\), giving the candidate trace bound \(111.6378\), not the
less-than-\(0.3772075\) bound required to preserve the retained separation.

This calculation is a proof-route no-go, not a negative response mode.  In
addition, the reused S24 generator comparison is currently enclosed in the
axisymmetric representation only; a uniform signed-order generator
comparison has not been proved.  The production checker consequently keeps
the full-sphere high-tail, continuum Goldstone quotient, and continuum
coercivity flags false.  Any successful continuation must retain
degree-dependent diffusion smoothing or construct sharper signed-order
comparisons. See the
[full-sphere high-tail audit](../../research_log/2026-07-28-chapter5-wlc-full-sphere-high-tail-no-go.md).
=======
On the smaller zero-high-base P2468 slice, exact all-length Arb second and
third directional jets and the audited 478-leaf fourth-tensor artifact also
give a finite-angular L60 Taylor upper of `0.350899` on the energy ball
`R=0.0045`. Combining that number with separately computed L200 residual and
high-response scalars gives a conditional scalar Schur budget with correction
`0.00399524<R`. This is not an L60-to-L200 source theorem: operator transport,
slice invariance, nonzero P10/P12+ bases, continuum source/coercivity, and
phase selection remain open. See the
[P2468 slice-response record](../../research_log/2026-07-31-chapter6-p2468-slice-response.md).

For the identical `P60` source represented directly at `L200`, an interval
Newton calculation on a preselected source-localized test box certifies a
uniform-on-that-box fixed-mass P2468 quadratic-response upper of `0.700920`.
The resulting conditional scalar Schur estimate is
`0.00408817<R=0.0045`; componentwise correction localization remains open, so
this does not prove that the Schur correction lies in the test box or close a
local angular-transport theorem. The symmetric radius-`0.0045` ball remains
open because its Cartesian interval susceptibility contains zero. No nonzero
high-mode base, continuum source or coercivity, full-sphere, or coexistence
claim follows. See the
[L60-L200 transport record](../../research_log/2026-07-31-chapter6-l60-l200-low-tensor-transport.md).
>>>>>>> ae8ba15b6700e5a5aa81977278bab0f09a3fba67

## 6. Claim Boundary and Open Problems

Within the fixed model, we claim the exact isotropic susceptibility and
spinodal criterion, the exact implicit finite-amplitude common-tangent
reduction under stated nondegeneracy conditions, the exact-in-length spectral fractionation identity, the
normalizable enrichment found at nine converged coexistence endpoints, and a
controlled high-rigidity exponent balance supported over a finite numerical
window.  We additionally claim numerical pointwise nondegeneracy of the full
coexistence Jacobian at those nine endpoints.  The corresponding local
existence-and-uniqueness theorem is conditional on an exact root and a
nonsingular Jacobian.

We do **not** claim a **uniform nonlinear binodal theorem**, **uniqueness for
every persistence length**, **converged rigid-limit prefactors**, a **continuum
full-sphere theorem**, a **specific chromonic material prediction**, or
**solvent/salt/counterion/crowding physics**. We also do not claim that the
first-order binodal continuously emerges from the isotropic spinodal.

<<<<<<< HEAD
The attempted uniform local atlas and bounded-domain branch enumeration have
instead produced a reproducible no-go boundary: geometric overlap and
multistart are not substitutes for quantitative IFT radii and rigorous
spectral interval extensions.  The next theoretical questions are continuum
angular control in the rigid limit and the controlled addition of spatially
modulated competitors. These are separate extensions, not assumptions hidden
=======
The next theoretical questions are a uniform nonlinear-binodal error estimate,
a componentwise correction-localization or non-Cartesian ball enclosure that
upgrades the local L60-to-L200 check, continuum angular control in the rigid
limit, and only then the controlled addition of Chapter 6 finite-diameter or
mean-field interactions. These are separate extensions, not assumptions hidden
>>>>>>> ae8ba15b6700e5a5aa81977278bab0f09a3fba67
in the present result.

## References

1. H. H. Wensink, "Polymeric Nematics of Associating Rods: Phase Behavior,
   Chiral Propagation, and Elasticity," *Macromolecules* 52, 7994-8005 (2019),
   [doi:10.1021/acs.macromol.9b01421](https://doi.org/10.1021/acs.macromol.9b01421).
2. A. Milchev, S. A. Egorov, J. Midya, K. Binder, and A. Nikoubashman,
   "Entropic Unmixing in Nematic Blends of Semiflexible Polymers," *ACS Macro
   Letters* 9, 1779-1784 (2020),
   [doi:10.1021/acsmacrolett.0c00668](https://doi.org/10.1021/acsmacrolett.0c00668).
3. A. Milchev, S. A. Egorov, J. Midya, K. Binder, and A. Nikoubashman,
   "Blends of Semiflexible Polymers: Interplay of Nematic Order and Phase
   Separation," *Polymers* 13, 2270 (2021),
   [doi:10.3390/polym13142270](https://doi.org/10.3390/polym13142270).
4. Q. MacPherson, "Frank Elastic Constants of Semiflexible Polymer Solutions"
   (2022), [arXiv:2207.07188](https://arxiv.org/abs/2207.07188).
5. A. E. Berger, "Conditions under which a natural iterative method for
   calculating the orientation distribution of rodlike particles decreases
   the free energy at each step," *Phys. Chem. Chem. Phys.* 26, 23893 (2024),
   [doi:10.1039/D4CP02217C](https://doi.org/10.1039/D4CP02217C).
6. L. Qing and J. Vinals, "Self-consistent field theory of semiflexible
   nematics: Density-nematic coupling, anisotropic elasticity, and defect core
   sizes" (2026), [arXiv:2606.31009](https://arxiv.org/abs/2606.31009).
