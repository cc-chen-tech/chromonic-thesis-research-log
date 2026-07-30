# Chapter 5 annealed WLC-Onsager main theorem package

## One-sentence claim

In an axisymmetric second-virial fluid of annealed semiflexible aggregates, the
exact spectral law shows that nematic ordering produces long-chain enrichment
along the validated binodal branch where `Delta t>0`; finite bending response
cuts off the rigid-chain orientational amplification whenever the
self-consistent annealed tail gap stays positive, while the rigid limit is
singular with `<n>_N~l_p^(1/2)` and a universal vanishing-relative-weight
angular end layer.

This is the shortest defensible Chapter 5 claim. It is not a statement about a
complete chromonic material model.

## Model held fixed

The core package uses one parameter-free comparison line:

```text
beta=1, stacking energy J=0, excluded-volume scale d=1,
Maier-Saupe strength U=0.
```

The degrees of freedom are annealed aggregate populations and a homogeneous,
apolar, axisymmetric WLC orientational field. Aggregate length is summed to
infinity by the finite-modal spectral resolvent. The only interaction is the
Onsager second virial. No salt, counterion, solvent, crowding, fitted osmotic
offset, phase-dependent tail penalty, or material parameter fit enters.

## Why this is a theorem package, not one theorem

The isotropic threshold is a local spinodal statement. The coexistence and
fractionation results lie on a finite-amplitude first-order binodal. Therefore
the logical chain must not imply that the computed nematic binodal emerges
continuously from the spinodal.

The defensible structure is three linked propositions in the same model:

```text
Proposition A: exact isotropic P2 instability criterion
        |
        | identifies the first ordering channel and flexible susceptibility
        v
Proposition B: exact-in-length finite-amplitude fractionation identity
        |
        | proves eventual long-chain enrichment when Delta t>0
        v
Proposition C: finite-tail-gap regularization and singular rigid asymptotics
```

The arrows indicate a shared physical mechanism and parameter line, not a
continuous mathematical branch between the spinodal and binodal.

## Proposition A: flexibility renormalizes the ordering threshold

For the isotropic annealed population `rho_n`, the exact `P2` spinodal is

```text
(d pi/16) sum_(n>=1) n rho_n chi_n(3/l_p)=1,

chi_n(a)=2/a-2[1-exp(-a n)]/(a^2 n).
```

The single-chain susceptibility has the controlled limits

```text
a n << 1: chi_n=n-a n^2/3+O(a^2 n^3),
n >> l_p: chi_n -> 2 l_p/3.
```

Thus a rigid aggregate gains orientational response proportional to its full
length, whereas a sufficiently long WLC saturates at its tangent-correlation
scale. This is the first analytic regularization mechanism.

For the baseline above, the infinite-support rigid spinodal is

```text
rho_spinodal(infinity)=1.78505624826.
```

The finite-persistence threshold approaches it with the derived first
high-stiffness correction and an `O(l_p^-2)` remainder. `P2` is the leading
even mode in every reproduction case.

**Status:** exact analytic infinite-length criterion plus direct nonlinear
residual and cutoff checks. It is a spinodal, not a coexistence theorem.

## Proposition B: ordering produces long-chain enrichment

At a finite-modal nematic binodal endpoint, let `gamma_i` be the WLC generator
eigenvalues, `a_i` the squared isotropic-boundary projection weights, and

```text
t_i=gamma_i-lambda_eff,N<0,
t_N=max_i t_i,
t_I=log r_I<0.
```

The complete aggregate populations are

```text
rho_n^N=exp(-beta J) sum_i a_i exp(n t_i),
rho_n^I=exp(-beta J) r_I^n.
```

Hence the exact length-resolved fractionation identity is

```text
L_n=log(rho_n^N/rho_n^I)
   =log[sum_i a_i exp(n t_i)]-n log r_I.       (1)
```

The common stacking factor cancels. Equation (1) contains no fitted
phase-selective length term. If both tails are normalizable and

```text
Delta t=t_N-t_I>0,
```

then

```text
L_n=log A_0+n Delta t+o(1),
```

so sufficiently long aggregates are necessarily enriched in the nematic
phase. Short aggregates can remain depleted because they pay the density-gap
excluded-volume cost before gaining enough orientational partition advantage.

The checked exact-in-length coexistence branch has `t_I<0`, `t_N<0`, and
`Delta t>0` at all nine endpoints `l_p=10,...,300`. The mean-length ratio grows
from `1.42952` to `6.22599`; the first enriched integer length stays near four
or five while the nematic mean grows to `10.53688`.

**Status:** equation (1) and the implication `Delta t>0 =>` eventual enrichment
are exact within each finite angular basis. Existence and modal convergence
are numerically verified endpoint by endpoint, not proved uniformly over all
parameters.

## Proposition C: finite flexibility regularizes pointwise but not uniformly

Define the positive distance from the annealed population pole,

```text
tau=lambda_eff,N-gamma_max=-t_N.
```

For every validated finite-persistence endpoint, `tau>0`, so the complete
infinite aggregate-length distribution is normalizable and `<n>_N` is finite.
No aggregate-length cutoff appears in this statement.

The harmonic polar boundary layer and thermodynamic balance give the
high-rigidity powers

```text
rho_N       ~ l_p^(1/5),
<n>_N       ~ l_p^(1/2),
tau         ~ l_p^(-1/2),
1-S_N       ~ l_p^(-4/5),
alpha       ~ l_p^(4/5),
modal scale ~ l_p^(2/5).
```

Consequently finite flexibility is a pointwise regularizer, but the
regularization is nonuniform:

```text
l_p -> infinity: tau -> 0, <n>_N -> infinity, S_N -> 1.
```

The exact-in-length continuation through `l_p=300` gives high-window effective
powers

| quantity | derived power | `100 -> 300` |
|---|---:|---:|
| `rho_N` | `0.2` | `0.16580` |
| `<n>_N` | `0.5` | `0.47647` |
| `tau` | `-0.5` | `-0.49772` |
| `1-S_N` | `-0.8` | `-0.89965` |

The mean-length fractionation ratio independently gives power `0.50757` over
the same high window, against the no-fit prediction `1/2`.

**Status:** the exponent balance is a controlled harmonic-boundary-layer
derivation. The table is numerical confirmation over a finite window; the
prefactors and a uniform nonlinear-binodal error theorem remain open.

## Finite-modal population resolvent theorem

The exact infinite-length spectral population can be written as a normalized
density matrix `W` in the WLC generator eigenbasis. Let `P_d` project onto the
dominant generator state, `tau` be the annealed tail gap, `g` the top-two even
spacing, and `epsilon=tau/g`. Define

```text
kappa_R
 =(g^2/p_d^2) sum_(i<d) p_i^2/(gamma_d-gamma_i)^2.
```

Then the complete finite-modal excited population satisfies

```text
||W-P_d||_F
 <=sqrt[2 epsilon^2 kappa_R
         +2 exp(2tau)epsilon^4 kappa_R^2].
```

The dominant-excited block is first order in `epsilon`; the excited-excited
block and dominant normalization defect are second order. Applying the
transformed Gaunt coefficient map gives a separate exact finite-modal bound on
the observable coefficient remainder.

All nine authoritative endpoints close this certificate, with

```text
kappa_R=1.92532243042 -> 3.38183221578.
```

This replaces the earlier termwise dominated-ladder assumption at every finite
endpoint. It does not prove `sup kappa_R<infinity` on a growing angular basis as
`l_p -> infinity`; the tested values also do not approach the ideal harmonic
constant `pi^2/6` over the current window.

**Status:** exact finite-modal theorem plus nine endpoint certificates. Uniform
rigid-limit control of `kappa_R` remains open.

The next missing lemma is now precise: a uniform weighted spectral-measure
tail bound for the normalized constant source. The minimal baseline is to
determine `kappa_R` for the harmonic generator under the actual Galerkin path
`L/sqrt(alpha)`, before attempting a resolvent comparison with the full
self-consistent WLC field. The finite baseline is now computed: `C=2` is
under-resolved, while `C=4,6` yield nearly identical scaled gaps and terminal
`kappa_R`. This is path evidence; the uniform harmonic theorem and nonlinear
transfer remain open asymptotically.

The finite nonlinear transfer question is now resolved negatively. Using each
WLC endpoint's variational `alpha_var` and exactly the same degree and
quadrature, the paired source-resolvent vectors give

```text
l_p:                 10       -> 300
kappa_WLC:           1.9253   -> 3.3818
kappa_harm:          1.1921   -> 1.6001
relative vector gap: 0.3011   -> 0.4667
cosine:              0.9713   -> 0.9125.
```

Therefore matching the dominant angular localization is insufficient to
identify the excited source resolvent on the validated branch. This isolates the
remaining obstruction in the nonlinear excited spectral measure; it does not
prove asymptotic nonconvergence or divergence.

The exact finite-modal homotopy now identifies that obstruction. Along the
parameter-free path from the matched harmonic generator to `l_p A_WLC`, the
source-resolvent derivative splits exactly into gap normalization,
dominant-source overlap, and excited-resolvent deformation. All nine endpoint
integrals close at Gauss orders 24/48, with

```text
l_p:                    10        -> 300
gap projection:         -0.2680   -> -0.0772
overlap projection:     -0.0365   -> -0.0177
deformation projection:  1.3046   ->  1.0949.
```

Thus deformation of the nonlinear excited reduced resolvent supplies more
than the net finite-endpoint difference, while the top-two gap and dominant
source overlap partially cancel it. This is the finite mechanism theorem. A
uniform bound on the deformation integral as `L,l_p -> infinity` remains open.

## Chapter 6 full-sphere bridge

The Chapter 6 arbitrary-orientation question is now closed at the homogeneous
finite-modal level needed to test the Chapter 5 branch. The tracked full-sphere
functional contains ideal translation/orientation entropy, finite-
spherocylinder exclusion exact through second virial order, and a rotationally
invariant Maier-Saupe term. Its WLC extension sums every aggregate length
spectrally.

On the same zero-endcap parameter line, the exact-length axisymmetric binodal
has been embedded in the complete real-harmonic space and tested at degrees 4,
8, and 12. After constructing and projecting the two analytic `m=+/-1`
rotational tangent directions, every remaining full-sphere curvature is
positive. The minimum physical curvature
decreases from `0.19586` to `0.02709` to `0.01316`; therefore the result is a
finite-modal local-stability theorem, not a uniform `L -> infinity` theorem.

This bridge does not close the finite-diameter spherocylinder binodal or rule
out disconnected biaxial and spatially modulated phases.

## Corollary: universal annealed population end layer

Let `g` be the dominant-to-first-excited even WLC spacing and
`epsilon=tau/g`. Along the same rigid binodal,

```text
alpha~l_p^(4/5), g~l_p^(-1/5), epsilon~l_p^(-3/10).
```

The leading population correction to the dominant heat-kernel shape is

```text
delta f(theta)=alpha epsilon R(alpha theta^2),
R(x)=4 exp(-x)[Ei(x/2)-EulerGamma-log x].
```

It has zero mass, second radial moment `2`, and universal relative-L2 amplitude

```text
C_BL=[(1/2) integral_0^infinity R(x)^2 dx]^(1/2)
    =1.055958637204... .
```

Therefore

```text
absolute L2 correction ~ l_p^( 1/10),
relative L2 correction ~ l_p^(-3/10),
fixed smooth modes      ~ l_p^(-11/10).
```

This resolves the apparent contradiction that the annealed population
remainder grows in an unweighted strong norm while physical low modes and its
relative weight vanish. Fixed-cutoff and boundary-layer-resolving paths are
nonuniform in absolute L2. Full iterated-limit noncommutation is only a
conditional consequence if both iterated limits exist.

## Validation matrix

| Link in the argument | Analytic content | Length control | Angular control | Fresh or recorded gate | Claim level |
|---|---|---|---|---|---|
| Ordering threshold | exact `P2` susceptibility and spinodal sum | analytic infinite geometric support | diagonal even-Legendre spectrum; full residual check | fail-closed `P2`, residual, final-cutoff, rigid-equation, Jacobian, and asymptotic-remainder gates | exact local stability |
| Finite-amplitude coexistence | pressure and physical multiplier equality | exact spectral resolvent | independently solved modal pairs | `check_chapter5_wlc_infinite_rigid_limit.py` | numerical branch existence |
| Long-chain enrichment | exact equation (1), `Delta t>0` criterion | no length cutoff | fractionation-specific paired errors `<5e-4` | `check_chapter5_wlc_infinite_fractionation.py` | exact identity plus verified sign |
| Finite-flexibility regularization | `tau>0` implies normalizability | all lengths summed exactly | paired endpoint gates through `l_p=300` | all nine tails negative | verified endpoints, not all `l_p` |
| Rigid singularity | `rho_N,<n>_N,tau,S_N` exponent balance | exact length | growing modal schedule | high-window powers pass predetermined bounds | conditional asymptotics plus numerical evidence |
| Dominant angular shape | Rayleigh/tangent-map enclosure | consumes exact population endpoint | fail-closed binary64 matrix budgets plus directed Decimal heat tail | nine endpoint shape bounds closed | finite-modal theorem |
| Population resolvent | exact block inequalities controlled by `kappa_R` | exact infinite length sum | complete finite-modal generator basis | `check_chapter5_wlc_population_resolvent.py --mode full`; 9/9 closed | finite-modal theorem; uniform `kappa_R` open |
| Nonlinear/harmonic source resolvent | exact vector norm and polarization identities | consumes exact population endpoints | matched `alpha_var`, degree, and quadrature | asymptote plus three source certificates in `check_chapter5_wlc_nonlinear_harmonic_resolvent.py --mode full`; 9/9 closed | finite-branch separation; asymptotic status open |
| Source-resolvent homotopy | exact differential and three-channel integral identities | consumes exact population endpoints | same matched endpoints; 24/48 Gauss path refinement | `check_chapter5_wlc_source_resolvent_homotopy.py --mode full`; 9/9 closed | finite mechanism theorem; uniform path control open |
| Chapter 6 full-sphere stability | reduced Hessian, signed-`m` blocks, and analytic rotational-tangent projection | exact spectral aggregate-length sum | complete real harmonics through degree 12 | `check_chapter6_spherical_wlc_axisymmetric_stability.py --mode full`; 3/3 closed | finite-modal local stability; continuum/global phase selection open |
| Annealed end layer | closed `R(x)`, moments, `C_BL`, topology split | exact population decomposition | terminal profile ratio `0.97715` | `check_chapter5_wlc_population_boundary_layer.py --mode full` | conditional harmonic law plus validation |

The table separates four different meanings of “solved”: analytic identity,
finite-modal theorem, numerical branch existence, and conditional asymptotic
law. They must not be merged into one stronger label.

## Minimal paper logic

The shortest manuscript argument is:

1. Derive `chi_n` and show that flexibility saturates long-chain response at
   the isotropic threshold.
2. Derive the exact spectral population and fractionation identity at the
   finite-amplitude binodal.
3. Use the positive tail gap to distinguish finite-persistence
   normalizability from rigid-limit divergence.
4. Derive the rigid powers and the universal annealed end-layer profile.
5. Show that one-parameter dominant localization does not close the excited
   source resolvent, fixing the boundary of the harmonic approximation.
6. Use the exact homotopy to identify nonlinear excited-resolvent deformation
   as the finite separation mechanism.
7. Validate only the quantities needed by those claims with the nine-point
   exact-in-length, paired-modal continuation.

The central physical loop is then

```text
alignment makes long chains thermodynamically preferable in N
 -> N develops a slower but still decaying annealed tail
 -> longer N chains amplify alignment up to the persistence-controlled scale
 -> finite l_p keeps the tail pole at positive distance
 -> the distance closes as l_p^(-1/2) in the rigid limit.
```

## Fixed claim boundary

This package may claim:

- an analytic annealed-WLC isotropic instability criterion;
- an exact-in-length spectral fractionation identity;
- normalizable long-chain enrichment at every validated coexistence endpoint;
- controlled high-rigidity exponents with paired-modal numerical evidence;
- an exact finite-modal population resolvent theorem controlled by one
  `kappa_R` certificate;
- a finite-branch theorem that matched dominant localization does not determine
  the excited source resolvent;
- an exact finite-modal homotopy theorem identifying excited-resolvent
  deformation as the finite separation mechanism;
- finite-modal local stability of the zero-endcap exact-length binodal against
  every retained arbitrary-orientation Chapter 6 perturbation through degree
  12;
- a universal conditional population end-layer law and weak/relative
  convergence mechanism.

It may not claim:

- a proof of existence and uniqueness of the nonlinear binodal for every
  finite `l_p`;
- a uniform angular or nonlinear error theorem as `l_p -> infinity`;
- uniform boundedness or harmonic-limit convergence of `kappa_R`;
- asymptotic nonconvergence or divergence of the nonlinear source resolvent;
- uniform boundedness of the source-resolvent deformation integral;
- that the first-order binodal is a continuous continuation of the spinodal;
- a continuum or finite-diameter arbitrary-orientation Chapter 6 binodal;
- Maier-Saupe, salt, solvent, counterion, or crowding physics in the central
  result;
- a quantitative fit to a specific chromonic material.

## Reproduction set

```bash
PYTHONPATH=src:. python scripts/check_chapter5_wlc_bifurcation.py
PYTHONPATH=src:. python scripts/check_chapter5_wlc_infinite_rigid_limit.py
PYTHONPATH=src:. python scripts/check_chapter5_wlc_infinite_fractionation.py
PYTHONPATH=src:. python scripts/check_chapter5_wlc_dominant_shape.py --mode full
PYTHONPATH=src:. python scripts/check_chapter5_wlc_population_resolvent.py --mode full
PYTHONPATH=src:. python scripts/check_chapter5_wlc_nonlinear_harmonic_resolvent.py --mode full
PYTHONPATH=src:. python scripts/check_chapter5_wlc_population_boundary_layer.py --mode full
```

The first three commands establish the minimum contribution. The remaining
commands support the stronger rigid-limit operator, source-resolvent, shape, and
topology statements.

## Fresh package verification

The minimum reproduction set was rerun after this package was written:

```text
bifurcation checker:
  leading_p2=true
  spinodal_residuals_closed=true
  length_cutoff_closed=true
  rigid_equation_closed=true
  check=passed

rigid-limit checker:
  finite_roots=true
  tails_normalizable=true
  physical_crossings=true
  modal_cutoff_converged=true
  high_window_exponents=true
  prefactors_converged=false
  check=passed: exponents converged; prefactors remain preasymptotic

fractionation checker:
  fractionation_modal_converged=true
  reconstruction_closed=true
  relative_enrichment=true
  crossover_scale_separation=true
  mean_ratio_exponent=true
  prefactors_converged=false
  check=passed: mean-ratio exponent converged

nonlinear/harmonic source-resolvent checker:
  authoritative_rows=9/9
  asymptote_status=closed
  population_status=9/9 closed
  harmonic_status=9/9 closed
  comparison_status=9/9 closed
  asymptotic_nonconvergence=OPEN/NOT PROVED
  check=passed
```

The strengthened bifurcation gate has `25 passed`. Earlier in the same closure
run, the adjacent population/shape/rigid/fractionation suite had `310 passed`,
and the population-boundary full checker closed all nine source endpoints with
terminal cross/profile ratio `0.977154478210`. The new nonlinear/harmonic
focused and adjacent suite has `111 passed`.

Independent review first found three Important evidence-level defects: an
overbroad opening enrichment claim, incorrect directed-rounding language for
the matrix shape bounds, and a bifurcation checker that printed but did not
gate all Proposition A evidence. The opening and evidence wording were
corrected, and the checker received fail-closed `P2`, spinodal-residual,
length-cutoff, and rigid-equation gates with injected failure tests. A second
read-only review reported no Critical or Important findings and verdict
`Approved`.
