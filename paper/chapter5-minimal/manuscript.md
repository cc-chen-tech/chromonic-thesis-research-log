# Ordering, Fractionation, and the Singular Rigid Limit of Annealed Semiflexible Aggregates

## Abstract

We close a minimal version of the unresolved Chapter 5 problem for a
homogeneous, apolar, axisymmetric fluid of equilibrium-polymerizing wormlike
chains (WLCs) interacting through Onsager second-virial exclusion. Chain
length is annealed and summed without a maximum-length cutoff by a spectral
resolvent. Three results form the contribution. First, the isotropic `P2`
spinodal is controlled by an exact single-chain susceptibility that grows as
chain length for a rigid aggregate but saturates at a persistence-controlled
scale for a long WLC. Second, the spectral population gives an exact-in-length
fractionation identity; a positive difference between the nematic and
isotropic tail exponents forces eventual long-chain enrichment in the nematic
phase. Third, a positive population-pole gap makes every validated finite-
persistence endpoint normalizable, whereas a controlled high-rigidity balance
predicts `<n>_N ~ l_p^(1/2)` and a closing gap `tau ~ l_p^(-1/2)`. Fresh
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
`Delta t>0`. The mean-length ratio grows from `1.42952` to `6.22599`. Equation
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

On the high window `l_p=100,...,300`, the effective powers are `0.16580` for
`rho_N`, `0.47647` for `<n>_N`, `-0.49772` for `tau`, and `-0.89965` for
`1-S_N`, compared with the derived values `0.2`, `0.5`, `-0.5`, and `-0.8`.
The independent mean-length fractionation ratio has power `0.50757`. These
data support the exponent balance but do not establish converged prefactors or
a uniform nonlinear error bound.

## 3. Numerical Protocol and Reproducibility

The calculation does not sum chains to a chosen `n_max`. The finite angular
generator is diagonalized, and its geometric spectral moments sum all lengths
analytically. Coexistence is found by continuing an ordered branch and solving
equality of the physical monomer multiplier and pressure. Every retained
endpoint must have finite roots, normalizable tails, the physical pressure
crossing direction, and independently converged angular truncations.

Three fail-closed source checkers establish the minimum evidence:

1. [bifurcation checker](../../scripts/check_chapter5_wlc_bifurcation.py):
   leading `P2` mode, residual closure, all-length sum, and high-stiffness
   remainder;
2. [fractionation checker](../../scripts/check_chapter5_wlc_infinite_fractionation.py):
   nine physical roots, positive `Delta t`, fractionation reconstruction, and
   paired-modal convergence;
3. [rigid-limit checker](../../scripts/check_chapter5_wlc_infinite_rigid_limit.py):
   positive finite tail gaps, growing modal schedule, and bounded high-window
   exponent tests.

The deterministic builder accepts only checker output containing every success
marker, selects the final angular degree at repeated endpoints, writes the
three CSV tables, and renders the three SVGs using the Python standard library.
Full commands and artifact ownership are in the [reproduction README](README.md).

## 4. Physical Interpretation

The three propositions close one feedback loop. Nematic order gives a larger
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
supporting finite-modal local-stability check only. It is not part of the three
central propositions and does not establish a continuum or global Chapter 6
phase-selection theorem. See the [Chapter 6 stability record](../../research_log/2026-07-14-chapter6-wlc-axisymmetric-stability.md).

The frozen P2468, P10, and P12+ artifacts replay all 478 geometric source
keys and retain a favorable numerical mixed fourth-order margin. A provenance
audit, however, found that the P2468 leaves use an L60 source while the P10
and P12+ workers use an unrecorded L120 continuation state. The replay is
therefore a mixed-source diagnostic, not a C1 stability certificate, and it
does not rule out false stability. See the corrected
[P10/P12 C1 record](../../research_log/2026-07-28-chapter6-p10-p12-complete-c1.md).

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

Scalar positive-semidefinite block data cannot close that last step: for any
unit vector in the four-dimensional low space, a compatible PSD response can
be constructed whose low Schur correction points in that direction. The
resulting sharp necessary magnitude ceiling for the narrowest box coordinate
is `b<=0.0211111`. A conditional harmonic-separation calculation misses this
target at `L100/P202` but reaches `0.0185400` at `L120/P242`, so the strictly
exterior P242 principal-channel propagation is no longer the limiting scalar
budget. See the
[componentwise Schur localization record](../../research_log/2026-07-31-chapter6-componentwise-schur-localization.md).

A direct fixed-mass calculation closes the corresponding complete exterior
cross response without adding the principal and projector bounds separately.
The mass-matching multiplier is one-Lipschitz in operator norm. On the
`P0...P60 / P62...P120 / P122+` shell split, P2468 directions connect only
neighboring shells, while every normalized P242+ direction has exact zero
low-low, low-buffer, and buffer-buffer blocks. A Metzler block majorant that
also includes the radius-`0.0045` operator ball and the structured stationary
source tail can therefore sum every chain length before taking absolute
values. The authoritative Arb result is

```text
fixed-mass P2468-to-P242+ cross upper = 0.00708785
sharp Schur magnitude ceiling         = 0.0211111
margin                                = 0.0140232.
```

This closes the fixed-mass all-length response only for the strictly exterior
P242+ sector. It does not determine coordinate signs, combine the intervening
P10-P240 sector into one fixed-mass tensor, establish a nonzero high-mode
base, solve the continuum source, or prove continuum coercivity, full-sphere
stability, coexistence, or phase selection. See the
[fixed-mass exterior transport record](../../research_log/2026-07-31-chapter6-fixed-mass-one-high-transport.md).

The Schur-forced smaller symmetric box can be certified directly at `L200`.
On the four-coordinate box of radius `0.0045/16=0.00028125`, interval
evaluation gives a uniform low-response upper `0.712663`. With the
slice-neighborhood high response and source residual, the revised sharp cross
ceiling is `0.0202832`. Orthogonally removing the certified P242+ exterior
upper `0.00708785` leaves the downward-rounded finite P10-P240 target
`0.0190045`. Three center finite-difference evaluations through P200 give the
stable diagnostic `0.0178988`, below the target by `0.00110573`.

The last comparison is deliberately not promoted to a theorem: it is a center
P10-P200 diagnostic, not a uniform P10-P240 interval bound, and it does not
show that the source correction enters the small box. Thus finite-band
transport, nonzero P10/P12+ bases, continuum source/coercivity, full-sphere
stability, coexistence, and phase selection remain open. See the
[small-box source-bridge record](../../research_log/2026-07-31-chapter6-small-box-source-bridge.md).

## 6. Claim Boundary and Open Problems

Within the fixed model, we claim the exact isotropic susceptibility and
spinodal criterion, the exact-in-length spectral fractionation identity, the
normalizable enrichment found at nine converged coexistence endpoints, and a
controlled high-rigidity exponent balance supported over a finite numerical
window.

We do **not** claim a **uniform nonlinear binodal theorem**, **uniqueness for
every persistence length**, **converged rigid-limit prefactors**, a **continuum
full-sphere theorem**, a **specific chromonic material prediction**, or
**solvent/salt/counterion/crowding physics**. We also do not claim that the
first-order binodal continuously emerges from the isotropic spinodal.

The next theoretical questions are a uniform nonlinear-binodal error estimate,
the fixed-mass integration of the intervening P10-P240 sector with
componentwise low-mode transport, a solved continuum angular source and
coercivity estimate, and only then the controlled addition of Chapter 6
finite-diameter or mean-field interactions. These are separate extensions,
not assumptions hidden in the present result.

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
