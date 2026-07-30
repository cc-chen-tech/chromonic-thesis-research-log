# Chapter 5 Annealed WLC Population Remainder and Main Theorem Line

## Central claim

Within the axisymmetric, second-virial, equilibrium-polymer WLC theory,
finite flexibility cuts off the unbounded orientational response of a rigid
aggregate at every fixed persistence length. Ordering nevertheless produces
a calculable transfer of molecular mass toward longer nematic aggregates. The
regularization is nonuniform: as `l_p -> infinity`, the nematic tail gap
closes and the mean nematic length diverges.

The defensible Chapter 5 line is therefore

```text
alignment threshold
    -> orientation-driven long-chain enrichment
    -> finite-l_p normalizability
    -> singular rigid limit.
```

This record adds an exact finite-modal decomposition of the annealed spectral-
population error. It closes only the first term in

```text
||f_annealed - f_heat||
  <= ||f_annealed - f_dominant||
   + ||f_dominant - f_heat||.
```

It does not close the dominant-eigenfunction shape term, and it does not prove
uniform convergence of the full boundary-layer-resolving ODF.

## Model and claim boundary

The statements below apply to the Chapter 5 model with:

- annealed association, so aggregate lengths exchange monomers and are not a
  quenched mixture;
- a wormlike-chain orientational propagator;
- homogeneous, apolar, axisymmetric orientation distributions;
- second-virial Onsager exclusion;
- the repository's half-range even-Legendre discretization for finite-modal
  calculations.

No salt, counterion, solvent, crowding, material-specific fitting, arbitrary
three-dimensional orientation, or finite-packing closure enters the result.

## The theorem-style chain

### Proposition 1: finite flexibility bounds the linear ordering advantage

For the isotropic geometric length distribution `rho_l=q r^l`, the exact WLC
`P2` spinodal is

```text
(d pi/16) sum_l l rho_l chi_l(3/l_p) = 1,

chi_l(a)
  = 2/a - 2[1-exp(-a l)]/(a^2 l).
```

The response obeys

```text
chi_l(a) ~ l                    for a l << 1,
chi_l(3/l_p) -> 2 l_p/3        for l >> l_p.
```

Thus a rigid aggregate has a response growing linearly with length, whereas a
finite-persistence chain cannot gain coherent orientational response beyond
its tangent-correlation scale. The infinite-support spinodal reduces to one
scalar equation, and its rigid correction is

```text
rho_c(l_p)
  = rho_0 [1 + (2m_0-1)/l_p + O(l_p^-2)].
```

This is a local isotropic spinodal, not a first-order binodal theorem.

### Proposition 2: ordering drives long-chain enrichment

Near the isotropic state, fixed molecular mass gives

```text
log[rho_l(w)/rho_l(0)]
  = w^2 [I_l-c_lambda l] + O(w^3),

I_l=l chi_l/2,
c_lambda
  = [sum_l l rho_l I_l]/[sum_l l^2 rho_l].
```

Because `chi_l` is strictly increasing, `c_lambda` is a weighted average of
`chi_l/2`. Therefore short classes are depleted and long classes are enriched
across one crossover interval. The mean length obeys

```text
<l>(S)/<l>_0 = 1 + A_frac S^2 + O(S^3),
A_frac > 0.
```

At finite amplitude, coexistence gives the exact length-resolved law

```text
log(rho_l^N/rho_l^I)
  = Delta log Qbar_l - l Delta lambda_eff.
```

If `t_alpha=gamma_alpha-lambda_eff,alpha` is the dominant tail exponent,
then

```text
lim_(l->infinity) l^-1 log(rho_l^N/rho_l^I)
  = t_N-t_I.
```

Hence `t_N-t_I>0` proves eventual nematic enrichment of long chains, provided
both `t_I<0` and `t_N<0`. Exact infinite-length coexistence roots satisfy
these normalizability conditions at every tested endpoint through `l_p=300`.

### Proposition 3: finite flexibility regularizes pointwise, not uniformly

The high-rigidity polar boundary layer gives

```text
rho_N       ~ R l_p^(1/5),
<l>_N       ~ M l_p^(1/2),
delta       ~ D l_p^(-1/2),
1-S_N       ~ C_S l_p^(-4/5),
modal scale ~ l_p^(2/5),
```

where `delta=lambda_eff-gamma_max=-t_N>0`. For every tested finite `l_p`,
`delta` is positive and the exact infinite length sum is normalizable. In the
rigid limit,

```text
delta -> 0,
<l>_N -> infinity,
S_N -> 1.
```

Thus flexibility prevents divergence at each finite persistence length but
does not produce a regular finite annealed rigid-rod binodal. Exact-infinite
roots give a high-window fractionation-ratio power `0.50757`, compared with
the no-fit prediction `1/2`.

These three propositions establish the physical mechanism. The remainder of
this record isolates the exact finite-chain excited-population correction to
the dominant WLC state and the suppression of its leading scalar kernels.

## Exact finite-modal population identity

Let the symmetric finite-modal WLC generator have eigenpairs
`(gamma_i,v_i)`. Let `d` denote the dominant state and define

```text
p_i=(v_i)_0,
x_i=gamma_i-lambda_eff < 0,
T_k=the normalized Legendre Gaunt tensor,
G_ij^(k)=(V^T T_k V)_ij.
```

For aggregate lengths `n>=m`, define

```text
C_m(x)=sum_(n=m)^infinity exp(n x)
      =exp(m x)/(1-exp(x)),

M_m(x)=d C_m(x)/dx,

D_m(x,y)=[C_m(x)-C_m(y)]/(x-y),
D_m(x,x)=M_m(x).
```

After removing the common stacking prefactor, the exact molecular mode
density and normalized ODF coefficient are

```text
N_k=sum_ij p_i p_j D_m(x_i,x_j) G_ij^(k),
M=N_0=sum_i p_i^2 M_m(x_i),
c_k=N_k/M.
```

The dominant-state coefficient is

```text
c_k^(d)=G_dd^(k).
```

Writing excited indices as `a,b`, the exact remainder is

```text
c-c^(d)
  =(B_cross+B_diag+B_excited_cross)/M,

B_cross
  =2 p_d sum_a p_a D_m(x_d,x_a) G_da,

B_diag
  =sum_a p_a^2 M_m(x_a)(G_aa-G_dd),

B_excited_cross
  =2 sum_(a<b) p_a p_b D_m(x_a,x_b) G_ab.
```

### Proof

Split both indices in the double sum for `N_k` into dominant and excited
subspaces. The dominant-dominant block is

```text
p_d^2 M_m(x_d) G_dd.
```

Add and subtract `G_dd` inside every excited diagonal term. The collection of
all diagonal copies of `G_dd` is

```text
G_dd sum_i p_i^2 M_m(x_i)=M G_dd.
```

The two dominant-excited off-diagonal halves are equal by symmetry, as are the
two halves for each excited pair. Subtracting `M G_dd` and dividing by `M`
gives the three blocks above.

The formula is invariant under independent signs `v_i -> -v_i`: each sign
appears once in `p_i` and once in `G_ij`. For `k=0`, `T_0=I`; all off-diagonal
terms vanish and every diagonal `G_ii^(0)=1`, so the exact `P0` remainder is
zero.

## Retained-mode triangle bound and numerical allowances

For the Euclidean norm of the retained normalized Legendre coefficients,
exact arithmetic gives

```text
||c-c^(d)||_2 <= B/M,

B=2|p_d| sum_a |p_a D_da| ||G_da||_2
 +sum_a p_a^2 M_a ||G_aa-G_dd||_2
 +2 sum_(a<b)|p_a p_b D_ab| ||G_ab||_2.
```

The implementation separately reports the exact-identity diagnostics

```text
||T_0-I||_2,
|c_0-1|,
||c_reconstructed-c_population||_2,
||c-c^(d)||_2,
B/M.
```

For binary64 verification, with `eps` the machine epsilon,
`n_state` retained generator states, and `n_mode` retained ODF modes, it uses

```text
T0_budget
  =256 eps max(1,n_state^3) max(1,||T_0||_2),

coefficient_budget
  =256 eps max(1,n_mode n_state^2)
   max(1,||c||_2,||c_reconstructed||_2,||c_d||_2),

triangle_allowance
  =256 eps max(1,n_mode n_state^2)
   max(1,||c||_2,||c_d||_2,B/M).
```

The checks are

```text
||T_0-I||_2 <= T0_budget,
|c_0-1| <= coefficient_budget,
||c_reconstructed-c_population||_2 <= coefficient_budget,
||c-c^(d)||_2 <= B/M + triangle_allowance.
```

These allowances are intentionally independent. A large analytic triangle
bound cannot loosen the `T0` or reconstruction checks. This is a verified
binary64 evaluation of exact identities and an analytic triangle inequality;
it is not a directed-rounding interval certificate.

Near-coincident divided differences use the midpoint derivative when

```text
|x-y| <= sqrt(eps) max(min(|x|,|y|),tiny).
```

Dominant and excited gap diagnostics use scale-aware tolerances. The relevant
rigid-limit spacing is the actual top-two even-sector generator spacing, not
the harmonic zero-point quantity historically named `spectral_gap`.
For excited pairs, the implementation additionally reports

```text
min_i [spacing_i/gap_tolerance_i]
```

and marks the split as near-degenerate exactly when this scale-normalized
ratio is at most one. The separately reported minimum absolute spacing and its
own tolerance remain useful dimensional diagnostics but do not alone decide
the warning.

## Stable two-state population kernels

For `m=1`, write the dominant and first-excited exponents as

```text
x_0=-tau,
x_1=-(tau+g),
tau>0,
g>0.
```

The normalized dominant-excited and excited-diagonal kernels are

```text
R_01
  =D_1(x_0,x_1)/M_1(x_0)
  =(1-exp(-tau))(1-exp(-g))
   /[g(1-exp(-(tau+g)))],

R_11
  =M_1(x_1)/M_1(x_0)
  =exp(-g)
   [(1-exp(-tau))/(1-exp(-(tau+g)))]^2.
```

The implementation evaluates these expressions with `expm1` identities and
stable cross-endpoint logarithms.

The rigid boundary layer supplies the conditional inputs

```text
tau ~ A_tau l_p^(-1/2),
g_even ~ A_g l_p^(-1/5),
A_g=2 A_omega,
A_omega=sqrt(A_curvature)=A_loc.
```

Because `tau/g -> 0`, the population kernels have the no-fit conditional laws

```text
R_01 ~ (A_tau/A_g) l_p^(-3/10),
R_11 ~ (A_tau/A_g)^2 l_p^(-3/5).
```

At the baseline `(beta,J,d)=(1,0,1)`,

```text
A_tau              =1.2651316095998235,
A_omega=A_loc      =1.3744641205051726,
A_g                =2.7489282410103453,
A_tau/A_g          =0.46022722264108107,
(A_tau/A_g)^2      =0.2118090964599232.
```

The powers are conditional kernel laws: they combine previously derived
rigid tail and harmonic even-sector spacing asymptotics. The finite endpoint
powers below are numerical evidence, not a proof of those generator limits.

## Exact-infinite continuation evidence

The authoritative continuation uses

```text
l_p=(10,20,30,50,70,100,150,200,300)
```

with final even-Legendre degrees

```text
(20,24,28,40,42,44,56,58,62).
```

Every row has a converged source root, a normalizable tail, the physical
isotropic-to-nematic pressure crossing, paired modal convergence, a resolved
excited subspace, and status `closed`.

| `l_p` | `L` | `tau` | `g_even` | `R01` | `R11` | leading `R01` | leading `R11` | remainder norm | triangle bound | allowance |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 20 | 0.370016672421 | 1.15835996870 | 0.233885783034 | 0.0489754097829 | 0.230660008555 | 0.0532040395468 | 0.751401290342 | 1.41030723583 | 1.99307954764e-10 |
| 20 | 24 | 0.293396558243 | 1.03723003708 | 0.215115774365 | 0.0423400708273 | 0.187354144693 | 0.0351015755335 | 0.944449618292 | 2.32447146324 | 4.27882461266e-10 |
| 30 | 28 | 0.246765686008 | 0.972165444647 | 0.198525100366 | 0.0364495150068 | 0.165896004860 | 0.0275214844284 | 1.03431491867 | 2.92931645702 | 7.74276637821e-10 |
| 50 | 40 | 0.194384336526 | 0.895648827731 | 0.175805956828 | 0.0289218923286 | 0.142325036054 | 0.0202564158878 | 1.12876230007 | 3.72066602016 | 2.62030195041e-09 |
| 70 | 42 | 0.165030089878 | 0.846949339724 | 0.161217331216 | 0.0244915406572 | 0.128659805877 | 0.0165533456482 | 1.18383800474 | 4.28318627536 | 3.46016585932e-09 |
| 100 | 44 | 0.138355579644 | 0.796590293006 | 0.146647599115 | 0.0204035057498 | 0.115603851596 | 0.0133642505039 | 1.23897966193 | 4.89751888819 | 4.57741707831e-09 |
| 150 | 56 | 0.113052902898 | 0.741109393435 | 0.131444762724 | 0.0165081724768 | 0.102363452688 | 0.0104782764463 | 1.30017058716 | 5.63511817168 | 1.08305844057e-08 |
| 200 | 58 | 0.0979259984538 | 0.703123014088 | 0.121554737752 | 0.0141815807283 | 0.0938995054871 | 0.00881711713073 | 1.34319624726 | 6.16574813836 | 1.34796014449e-08 |
| 300 | 62 | 0.0800803307866 | 0.652028292494 | 0.108912192641 | 0.0114504034022 | 0.0831449597454 | 0.00691308433106 | 1.40049586958 | 6.74018238310 | 1.92444042047e-08 |

The endpoint effective powers from `l_p=10` to `300` are

```text
tau     -0.449993819168,
g_even  -0.168961822781,
R01     -0.224712305183,
R11     -0.427288747722.
```

They move in the direction of the conditional values `-1/2`, `-1/5`,
`-3/10`, and `-3/5`, but the continuation is still preasymptotic.

## Fixed smooth modes versus the growing boundary layer

The scalar population kernels decrease over the continuation:

```text
R01: 0.2339 -> 0.1089,
R11: 0.0490 -> 0.01145.
```

The all-retained-mode coefficient norm does not decrease:

```text
||c-c_d||_2: 0.7514 -> 1.4005,
triangle bound: 1.4103 -> 6.7402.
```

There is no contradiction. The scalar kernels describe suppression of each
fixed spectral population channel. The angular boundary layer narrows as
`l_p` grows and requires a modal cutoff of order `l_p^(2/5)`. A norm over that
growing set resolves progressively finer angular structure and need not
vanish. Fixed smooth observables may obtain additional localization and Gaunt-
coefficient suppression that is absent from the raw all-mode norm.

Therefore the present result does not prove

```text
||f_annealed-f_dominant|| -> 0
```

uniformly along the growing-cutoff rigid limit. It proves the exact finite-
modal decomposition, binary64 closure at each checked endpoint, and
conditional suppression laws for the leading scalar population kernels.

## Minimum publishable result

The compact contribution supported by the repository is:

1. The annealed WLC isotropic spinodal is an exact scalar susceptibility
   condition, and finite persistence saturates the long-chain response.
2. Ordering produces a strictly positive weak-order mean-length response and
   an exact finite-amplitude coexistence ratio whose tail predicts long-chain
   nematic enrichment.
3. Exact-infinite coexistence roots remain normalizable for every tested
   finite `l_p`, while the rigid boundary layer yields
   `<l>_N~l_p^(1/2)` and a closing tail gap.
4. The annealed finite-chain spectral-population correction has an exact
   dominant/excited decomposition. Its leading scalar kernels obey conditional
   no-fit powers `-3/10` and `-3/5`.
5. The growing all-mode remainder is evidence consistent with a nonuniform
   rigid/modal boundary layer; it does not establish noncommutation of the
   exact limits. The dominant-state shape and uniform ODF convergence remain
   separate open problems.

This is a mechanism and asymptotic theory for annealed axisymmetric WLC fluids,
not a complete chromonic material model.

## Reproduction and runtime boundary

Authoritative Task 5 evidence used

```text
Python 3.11.15
NumPy 2.4.4
pytest 9.0.3
```

The system Python 3.9.6 / NumPy 2.0.2 runtime twice lost the ordered branch at
`l_p=300`, degree 60, while the same code and fixture passed under the
authoritative runtime. This is recorded as a numerical-backend reproducibility
boundary, not as a reason to alter the physical equations or continuation
schedule.

Reproduction commands are

```bash
PYTHONPATH=src:. python scripts/check_chapter5_wlc_population_remainder.py \
  --mode smoke

PYTHONPATH=src:. python scripts/check_chapter5_wlc_population_remainder.py \
  --mode full
```

Smoke mode intentionally reports

```text
full_continuation=SKIPPED/NOT RUN
```

and makes no endpoint-evidence claim. Full mode requires the returned
continuation schedule to equal the authoritative nine-point schedule and
fails closed if any source, tail, crossing, modal, degeneracy, reconstruction,
or provenance gate fails.

## Next theorem, not another mechanism scan

The next unresolved analytic object is the second term

```text
||f_dominant-f_heat||.
```

A defensible route is a Rayleigh-residual or nonlinear boundary-layer estimate
for the dominant WLC eigenfunction, followed by stability propagation through
the coexistence map. Until that is done, the main Chapter 5 result should be
stated as finite-persistence regularization plus a singular rigid limit, with
an exact finite-modal population decomposition, not as a uniform full-ODF
convergence theorem.

## Fresh verification

Executed from the repository root with Python 3.11.15, NumPy 2.4.4, and
pytest 9.0.3:

```text
python -m py_compile
  [shared infinite kernels, population remainder, both checkers,
   and all focused/adjacent test modules]
exit 0

PYTHONPATH=src:. python -m pytest -q
  tests/test_chapter5_wlc_population_remainder.py
  tests/test_chapter5_wlc_infinite.py
  tests/test_chapter5_wlc_rigid_asymptotics.py
  tests/test_chapter5_wlc_infinite_rigid.py
  tests/test_chapter5_wlc_infinite_fractionation.py
158 passed in 207.36s

PYTHONPATH=src:. python
  scripts/check_chapter5_wlc_population_remainder.py --mode smoke
exit 0; full_continuation=SKIPPED/NOT RUN

PYTHONPATH=src:. python
  scripts/check_chapter5_wlc_population_remainder.py --mode full
exit 0; nine endpoint rows closed;
check=passed: full endpoint evidence closed

git diff --check --
  research_log/2026-07-14-chapter5-wlc-population-remainder.md
  docs/superpowers/plans/2026-07-14-chapter5-wlc-population-remainder.md
exit 0
```
