# Chapter 6 Effective Excluded-Cell Bridge

## Question

Chapter 6 derives the less-dilute aligned-cylinder entropy with

```text
g(L) = 2L - 1.
```

Chapter 10 then asks how to handle cylinders that are not all aligned. The
previous ODF-averaged Onsager closure gives the continuous angular excluded
volume

```text
Vbar_ex[f] =
  integral integral f(Omega) f(Omega')
    2 L^2 D |sin gamma| dOmega dOmega'.
```

The missing bridge is to keep the Chapter 6 aligned lattice count and add the
orientation-dependent excess cell count:

```text
g_eff[f] = g_parallel_lattice(L) + Delta g_orientation[f]

g_parallel_lattice(L) = 2L - 1

Delta g_orientation[f] = Vbar_ex[f] / v_cell.
```

This avoids the incorrect identification

```text
2 L^2 D |sin gamma| == 2L - 1.
```

The first term is the aligned finite-cell occupancy count from Chapter 6. The
second term is the continuous Onsager angular correction converted into
solvent-cell units.

## Implemented Object

The new bridge is:

```text
chapter6_effective_excluded_cell_entropy_bridge(...)
```

It returns:

```text
parallel_lattice_excluded_cells = 2L - 1
angular_excluded_cell_contribution = Vbar_ex[f] / v_cell
effective_excluded_cells = parallel_lattice + angular
```

and inserts `effective_excluded_cells` into the Chapter 6 less-dilute entropy:

```text
Delta S_mix / kB =
  -N ln[N / (N L + N_s)]
  - [(N L + N_s - N g_eff) / g_eff]
    ln[(N L + N_s - N g_eff) / (N L + N_s)].
```

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter6_effective_excluded_cell_bridge.py
```

## Result

For `L = 3`, `D = 0.2`, `N = 2`, `N_s = 100`, and `v_cell = 1`:

```text
isotropic:
  g_parallel = 5
  Delta g_orientation ~= 2.82743
  g_eff ~= 7.82743

strongly aligned:
  g_parallel = 5
  Delta g_orientation ~= 0.11825
  g_eff ~= 5.11825
```

Thus the aligned Chapter 6 count is recovered as the ODF sharpens, while the
isotropic state gains the expected Onsager angular excluded-cell contribution.

## Interpretation

This is a tighter answer to the Chapter 6 entropy problem than the earlier
second-virial-only closure:

```text
F = F_length_mix + F_orient + F_excluded
```

The new bridge says how the less-dilute Chapter 6 combinatorial entropy can
inherit the same ODF dependence:

```text
F_mix,less-dilute[f] = -T Delta S_mix(g_eff[f]).
```

It still leaves a real modeling choice:

```text
v_cell
```

must be calibrated from the solvent/cylinder lattice convention or from a
finite-cylinder excluded volume. But the mathematical bridge is now explicit
and testable.

## Thermodynamic Derivative

The bridge now also has a fixed-solvent thermodynamic ledger:

```text
chapter6_effective_excluded_cell_thermodynamic_bridge(...)
```

It defines

```text
beta F = - Delta S_mix(g_eff[f]) / kB
```

and differentiates with respect to the cylinder count at fixed solvent-cell
count, fixed ODF, and fixed `g_eff`:

```text
mu_cyl / kBT = partial(beta F) / partial N

Pi_proxy / kBT = N mu_cyl / kBT - beta F.
```

The analytic `mu_cyl` is checked against a centered finite difference in
`tests/test_chapter6_entropy.py`. This is the first `F -> mu, Pi` interface for
the Chapter 6 effective-cell entropy. The remaining theory step is to lift this
from one cylinder count to a length-resolved mixture:

```text
rho_l, f_l(Omega) -> mu_l, Pi
```

including the derivative of `g_eff[f_l]` with respect to both density and ODF.

## Length-Resolved Mixture Ledger

The bridge has now been lifted one step toward the Chapter 5/6 coexistence
interface. For a common ODF, each retained length gets

```text
g_l[f] = 2 L_l - 1 + 2 L_l^2 D <|sin gamma|>_f / v_cell.
```

For counts `N_l`, define

```text
M = N_s + sum_l N_l L_l
G = sum_l N_l g_l
gbar = G / sum_l N_l.
```

The working polydisperse less-dilute entropy is

```text
Delta S_mix / kB =
  - sum_l N_l ln(N_l / M)
  - [(M - G) / gbar] ln[(M - G) / M].
```

This reduces exactly to the one-length bridge when only one `L_l` is retained.
The analytic derivatives

```text
mu_l / kBT = partial(beta F) / partial N_l
Pi_proxy / kBT = sum_l N_l mu_l / kBT - beta F
```

are checked in two ways:

1. one retained length matches `chapter6_effective_excluded_cell_thermodynamic_bridge`;
2. two retained lengths match centered finite differences species by species.

This gives the first length-resolved `mu_l` vector for the Chapter 6
effective-cell entropy. The remaining limitation is explicit: cross-length
pair excluded cells are represented by species-specific `g_l[f]`, not yet by a
full `g_lm[f_l, f_m]` pair matrix. That pair-matrix lift is the next step
before using this term as the final Chapter 6 binodal free energy.

## Pair-Matrix Lift

The effective-cell entropy now has the cross-length pair matrix:

```text
g_lm[f_l, f_m] =
  L_l + L_m - 1
  + 2 L_l L_m D <|sin gamma|>_{lm} / v_cell.
```

The diagonal recovers the one-length Chapter 6 count:

```text
g_ll = 2 L_l - 1 + 2 L_l^2 D <|sin gamma|>_{ll} / v_cell.
```

For counts `N_l`, the pair-averaged excluded cell count is

```text
G_pair = (N^T g N) / sum_l N_l
gbar_pair = G_pair / sum_l N_l.
```

The same less-dilute entropy form is then used with `G_pair`, producing a
length-resolved thermodynamic ledger:

```text
chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state(...)

mu_l / kBT = partial(beta F_pair) / partial N_l
Pi_proxy / kBT = sum_l N_l mu_l / kBT - beta F_pair.
```

Verification:

1. the one-length case exactly matches the monodisperse thermodynamic bridge;
2. for two lengths with different ODFs, the `g_lm` matrix is symmetric;
3. analytic `mu_l` matches centered finite differences species by species.

This closes the mathematical bridge from Chapter 6 aligned entropy to an
arbitrary-orientation, length-resolved effective-cell free energy. The next
task is no longer deriving `g_lm`; it is inserting this `F_pair -> mu_l, Pi`
ledger into the cloud/shadow and parent-binodal residuals.

## Pair-Matrix Phase Residual

The pair-matrix thermodynamic ledger is now inserted into the same residual
shape used by the existing Chapter 6 two-phase calculations:

```text
chapter6_effective_excluded_cell_pair_matrix_phase_residual(
  isotropic_pair_state,
  nematic_pair_state,
)
```

It returns:

```text
mu_l^N - mu_l^I
Pi_N - Pi_I
<L>_N / <L>_I
```

with the same `Chapter6LengthDependentCylinderPhaseResidual` fields used by
the earlier length-dependent cylinder ledger. Verification:

1. identical pair-matrix states give zero chemical-potential residual, zero
   pressure residual, and fractionation ratio `1`;
2. distinct isotropic/nematic pair-matrix states report residuals exactly equal
   to `mu_l^N - mu_l^I` and `Pi_N - Pi_I`.

This is not yet a cloud/shadow root solve. It is the residual surface that the
root solve should use next.

## Pair-Matrix Cloud/Shadow Root Scaffold

The pair-matrix residual surface is now promoted to a fixed-ODF cloud/shadow
root scaffold:

```text
solve_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_root(...)
```

The unknowns are

```text
log cloud_total_count
log shadow_count_l for each retained length
```

with the cloud composition constrained by the parent fractions:

```text
N_l^cloud = N_cloud parent_fraction_l.
```

For each trial state, the solver builds two
`chapter6_effective_excluded_cell_pair_matrix_thermodynamic_state(...)`
objects and solves the fixed-ODF coexistence residual

```text
Pi_shadow - Pi_cloud
mu_l^shadow - mu_l^cloud.
```

This is intentionally narrower than the Chapter 6 length-dependent ODF root:
the ODFs are fixed inputs.  The purpose is to prove that the arbitrary-
orientation effective-cell entropy can enter the same two-phase `F -> mu_l, Pi`
interface as Chapter 5 and the second-virial Chapter 6 ledger.

Verification:

```text
1. identical one-length cloud/shadow pair-matrix states return zero residual,
   equal counts, fractionation ratio 1, and converged=True;
2. a two-length fixed-ODF nontrivial initial state produces a smaller residual
   norm after the root iteration while preserving positive cloud/shadow counts.
```

The remaining theory step is to couple this scaffold to ODF stationarity or a
controlled cloud/shadow continuation.  Until then it should be described as a
fixed-ODF arbitrary-orientation entropy root scaffold, not a complete Chapter 6
binodal.

## Pair-Matrix ODF Variational Derivative

The pair-matrix entropy now also exposes the missing ODF stationarity
diagnostic:

```text
chapter6_effective_excluded_cell_pair_matrix_variational_derivative(...)
```

For fixed counts, solvent cells, and lengths, the ODF dependence enters through

```text
Q[f] = n^T g[f] n
```

where

```text
g_lm[f_l, f_m] =
  L_l + L_m - 1
  + 2 L_l L_m D <|sin gamma|>_lm / v_cell.
```

The derivative computes

```text
dF/df_l =
  (dF/dQ) (dQ/df_l)
```

and returns normalized Euler fields plus gauge-subtracted stationarity
residuals for each retained length.

Verification:

```text
test_chapter6_effective_cell_pair_matrix_variational_derivative_matches_finite_difference
```

perturbs one length distribution by a zero-mean `P2(mu)` mode and checks that
the analytic Euler field predicts the centered finite-difference change in the
pair-matrix free energy.

This closes the next mathematical interface needed for an ODF-coupled
pair-matrix cloud/shadow root.  The next residual evaluator now concatenates

```text
Pi_shadow - Pi_cloud
mu_l^shadow - mu_l^cloud
ODF stationarity residuals
```

## ODF-Coupled Pair-Matrix Residual Vector

The pair-matrix bridge now has the combined residual evaluator:

```text
evaluate_chapter6_effective_excluded_cell_pair_matrix_coupled_residual(...)
```

For prescribed cloud/shadow counts and prescribed cloud/shadow ODFs, it builds

```text
cloud pair-matrix thermodynamic state
shadow pair-matrix thermodynamic state
cloud ODF variational derivative
shadow ODF variational derivative
phase residual: Pi_shadow - Pi_cloud, mu_l^shadow - mu_l^cloud
```

and returns one residual vector ordered as

```text
[
  Pi_shadow - Pi_cloud,
  mu_l^shadow - mu_l^cloud,
  cloud ODF stationarity residuals,
  shadow ODF stationarity residuals,
].
```

Verification:

```text
test_chapter6_effective_cell_pair_matrix_coupled_residual_concatenates_phase_and_odf_terms
test_chapter6_effective_cell_pair_matrix_coupled_residual_vector_order_is_explicit
```

The first test checks that an identical one-length uniform cloud/shadow state
has zero phase residual and only quadrature-level ODF stationarity error.  The
second test fixes the vector ordering on a nontrivial two-length state.

This is now the correct equation object for an ODF-coupled pair-matrix
cloud/shadow solver.  It is still not itself a complete coexistence solve,
because no nonlinear step updates the ODF degrees of freedom yet.

## Fixed-Count Pair-Matrix ODF Descent

The pair-matrix effective-cell ODFs now have a fixed-count relaxation step:

```text
chapter6_effective_excluded_cell_pair_matrix_natural_iteration_step(...)
```

Despite the name, the update is implemented as a constrained Euler-residual
descent step rather than as a Boltzmann fixed-point map:

```text
f_l,new = normalize[f_l - damping * R_l]

R_l = dF/df_l - <dF/df_l>_{f_l}.
```

This choice is deliberate.  For the effective-cell entropy alone, a direct
Boltzmann map can reduce the stationarity norm while increasing the actual
pair-matrix free energy.  The residual-descent step instead follows the
finite-difference-verified Euler field and is tested to lower
`free_energy_over_kbt` at fixed counts and lengths.

The repeated fixed-count relaxation is:

```text
solve_chapter6_effective_excluded_cell_pair_matrix_odf(...)
```

It records

```text
free_energy_history
stationarity_residual_history
step_residual_history
```

and keeps all retained ODFs normalized.  The current acceptance test checks
monotone free-energy decrease over a finite number of steps.

This gives the ODF-update component needed by a future counts+ODF cloud/shadow
root.  It still does not solve the full two-phase problem, because pressure and
chemical-potential equality have not yet been iterated together with this ODF
relaxation.

## One Alternating Counts and ODF Step

The first counts+ODF bridge is now explicit:

```text
iterate_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_once(...)
```

It performs one conservative alternating pass:

```text
1. evaluate the initial coupled residual;
2. solve the fixed-ODF cloud/shadow count root;
3. evaluate the coupled residual at that count root;
4. relax the cloud and shadow ODFs at the new fixed counts;
5. evaluate the relaxed coupled residual.
```

The returned object keeps all intermediate evidence:

```text
initial coupled residual
fixed-ODF cloud/shadow root
root coupled residual
cloud fixed-count ODF descent result
shadow fixed-count ODF descent result
relaxed coupled residual
```

The acceptance test checks that the fixed-ODF root improves the phase residual,
that ODF relaxation does not raise the cloud free energy and lowers the
nontrivial shadow free energy, and that the relaxed cloud/shadow ODFs remain
normalized.

This is not yet a full nonlinear solver.  It is the first auditable bridge
between the two halves of the Chapter 6 arbitrary-orientation theory: phase
count coexistence and ODF stationarity.
