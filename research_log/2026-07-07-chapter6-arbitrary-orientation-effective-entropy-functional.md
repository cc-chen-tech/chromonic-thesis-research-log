# Chapter 6 arbitrary-orientation effective entropy functional

## Purpose

Chapter 6 derives a less-dilute mixing entropy for aligned rigid cylinders.
The unresolved step is how to write the same entropy when cylinders have an
orientation distribution `f(theta)`.

This note records the formula-level closure used by the code:

```text
g_eff[f] = g_parallel(L) + Delta g_angle[f],
g_parallel(L) = 2L - 1,
Delta g_angle[f] = <V_excl(Omega,Omega')>_f / v_s,
```

with the orientational entropy kept as a separate free-energy term.

## Functional

The positional part uses the Chapter 6 less-dilute entropy with `g_eff[f]`:

```text
S_pos[g_eff]/kB
  = -N log(N/M)
    - [(M - N g_eff) / g_eff] log[(M - N g_eff) / M].
```

The full arbitrary-orientation entropy is then

```text
S/kB = S_pos[g_eff[f]]/kB - N int f log f.
```

Equivalently, the free energy is

```text
F/kBT = -S_pos[g_eff[f]]/kB + N int f log f.
```

This separates the two effects that are mixed together if one simply inserts
an angular excluded volume into the aligned formula:

1. orientational alignment lowers angular excluded cells;
2. orientational alignment costs `N int f log f`.

## Diagnostic

Script:

```text
PYTHONPATH=src:. python scripts/check_chapter6_arbitrary_orientation_effective_entropy_functional.py
```

Output:

```text
chapter6_arbitrary_orientation_effective_entropy_functional
closure_kind=chapter6_g_eff_arbitrary_orientation_entropy
entropy_formula=S/kB = S_pos[g_eff[f]]/kB - N int f log f
free_energy_formula=F/kBT = -S_pos[g_eff[f]]/kB + N int f log f
limit_statement=isotropic adds pi/4 angular cells; aligned recovers Chapter 6 positional entropy
[isotropic]
effective_excluded_cells=7.82743252579
parallel_lattice_excluded_cells=5
angular_excluded_cell_contribution=2.82743252579
positional_mixing_entropy_over_kb=9.78503620073
orientational_free_energy_over_kbt=0
total_entropy_over_kb=9.78503620073
total_free_energy_over_kbt=-9.78503620073
aligned_positional_entropy_error=0.0580929571445
[nematic_kappa_8]
effective_excluded_cells=6.30734066511
parallel_lattice_excluded_cells=5
angular_excluded_cell_contribution=1.30734066511
positional_mixing_entropy_over_kb=9.8165538532
orientational_free_energy_over_kbt=4.15048517909
total_entropy_over_kb=5.66606867412
total_free_energy_over_kbt=-5.66606867412
aligned_positional_entropy_error=0.0265753046699
[aligned_kappa_960]
effective_excluded_cells=5.11825013769
parallel_lattice_excluded_cells=5
angular_excluded_cell_contribution=0.118250137687
positional_mixing_entropy_over_kb=9.84074503217
orientational_free_energy_over_kbt=13.9289952095
total_entropy_over_kb=-4.08825017735
total_free_energy_over_kbt=4.08825017735
aligned_positional_entropy_error=0.00238412570253
```

## Interpretation

The ledger gives the intended limiting behavior:

- isotropic ODF: `int f log f = 0`, and the angular excluded-cell contribution
  is the Onsager isotropic value;
- nematic ODF: angular excluded cells decrease while orientational free energy
  increases;
- strongly aligned ODF: the positional entropy approaches the original aligned
  Chapter 6 entropy, while the explicit orientational free-energy term records
  the cost of approximating a delta-like ODF.

This is not yet the final Chapter 6 cloud-shadow binodal. It is the clean
single-phase arbitrary-orientation entropy functional that the existing
pair-matrix thermodynamic and stationarity machinery can build on.
