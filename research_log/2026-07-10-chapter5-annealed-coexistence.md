# Chapter 5 Annealed Equilibrium-Polymerization Coexistence

## Question

The previous derivative-consistent Chapter 5 binodal treated every aggregate
length as a separately conserved species. The thesis itself does not impose
that constraint. PDF pages 125-128 vary `n_I,l` and `n_N,l` under one molecular
constraint,

```text
sum_l l (n_I,l + n_N,l) = N,
```

with one multiplier `lambda_1`. This pass solves that annealed equilibrium-
polymerization problem and tests whether its infinite aggregate-length tail is
normalizable.

## Annealed Closure

Use the verified phase functional

```text
beta f =
    sum_l rho_l [log rho_l - 1 + beta J]
  + sum_l rho_l integral f_l log f_l dmu
  + d sum_l,m rho_l rho_m l m b_lm.
```

ODF minimization gives

```text
f_l(mu) = exp[-2 d rho_mol l H(mu)] / Z_l,
Z_l = integral exp[-2 d rho_mol l H(mu)] dmu.
```

At the stationary ODF,

```text
beta mu_l = log rho_l + beta J - log Z_l.
```

The one molecular constraint requires

```text
beta mu_l + beta lambda_1 l = 0,
```

so the length distribution is an output,

```text
rho_l = exp[-beta J - beta lambda_1 l] Z_l[H].
```

At fixed molecular density the unknowns are the angular field and one scalar,

```text
(H(mu_1), ..., H(mu_M), beta lambda_1).
```

The residual contains the field definition and molecular mass constraint. I-N
coexistence then requires only

```text
lambda_I(rho_I) = lambda_N(rho_N),
Pi_I(rho_I) = Pi_N(rho_N).
```

The implementation eliminates `rho_I` with the first, monotone equation and
solves a one-dimensional pressure root along the ordered nematic branch. This
avoids the branch switching seen with a direct two-density Newton solve.

## Monodisperse Normalization

For `Lmax = 1`, a 24-point polar grid and 64-point azimuthal quadrature give

```text
rho_I = 4.18839534827,
rho_N = 5.33612935673,
S_N   = 0.792401704377,
max thermodynamic residual = 6.07e-5.
```

This agrees with the independent derivative-consistent monodisperse root
`(4.18916281590, 5.33674477185)` within the stated low-resolution tolerance.

## Length-Cutoff Continuation

Run:

```text
PYTHONPATH=src:. python -W error::RuntimeWarning \
  scripts/check_chapter5_annealed_coexistence.py
```

For `beta J = 0`, `d = 1`, `(N_mu,N_phi) = (24,64)`:

```text
Lmax  rho_I     rho_N     <l>_I   <l>_N   w_N(Lmax)  tau_I     tau_N
1     4.18840   5.33613   1.0000   1.0000   1.0000     1.43232    4.54082
2     2.46808   3.42872   1.4705   1.7229   0.8392    -0.11804    1.86813
3     1.93259   2.99323   1.6682   2.3124   0.6825    -0.51981    1.16324
4     1.66539   2.95299   1.7428   2.9207   0.5889    -0.68217    0.87617
6     1.39273   3.24331   1.7537   4.2897   0.4910    -0.81069    0.59626
8     1.25668   3.38588   1.7223   5.5385   0.4021    -0.86253    0.40864
10    1.17988   3.42853   1.6949   6.6321   0.3264    -0.89048    0.28833
12    1.13265   3.44496   1.6757   7.6108   0.2670    -0.90803    0.20957
16    1.08008   3.46107   1.6533   9.2990   0.1850    -0.92850    0.11683
20    1.05309   3.47449   1.6415  10.7031   0.1339    -0.93953    0.06634
```

Every finite root in this sequence closes below `1e-4` and remains strongly
ordered. At `Lmax = 20`, `S_max = 0.99279`.

## Infinite-Tail Criterion

For a regular strongly aligned field,

```text
Z_l ~ C l^(-1) exp[-2 d rho_N H_min l].
```

Define

```text
tau_alpha = -beta lambda_alpha - 2 d rho_alpha H_min,alpha.
```

The aggregate and molecular sums require `tau_alpha < 0`. The isotropic tail
becomes normalizable from `Lmax = 2` onward, but the nematic tail remains
positive at every cutoff through 20. It approaches zero from above while the
nematic mean length grows with the cutoff and the newly admitted terminal
length still contains `13.4%` of all nematic molecules at `Lmax = 20`.

This is a cutoff-controlled polymerization singularity, not a slowly converged
finite mean length.

## Angular Qualification

At `Lmax = 12`, angular refinement gives

```text
(N_mu,N_phi)  rho_I    rho_N    <l>_N   tau_N    S_max
(16,32)       1.1681   2.9058   6.4629   0.1082   0.9841
(24,64)       1.1327   3.4450   7.6108   0.2096   0.9926
(32,96)       1.1169   3.8682   8.2706   0.2771   0.9957
(40,128)      1.1090   4.2060   8.6841   0.3268   0.9971
(48,192)      1.1049   4.4755   8.9578   0.3651   0.9978
```

The sign `tau_N > 0` is robust and becomes more positive under refinement. The
precise nematic density and tail exponent are not yet angularly converged
because the longest-chain ODF develops a narrow boundary layer near the
director. A transformed angular grid or analytic strong-order asymptotics is
needed for precision values, but not for the qualitative non-normalizability
verdict.

## Theory Conclusion

The Chapter 5 equations are now separated into two physically distinct models:

1. `chapter5_binodal.py` is a quenched-polydisperse benchmark with one conserved
   density per retained length.
2. `chapter5_annealed.py` is the thesis equilibrium-polymerization model with
   one conserved molecular density and one `lambda_1`.

The annealed finite-cutoff theory has genuine ordered I-N coexistence roots and
strong length fractionation. However, the perfectly rigid infinite-length model
does not produce a normalizable nematic coexistence distribution for the tested
canonical parameters. It approaches a polymerization singularity with
`tau_N -> 0+` and diverging nematic mean length.

This agrees qualitatively with the rigid-chain limit discussed by Wensink,
*Polymeric nematics of associating rods* (2019), where finite persistence length
or polymerization inhibitors curb otherwise unbounded aggregate growth.

The next physical closure is therefore finite persistence length, end capping,
or another derived self-limiting assembly mechanism. It should be added inside
the same annealed free energy, not as a fitted pressure offset or a
phase-independent linear length penalty.

## Verification

```text
PYTHONPATH=src:. pytest -q \
  tests/test_chapter5_annealed.py tests/test_chapter5_binodal.py \
  -W error::RuntimeWarning

22 passed
```
