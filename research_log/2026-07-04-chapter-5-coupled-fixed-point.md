# Chapter 5 Coupled Length-ODF Fixed Point

## Question

The previous step computed one orientational feedback pass:

```text
fixed n_l -> solve f_l(mu) -> compute H(mu) -> log Z_l -> update lambda_1 and n_l
```

This still did not solve the Chapter 5 self-consistency problem because the new
length distribution was not fed back into the ODF equations. The next target is
the first closed outer loop:

```text
n_l -> w_l = l n_l / sum_j j n_j
    -> solve f_l(mu)
    -> H(mu)
    -> log Z_l
    -> solve lambda_1 and update n_l
```

## Implementation

The new `chromonic.coupled.solve_chapter5_coupled_fixed_point` routine uses:

- a finite length grid `l = 1 ... Lmax`,
- a Gauss-Legendre angular grid over `mu = cos(theta) in [0, 1]`,
- the length-dependent Onsager natural iteration for fixed molecular weights,
- orientational partition factors
  `log Z_l = log integral exp[-2 c l H(mu)] dmu`,
- a damped outer update of aggregate counts.

The outer residual is the maximum change in molecular length weights. This is a
practical first residual for fractionation because it directly measures the
object that couples the length distribution back into `H(mu)`.

## Checks

The automated test verifies that the coupled solver:

- conserves total molecules,
- normalizes every `f_l(mu)`,
- records `lambda_1`, average length, residual, and order-parameter histories,
- reaches the tested outer tolerance on a small grid.

## Result

Command:

```bash
PYTHONPATH=src python3 scripts/check_chapter5_odf_basics.py
```

Output:

```text
coupled_length_odf_fixed_point
converged       outer_iterations        final_outer_residual   final_inner_residual
True    28      7.364150400591e-09      8.565280040784e-09

lambda_1        average_length  total_aggregates
-1.736629005700 3.905254526744  256.065255965212

length  log_Z_l          aggregate_count final_S_l
1       -2.724334420109  23.517079551013 0.448532132124
2       -4.564309995280  21.208040394831 0.775592776143
3       -5.894360464241  31.847500137360 0.890172184161
4       -7.015448041084  58.938840162796 0.931065390470
5       -8.036481235866  120.553795719212        0.950332929064
```

## Interpretation

This closes the first single-phase Chapter 5 loop numerically. It does not yet
prove the I-N coexistence conditions, and it does not include Parsons-Lee,
solvent, salt, or crowding corrections. But it turns the thesis's unresolved
`H(theta)` / `lambda_1` coupling into an executable fixed-point problem.

The next mathematical target is to wrap this single nematic-phase solver in a
two-phase coexistence calculation:

```text
isotropic n_l <-> nematic n_l, f_l(mu)
subject to chemical-potential equality, osmotic-pressure equality,
and global molecule conservation.
```
