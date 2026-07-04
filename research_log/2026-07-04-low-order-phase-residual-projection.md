# Low-Order Phase Residual Projection

## Question

The pressure-matched phase residual still reports one mismatch value for every
aggregate length:

```text
Delta mu_l^matched
```

A first coexistence root solve should not start with every length as an unknown.
The smaller next target is to compress the length-resolved mismatch into low
moments. The first projection uses:

```text
Delta mu_l^matched ~= a_0 + a_1 l
```

The coefficients `(a_0, a_1)` become a finite-dimensional target for later
parameter/root searches.

## Checks

The automated tests verify:

- an exactly affine mismatch is reconstructed with near-zero residual,
- a pressure-matched residual can be projected onto the basis `(1, l)`,
- non-affine length dependence leaves a nonzero reconstruction residual.

## Result

Command:

```bash
PYTHONPATH=src python3 scripts/check_phase_diagnostics.py
```

Output:

```text
low_order_projection
basis   coefficient
1       0.000000066018
l       1.807928527733
max_reconstruction_residual     6.703974264610e-09
```

## Interpretation

For the current reduced isotropic baseline and coupled nematic fixed point, the
pressure-matched chemical-potential mismatch is almost exactly linear in length.
That is useful because it says the next finite-dimensional solve can first aim
at the linear coefficient rather than fitting all length bins independently.

The next root-solve scaffold should expose one or two physically meaningful
control variables and track how these projection coefficients move. Candidate
controls include:

```text
J_eff shift
concentration c
phase pressure scale
length-distribution lambda shift
```

This remains a scaffold, not a binodal calculation: true coexistence still
requires chemical-potential equality, osmotic-pressure equality, and global
mass conservation together.
