# Chapter 5 Residual Variant Audit

## Question

Chapter 5 gives two nearby forms of the self-consistent `H(theta)` equation.
The definition of `H` contains a length factor in the source:

```text
H(Omega) =
  sum_l (n_l / N_m) l
    integral f_l(Omega') k(Omega, Omega') dOmega'.
```

But the final printed quotient for the self-consistent equation appears to
omit that leading `l` in the numerator.

This audit keeps both possibilities executable:

```text
definition variant:
  numerator has l exp[-lambda l]

printed variant:
  numerator has exp[-lambda l]
```

The scalar normalization and length law are kept identical in both variants.

## Implementation

Added `field_update_convention` to
`evaluate_chapter5_single_phase_residual(...)`:

```text
field_update_convention = "definition"  # default
field_update_convention = "printed"     # literal printed quotient
```

Added:

```text
diagnose_chapter5_single_phase_residual_variants(...)
```

which evaluates both residuals on the same field and `beta lambda_1`.

The default remains the definition-consistent residual, so existing solvers and
modal roots keep their previous physical interpretation.

## Numerical Check

Command:

```bash
PYTHONPATH=src python3 scripts/check_chapter5_residual_variants.py
```

Output:

```text
chapter5_residual_variant_comparison
definition=H source includes length factor l
printed=literal printed final quotient omits that l

isotropic_branch
d_rho=0.8
beta_lambda_1=-1.21401763781
definition_max_field_residual=1.74452852297e-06
printed_max_field_residual=0.536696300629
max_field_update_difference=0.536695165355
scalar_residual_difference=0

nematic_modal_branch
d_rho=4.95014724307
beta_lambda_1=-5.22175773936
definition_max_field_residual=4.0929430456e-07
printed_max_field_residual=0.0529100799929
max_field_update_difference=0.0529103457526
scalar_residual_difference=0
```

## Interpretation

The definition-consistent residual is closed on both tested states. The literal
printed quotient is not. Its field residual is large even on the isotropic
branch, where the definition-consistent residual is already at quadrature
tolerance.

This supports treating the missing numerator `l` as a thesis print/derivation
slip rather than as the physical Chapter 5 equation.

## Consequence for Next Work

Use the definition-consistent residual as the default single-phase backend:

```text
R_def(H, beta lambda_1) = 0.
```

Keep the printed variant only as an erratum/regression diagnostic:

```text
R_txt(H, beta lambda_1) != 0 on the solved R_def branch.
```

The next formula-level task is the `P_2` linearization of `R_def`, followed by
using the modal nonlinear root as the backend inside the length-resolved I-N
binodal root.
