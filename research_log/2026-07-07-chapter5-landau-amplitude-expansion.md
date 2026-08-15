# Chapter 5 Landau Amplitude Expansion

## Question

The full Chapter 5 Onsager self-consistency equation has the nonlinear form

```text
H(theta) = normalization * exp[-rho * integral K(theta,theta') H(theta') dtheta']
```

so a closed analytic formula for the complete nematic `H(theta)` is not
expected. The theory-first target is therefore more modest and more useful:
keep the analytic `P_2` instability, then reduce the nearby nonlinear branch
to a Landau amplitude equation.

## Reduction

Let

```text
epsilon = d_rho / d_rho_c - 1
A       = c_2
```

where `c_2` is the `P_2` field coefficient from the finite modal residual

```text
R_def(c_0,c_2,c_4,c_6,beta lambda_1) = 0.
```

The nonzero branch is summarized in two equivalent local forms:

```text
A(epsilon) ~= a1 epsilon + a2 epsilon^2
epsilon    ~= b1 A + b2 A^2
```

The second relation is the divided nonzero-branch version of a Landau amplitude
residual

```text
0 = alpha epsilon A + beta A^2 + gamma A^3 + ...
```

with the overall scale fixed by using `epsilon` as the control parameter.

## Implementation

Added:

```text
Chapter5LandauAmplitudeDiagnostic
diagnose_chapter5_landau_amplitude_expansion(...)
scripts/check_chapter5_landau_amplitude_expansion.py
```

The diagnostic reuses the already tested near-critical modal roots. It does
not introduce a second single-phase solver.

## Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_amplitude_expansion.py
```

## Output

```text
chapter5_landau_amplitude_expansion
critical_d_rho=3.80780557159
branch_converged=True
transition_indicator=near_critical_branch_continuous_from_p2_threshold
amplitude_fit_coefficients=0.270544732301,0.13546486347
landau_residual_coefficients=3.69350441679,-6.19029797717
max_relative_amplitude_fit_error=0.102096222282
max_relative_landau_prediction_error=0.102812778562

reduced_distance  p2_amplitude      amplitude_fit      landau_predicted  landau_residual
0.002             0.000491455567224 0.000541631324057 0.000541983479629 -0.000186301825649
0.005             0.00135638355287  0.00135611028309  0.00135681331775  -1.58012039061e-06
0.01              0.00273685212949  0.00271899380936  0.00271985416997   6.22078706351e-05
0.02              0.00546110068959  0.00546508059142  0.00546496668209  -1.40175815942e-05
```

## Interpretation

The analytic part is now:

```text
Ghat spectrum -> P2 first unstable eigenmode -> critical d_rho
```

The controlled nonlinear part is:

```text
P2 amplitude A follows epsilon ~= 3.6935 A - 6.1903 A^2
```

within about 10 percent over `epsilon = 0.002...0.02`. This is a partial
analytic/theory closure of the local nematic branch, not a closed-form
solution for the full `H(theta)`.

The diagnostic indicates a continuous branch from the `P_2` threshold in the
definition-consistent reduced modal residual. This should not be rephrased as
a final statement about the full isotropic-nematic coexistence order. The
binodal still requires the common-tangent system with length-resolved
chemical-potential equality and pressure equality.

## Next Step

Use this amplitude equation as the local seed for the I-N calculation:

```text
P2 spectrum
  -> Landau amplitude seed A(epsilon)
  -> modal H(theta)
  -> F, mu_l, Pi
  -> common-tangent cloud/binodal solve
```
