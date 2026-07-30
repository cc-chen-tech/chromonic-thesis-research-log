# Chapter 6 source transverse-semigroup residual

## Purpose

The fixed-mass principal-gauge reduction separates

```text
exp[n C] = P + S_n.
```

The previous budget bounded the nondecaying principal eigenvalue and endpoint
projector.  This check asks how large the remaining `S_n` response actually is
at the finite-modal P2468 source before constructing a uniform ball theorem.

## Signed repeated-direction identity

For one normalized direction, let

```text
mu_j   = D^j(lambda-kappa),
p_j    = D^j <e0,P e0>,
S_k(q) = sum_(n>=1) n^k q^n,
q      = exp(-mu_0).
```

The signed principal/projector fourth response is

```text
R_P =
  kappa_4
  - (z/rho) [
      p_4 S_0
    - 3 mu_1 p_3 S_1
    + p_2 (3 mu_1^2 S_2 - 3 mu_2 S_1)
    + p_1 (-mu_3 S_1 + 3 mu_1 mu_2 S_2 - mu_1^3 S_3)
  ].                                                        (1)
```

The checker evaluates (1) in every direction of the exact 35-direction
P2468 frame.  It subtracts the result from the corresponding all-length Arb
fixed-mass fourth-response ball and reconstructs the residual symmetric
tensor.

## Source result

```text
complete fourth tensor Frobenius upper    = 0.778356390710134
principal/projector Frobenius upper       = 0.223454473005817
transverse residual Frobenius upper       = 0.900452992606050
maximum directional residual upper       = 0.817117004808040
signed directional residual range        =
    [-0.043135962569572, 0.817117004518520].
```

The transverse residual is not a negligible additive correction.  Its
Frobenius norm exceeds the norm of the complete tensor because the
principal/projector and transverse pieces cancel in several tensor
components.  A proof that bounds the two channels independently must retain
enough budget for both; replacing `S_n` by zero is not defensible.

At the same time, every source number remains `O(1)`, far below the mixed
uniform target `2701.73608171408`.  The obstruction is therefore proof
inflation away from the source, not a large physical source response.

## Verification

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python -m pytest -q \
  tests/test_check_chapter6_wlc_source_transverse_residual.py \
  tests/test_chapter6_wlc_fixed_mass_reduction.py \
  tests/test_chapter6_wlc_principal_gauge.py

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_source_transverse_residual.py --mode full
```

The focused suite reports `27 passed`, and the full checker reports

```text
source_transverse_residual_certified=0
transverse_semigroup_certified=0
fixed_mass_tensor_certified=0
continuum_source_enclosed=0
check=passed: Chapter 6 source transverse residual reconstructed
```

## Claim boundary

The all-length fixed-mass response balls are Arb enclosures.  The
principal/projector subtraction currently uses the validated binary64
principal eigenjet, so the residual is a source diagnostic rather than an Arb
certificate.  No ball-uniform or continuum flag is promoted.

The next theorem must preserve the cancellation visible in (1), or derive a
dimension-independent `S_n` derivative bound whose complete fixed-mass charge
fits the remaining ball budget.  A generic independent absolute bound on all
terms is expected to be unnecessarily weak.
