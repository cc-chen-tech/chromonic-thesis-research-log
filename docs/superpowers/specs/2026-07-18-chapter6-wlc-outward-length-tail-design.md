# Chapter 6 WLC Outward Length-Tail Design

## Purpose

The Chapter 6 contraction audit has a positive finite-low-response variation
budget at angular cutoff `L=200`, but the outward nonlinear response has not
been enclosed.  The first rigorous decomposition is in aggregate length: keep
all lengths `n <= N` for later interval matrix-exponential arithmetic and bound
the infinite tail `n > N` analytically.

This package closes only the analytic length-tail ledger.  It does not certify
the finite-length angular block, the full low tensor, continuum coercivity, or
the Chapter 6 theorem.

## Fixed proof point

Use the authoritative `L=200` WLC source and

```text
working field radius r_h = 0.025
length cutoff N = 200
energy radius r_E = r_h / E
shifted spectral gap sigma = tau - 2 r_h
```

Here `E` is the full interaction embedding.  The factor `2 r_h` includes both
the field perturbation and the fixed-mass multiplier perturbation.  The package
must reject `sigma <= 0`.

## Exact geometric moments

For `q = exp(-sigma)` and integer `a >= 1`, evaluate

```text
S_k(a) = sum_(n=a)^infinity n^k q^n,  k = 0,...,4
```

without a finite truncation.  Write `n=a+m`, use the binomial theorem, and use
the closed forms

```text
sum q^m     = 1/(1-q)
sum m q^m   = q/(1-q)^2
sum m^2 q^m = q(1+q)/(1-q)^3
sum m^3 q^m = q(1+4q+q^2)/(1-q)^4
sum m^4 q^m = q(1+11q+11q^2+q^3)/(1-q)^5.
```

Global moments use `a=1`.  Tail moments use `a=N+1`.

## Fixed-mass multiplier derivatives

Let `z` be the WLC activity prefactor, `M` the molecular density, and `E` the
full interaction embedding.  Do not substitute the semigroup prefactor `C`
for `z`.  The conservative global bounds are

```text
Lambda_2 = 4 z E^2 S_3(1) / M

Lambda_3 = [8 z E^3 S_4(1)
            + 6 z E S_3(1) Lambda_2] / M.
```

The multiplier bounds are global even when bounding only `n>N`.  Replacing the
global moments by tail moments is invalid because the mass constraint couples
all lengths.

## Tail fourth derivative

The diagonal fourth-derivative tail bound is

```text
D4_diag_tail = [8 z E^4 S_4(N+1)
                + 6 z E^2 S_3(N+1) Lambda_2
                + z E S_2(N+1) Lambda_3] / M.
```

Convert the diagonal homogeneous-polynomial bound to a real symmetric
four-linear norm with the conservative polarization constant

```text
P4 = 4^4 / 4! = 32/3.
```

The tail contribution to variation of the third derivative tensor on the
energy ball is

```text
Delta_C_tail <= P4 D4_diag_tail r_E.
```

This is compared with the existing
`outward_tensor_variation_allowance`.  The remaining allowance is reserved for
the finite lengths `n<=N`, angular truncation, and interval arithmetic.

## Expected authoritative scale

At the fixed proof point, the audit should reproduce approximately

```text
sigma                    = 0.174714836792
q                        = 0.839696437161
Lambda_2                 = 2.86132645560e4
Lambda_3                 = 6.0785386545e8
D4_diag_tail             = 5.56247603e-2
P4 D4_diag_tail          = 5.93330777e-1
Delta_C_tail             = 7.30981367e-3.
```

The exact checker result must be computed from the live `L=200` source rather
than copied from these rounded values.

## Claim boundary

The result may claim:

- closed-form infinite geometric moments through order four;
- a conservative fixed-mass multiplier derivative ledger;
- a positive remaining outward tensor-variation allowance after charging the
  `n>N` tail.

It may not claim:

- interval-certified finite lengths `n<=N`;
- interval-certified finite angular block;
- a certified full low tensor or low projection;
- continuum source enclosure or coercivity;
- the final Chapter 6 arbitrary-orientation theorem.

All corresponding promotion flags remain `False`, and the checker must reject
any promoted row.
