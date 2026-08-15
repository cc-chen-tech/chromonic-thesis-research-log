# Chapter 5 Field Legendre Modal Closure

## Question

The angular kernel spectrum shows that the natural basis for the Chapter 5
operator is the even Legendre basis. The next nonlinear question is whether the
solved self-consistent field `H(mu)` on the non-isotropic branch is compact in
that same basis.

## Diagnostic

For a solved Chapter 5 branch field, compute:

```text
H(mu) ~= c0 P0(mu) + c2 P2(mu) + c4 P4(mu) + c6 P6(mu)
```

with half-range coefficients:

```text
c_l = integral_0^1 H(mu) P_l(mu) dmu /
      integral_0^1 P_l(mu)^2 dmu
```

The `c2` coefficient is the same normalization already used by the existing
`p2_amplitude` diagnostic.

## Result

```text
d_rho          beta_lambda_1  c0             c2              c4               c6               max_residual
4.56936668591 -4.90607024771  0.840889551391 0.0501108396498 -0.00100880062783 0.0000365666457966 0.000000986040094242
4.95014724307 -5.2217497334   0.831951477106 0.0713341554666 -0.00207913439815 0.000110667591288  0.00000591111978032
5.33092780022 -5.53228810353  0.824878402073 0.0899671377962 -0.00336814104263 0.000229520592392  0.0000160898479831
5.71170835738 -5.83802327267  0.81910071649  0.106131389665  -0.0047807235722  0.000389958069152  0.000032458712139
```

## Interpretation

The nonlinear `H(mu)` branch is compact in even Legendre modes over this tested
range. The `P2` coefficient is the dominant nonconstant mode. The `P4`
coefficient is smaller and negative, and `P6` is another order smaller. A
truncation through `P6` reconstructs the solved field with maximum pointwise
error below `3.3e-5` on this branch.

This connects the operator-spectrum result to the nonlinear self-consistent
solution:

```text
H(mu) can be parameterized by finite even Legendre amplitudes.
lambda_1 remains the scalar normalization/length-distribution unknown.
```

## Boundary

This is still a projection diagnostic of a solved grid field. It is not yet a
native modal solver. The next closure step is to solve directly for:

```text
(c0, c2, c4, c6, beta lambda_1)
```

by projecting the Chapter 5 field residual onto the same Legendre basis and
using the scalar length-distribution residual as the final equation.
