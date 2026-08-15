# Unified Excluded-Volume Target-Match Branch

## Question

The unified residual-shift branch showed that a positive excluded-volume
coefficient initially moves the low-order linear residual in the required
direction, but the response changes sign deeper on the branch. The direct
question is whether the same term can match the molecular-osmotic target shift
with a physically positive coefficient at every branch point.

## Diagnostic

For each fixed-ODF branch point, compute the uncorrected target:

```text
target_linear_shift = - residual_linear(c = 0)
```

Then evaluate the response of the unified excluded-volume term:

```text
linear_response_per_c = [residual_linear(c) - residual_linear(0)] / c
required_c = target_linear_shift / linear_response_per_c
```

The scan uses:

```text
rho_I = rho_N = 2
phi_N = 0.5
response_coefficient = 0.05
```

## Result

```text
d_rho          fractionation  target_shift       response_per_c    required_c       pressure_per_c   admissible
4.56936668591  1.00270600864  0.000661668225711  0.0091678338368   0.0721727986664  0.0208662376689 True
4.95014724307  1.00501771136  0.00218446246814   0.0115400098537   0.189294679626   0.0316776855666 True
5.33092780022  1.00721839597  0.00511828464115   0.0079628681706   0.642768978651   0.0351736094886 True
5.71170835738  1.00899470273  0.00981888374889  -0.00216501987686 -4.5352395393    0.0299957011328 False
```

## Interpretation

The target shift is positive throughout this branch, but the unified
excluded-volume linear response changes sign. Therefore a positive
excluded-volume coefficient can match the first three branch points only. The
deepest tested point would require a negative coefficient, which is not a
physical hard-core excluded-volume correction.

This rules out the current fixed-ODF unified excluded-volume term as a
standalone solution for the missing Chapter 5 positive nematic length shift
over the branch. It can still be part of the full free energy, because its
pressure response remains positive, but another state-dependent mechanism must
carry the required positive linear chemical-potential target at stronger
fractionation.

## Boundary

This is not a binodal solve. It holds the branch ODFs fixed and tests only the
linearized target match. The next viable route is a combined physical
mechanism: solvent/counterion/crowding or phase-dependent stacking must supply
the positive target trend, while excluded volume remains a thermodynamic
pressure and stability contribution.
