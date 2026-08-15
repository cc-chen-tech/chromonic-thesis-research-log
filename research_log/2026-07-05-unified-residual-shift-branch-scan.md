# Unified Residual-Shift Branch Scan

## Question

The previous fixed-ODF sign check used one branch point. The next question is
whether the same signs persist along a short Chapter 5 branch.

## Diagnostic

The scan fixes:

```text
rho_I = rho_N = 2
phi_N = 0.5
unified_excluded_volume_coefficient = 0.05
unified_maier_saupe_strength = 0.8
```

At each branch point, the low-order residual is first closed with the reference
linear shift. Then either the unified excluded-volume term or the Maier-Saupe
term is enabled, and the pressure/linear residual shifts are recorded.

## Result

```text
d_rho          fractionation  excluded_pressure  excluded_linear   MS_pressure       MS_linear
4.56936668591  1.00270600864  0.00104331188345  0.00045839169184  -0.0046027681004  -0.00429901052858
4.95014724307  1.00501771136  0.00158388427833  0.000577000492687 -0.00913393175709 -0.00862279154925
5.33092780022  1.00721839597  0.00175868047443  0.00039814340853  -0.0142846282629  -0.0136008796225
5.71170835738  1.00899470273  0.00149978505664 -0.000108250993843 -0.0196021619296 -0.0187955306033
```

## Interpretation

The Maier-Saupe attraction is robustly negative in both pressure and low-order
linear chemical-potential shift over this branch. This confirms it is not the
missing positive nematic length penalty in the current reduced coexistence
closure.

The unified excluded-volume term has positive pressure shift throughout the
branch, but its low-order linear chemical-potential shift is not monotone and
turns slightly negative at the deepest tested branch point. This means a
single-point positive sign check is insufficient: the branch geometry and ODF
state dependence matter.

## Boundary

This remains a fixed-ODF branch diagnostic. It does not yet solve the binodal.
The next step is to scan coefficient families or combine this term with the
molecular-osmotic target functions, then run a density/fraction root only after
the sign and scale match the required residual trend.
