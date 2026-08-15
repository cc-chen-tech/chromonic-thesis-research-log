# Chapter 5 Modal Coexistence Residual Bridge

## Question

The direct modal root can now be converted into one coexistence phase state:

```text
modal root -> single-phase free-energy diagnostic -> phase state
```

The next bridge is branch-level:

```text
direct modal branch -> isotropic/nematic free-energy comparison
                    -> I-N coexistence residual
```

This is needed before the density/fraction root can run without first solving a
full angular-grid branch.

## Method

For each direct modal branch point:

```text
1. build the isotropic phase from the analytic isotropic branch,
2. build the nematic phase from the direct modal root,
3. return the same Chapter5BranchFreeEnergyComparison object used by the
   older full-grid branch path,
4. pass both phase states into chapter5_in_coexistence_residual.
```

Parameters:

```text
beta = 1
stacking_energy = 1.4
lmax = 12
grid = 40 Gauss-Legendre orientation points
max degree = 8
aggregate density = 2.0
nematic fraction = 0.5
d rho factors = 1.2, 1.3, 1.4, 1.5
```

The reference is the same residual built from the older full-grid branch
comparison.

## Result

```text
d rho          length-prob error  free-energy diff error  chemical residual error  pressure residual error  global residual error
4.56936668591  1.25e-10           7.37e-10                1.11e-10                1.78e-15                1.57e-10
4.95014724307  2.13e-11           1.08e-10                1.36e-10               -1.78e-15                3.27e-11
5.33092780022  2.44e-9           -2.27e-8                 6.48e-9                -3.55e-15               -2.91e-9
5.71170835738  1.46e-8           -1.65e-7                 5.71e-8                 1.78e-15               -1.70e-8
```

## Interpretation

The modal branch now drives the same I-N residual as the full-grid branch path.
The pressure residual is unchanged at machine precision, and the
length-resolved chemical-potential residual differs by less than `6e-8` on the
tested branch.

The larger free-energy-difference error at the deepest point, about `1.6e-7`,
is consistent with the truncated `P8` modal reconstruction; it does not spoil
the pressure or chemical-potential residuals used for coexistence.

## Boundary

This is still a bridge, not a completed binodal solve. The next task is to use
the modal-driven residual in the actual density/fraction root:

```text
unknowns = rho_I, rho_N, phi_N, and any physical correction parameters
targets = pressure equality, global molecule conservation,
          chemical-potential constant and length-slope equality
```

That root is where the thesis length fractionation and two-phase coexistence
problem becomes fully computational.
