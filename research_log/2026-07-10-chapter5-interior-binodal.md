# Chapter 5 Finite-Fraction Interior Binodal

## Purpose

The derivative-consistent Chapter 5 functional already produced a nontrivial
I-cloud/N-shadow pair and length fractionation. This pass continues that
boundary solution into a finite nematic phase fraction while enforcing the
full length-resolved parent lever rule.

## Lever-Rule Elimination

For a fixed parent density vector `rho_l^0`, write

```text
rho_l^0 = (1-v) rho_l^I + v rho_l^N,
v = sigmoid(eta).
```

Instead of treating all `2L+1` phase variables independently, eliminate the
isotropic vector exactly:

```text
rho_l^I = [rho_l^0 - v rho_l^N] / (1-v).
```

The remaining unknowns are

```text
log rho_1^N, ..., log rho_L^N, eta,
```

and the residual vector is

```text
mu_l^I - mu_l^N = 0,  l = 1,...,L,
Pi_I - Pi_N = 0.
```

The nematic ODF is minimized for every trial density vector. Trials that imply
nonpositive isotropic densities or leave the ordered nematic branch are
rejected. The full lever rule is then an algebraic identity rather than a
projected residual.

## Monodisperse Check

At the midpoint of the previously computed monodisperse tie line, the interior
root recovers the same coexistence densities and

```text
v_N = 0.5
```

within the regression tolerance. This checks the finite-fraction
parameterization independently of polydisperse fractionation.

## Three-Length Interior Branch

Use retained lengths

```text
l = 1,2,3
```

and fixed parent shape

```text
p_l^0 = (0.6, 0.3, 0.1).
```

Starting just inside the cloud density and continuing the parent total density
from `1.42` to `1.58` gives:

```text
rho_parent   v_N        <l>_N/<l>_I
1.42         0.006889   1.499006
1.44         0.018065   1.503965
1.48         0.039431   1.513090
1.54         0.069359   1.524834
1.58         0.088151   1.531447
```

At the final point,

```text
rho_I = 1.56286459352,
rho_N = 1.75725146803,

p_l^I =
  (0.639937712123,
   0.294408967573,
   0.065653320304),

p_l^N =
  (0.232577244755,
   0.351436910873,
   0.415985844372).
```

The longest retained aggregates are therefore depleted in the isotropic phase
and strongly enriched in the nematic phase. The nematic order parameters are

```text
S_l^N =
  (0.766269024400,
   0.930163508952,
   0.961316385741).
```

The final thermodynamic residuals are

```text
mu_l^I - mu_l^N =
  (-4.16e-07, -1.18e-06, -3.91e-06),

Pi_I - Pi_N = -1.16e-06,
max lever-rule residual = 1.11e-16.
```

## Interpretation

The finite-fraction solution confirms that the cloud-shadow fractionation was
not a boundary-only artifact. As the parent density increases, the nematic
volume fraction grows monotonically, the isotropic phase becomes progressively
depleted in long aggregates, and the mean-length contrast increases.

This gives a concrete Chapter 5 mechanism:

```text
greater aggregate length
  -> larger excluded-volume cost when disordered
  -> stronger free-energy gain from nematic alignment
  -> preferential partitioning into the nematic phase.
```

## Reproduction

```text
PYTHONPATH=src:. python scripts/check_chapter5_interior_binodal.py
PYTHONPATH=src:. pytest -q tests/test_chapter5_binodal.py
```

## Remaining Work

This is a complete finite-fraction binodal for the specified truncated,
low-resolution pure Onsager model. It is not yet a converged physical phase
diagram. The next checks are:

1. refine `Lmax` and specify a physically motivated parent length law;
2. refine the polar and azimuthal angular grids;
3. continue toward larger `v_N` and locate the nematic-side cloud boundary;
4. vary stacking energy and excluded-volume scale;
5. add Maier-Saupe and solvent/counterion/crowding terms through the same
   derivative-consistent functional.
