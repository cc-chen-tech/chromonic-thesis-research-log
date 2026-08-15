# One-Latent Reservoir Coupling

## Question

The effective-stacking / solvent map gives two state functions:

```text
Delta J_eff,N(x)
omega_N(x)
```

The next question is whether those two functions need two independent physical
controls, or whether they can be approximated by a single reservoir/screening
coordinate along the tested branch.

## Diagnostic

Use `Delta J_eff,N` as the latent coordinate and fit:

```text
omega_N = a + b Delta J_eff,N
```

Then normalize:

```text
z = (Delta J_eff,N - min Delta J_eff,N) /
    (max Delta J_eff,N - min Delta J_eff,N)
```

This does not identify `z` with salt concentration or solvent activity. It only
tests whether one monotone hidden control could plausibly drive both the
effective stacking shift and the solvent/grand-potential offset.

## Result

```text
omega_N = 0.00873176583056 - 0.0466152144808 Delta J_eff,N
max_abs_residual = 0.000072215771621
```

```text
d_rho          z              Delta J_eff,N      omega_N          fitted_omega_N   residual
4.56936668591  0              -0.00783450157537 0.00916918857346 0.00909697280184  0.000072215771621
4.95014724307  0.143432140031 -0.00651377320615 0.0089806807871  0.00903540676564 -0.0000547259785447
5.33092780022  0.522103669706 -0.00302695196966 0.00881984534769 0.00887286784585 -0.0000530224981612
5.71170835738  1              0.00137353484471  0.00870327091426 0.00866773820917  0.0000355327050849
```

## Interpretation

On this branch, the two effective targets are nearly one-dimensional. As the
latent coordinate increases:

```text
Delta J_eff,N increases
omega_N decreases
Pi_offset,N = -omega_N becomes less negative
```

This is the most compact mechanism target so far. A microscopic solvent,
salt-screening, counterion-release, or crowding model does not need to explain
two unrelated functions independently; at this branch resolution it can aim to
derive one reservoir coordinate whose effect on stacking and grand potential
has the fitted negative slope.

## Boundary

The fit is along a short fixed-ODF branch. It is not evidence that one physical
control is sufficient globally. The next step is to propose a concrete
reservoir free energy, derive both `Delta J_eff,N(z)` and `omega_N(z)`, and
then solve the density/fraction/ODF coexistence root rather than replaying a
branch-derived coordinate.
