# One-Latent Cloud-Point Branch Continuation

## Question

The previous one-latent cloud/shadow root closed one selected branch point. The
next question is whether that reduced cloud-point formulation can be continued
along the short Chapter 5 modal branch.

The continuation solves, at each branch point:

```text
rho_cloud,I, rho_shadow,N, z
```

from:

```text
pressure equality
chemical-potential constant projection
chemical-potential linear projection
```

using the same one-latent reservoir coupling:

```text
k_N(z) = beta Delta J_eff,N(z)
omega_N(z) = a + b Delta J_eff,N(z)
```

## Result

```text
modal_branch_converged = True
cloud_branch_converged = False
cloud_branch_max_abs_residual = 5.4695e-5
```

```text
d_rho          converged  z boundary  max residual   rho_cloud,I   rho_shadow,N  rho_m,cloud   z              k_N             omega_N        <l>_N/<l>_I
4.56936668591  False      True        1.6604e-5      1.987713180   1.987743953   2.122416855   3.86e-11      -0.007834500   0.009096973   1.002706009
4.95014724307  True       False       2.0499e-13     2.005506347   2.005506347   2.113782025   0.165226386  -0.006313091   0.009026052   1.005017713
5.33092780022  True       False       4.2455e-13     2.006972197   2.006972197   2.092761095   0.491018723  -0.003313185   0.008886211   1.007218397
5.71170835738  False      True        5.4695e-5      2.011451005   2.011345014   2.079074033   1.0           0.001373530   0.008667738   1.008994693
```

## Interpretation

The one-latent cloud-point model has a real convergence window, not just a
single-point success. The two middle branch points close pressure and the
low-order chemical-potential projections to `1e-13` scale.

The shallow and deep endpoints do not converge because the latent coordinate
hits the allowed reservoir range:

```text
shallow endpoint: z -> 0
deep endpoint:    z -> 1
```

This is physically useful. It says the current branch-fitted reservoir
coordinate brackets only part of the cloud line. Extending the cloud-point
theory requires either a wider reservoir range or a nonlinear reservoir
relation beyond the current linear `omega_N(Delta J_eff,N)` fit.

The length-fractionation trend is monotone over the scanned branch:

```text
<l>_N / <l>_I: 1.0027 -> 1.0090
```

The cloud parent molecule density decreases along the same branch:

```text
rho_m,cloud: 2.1224 -> 2.0791
```

## Boundary

This is still not a full phase diagram. It is a partial reduced cloud-line
continuation for a branch-derived one-latent reservoir model.

The next useful tests are:

1. replace the linear reservoir relation with a nonlinear or physically derived
   `omega_N(z)`;
2. continue only within the interior reservoir window and test modal/grid/length
   refinement;
3. derive the reservoir range from solvent, salt, counterion, or crowding
   variables rather than taking `z in [0,1]` from branch calibration.
