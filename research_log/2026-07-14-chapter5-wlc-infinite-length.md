# Chapter 5 Exact Infinite-Length WLC Closure

## Result

The annealed aggregate-length cutoff can be removed exactly from the
finite-modal, axisymmetric WLC theory. The resulting unified
Onsager-Maier-Saupe equations have normalizable, ordered I-N coexistence roots
for the tested interaction strengths `U=0,0.1,0.2,0.4` at `l_p=10`.

This resolves the specific uncertainty left by the previous refinement scan:
the observed `Lmax=20 -> 40` endpoint drift does not signal a divergent
long-chain phase. It is a finite truncation effect that can be summed exactly.

## Spectral derivation

For the finite even-Legendre basis, diagonalize the symmetric WLC generator:

```text
G v_j=gamma_j v_j,
c_j=<v_j|0>.
```

At integer aggregate length `n`,

```text
Q_n=sum_j c_j^2 exp(n gamma_j).
```

The annealed population is therefore

```text
rho_n=A sum_j c_j^2 r_j^n,
A=exp(-beta J),
r_j=exp(gamma_j-lambda_eff).                       (1)
```

Equation (1) is exact within the angular basis; it is not a dominant-mode
large-`n` approximation. Normalizability is exactly `max_j r_j<1`.

For a lower length `m`, define

```text
h_m(x)=exp(mx)/(1-exp(x)),
x_j=gamma_j-lambda_eff.
```

Then the aggregate count, molecular mass, and second moment for all `n>=m`
are

```text
N_m=A sum_j c_j^2 h_m(x_j),
M_m=A sum_j c_j^2 h_m'(x_j),
K_m=A sum_j c_j^2 h_m''(x_j).                     (2)
```

The orientational molecular-mode density follows from the Frechet derivative
of the same generating function:

```text
M_(m,k)=A sum_ij c_i c_j h_m[x_i,x_j] T_(k,ij),   (3)
```

where `h_m[x_i,x_j]` is the first divided difference and `T_k` is normalized
Legendre multiplication in the generator eigenbasis. The `k=0` component of
equation (3) reproduces `M_m` to roundoff.

For `m=1`, equations (2)-(3) give the complete infinite distribution. For
`m=Lmax+1`, they give the exact population omitted by a finite calculation.

## Infinite self-consistency

With `f_k=M_(1,k)/M_1`, the complete phase equations are

```text
w_2=2d rho kappa_2 f_2-U rho f_2/5,
w_k=2d rho kappa_k f_k,  k>=4,
M_1=rho.                                           (4)
```

The isotropic branch is analytic:

```text
rho=A r/(1-r)^2,
rho_agg=A r/(1-r),
<n>_I=1/(1-r).                                     (5)
```

The physical multiplier and pressure remain

```text
lambda_phys=lambda_eff-2d rho kappa_0,
Pi=rho_agg+d rho^2 sum_k kappa_k f_k^2
   -(U/2)rho^2 S^2.                               (6)
```

The infinite binodal solves equality of (6) and `lambda_phys` between the
analytic isotropic branch and the ordered WLC branch. No `Lmax`, osmotic
offset, or phase-dependent fitted parameter appears.

## Crossing selection and root multiplicity

Pressure and multiplier equality alone do not select a unique crossing. At
`U=0.4`, a high-density ordered seed detects a second pressure crossing near
`rho_N=9.8`, in addition to the low-density crossing near `rho_N=2.746`.

The solver therefore scans pressure signs along the same ordered branch and
selects the low-density transition with

```text
Pi_I-Pi_N: positive -> negative as rho_N increases.
```

Below this crossing the isotropic phase has larger pressure at the matched
chemical potential; above it the nematic phase does. A reverse
`negative -> positive` crossing is retained in
`candidate_transition_directions` and `candidate_density_brackets`, but is
not substituted for the low-density I-to-N transition when the initial seed
is moved to high density.

This selection is seed-independent on the tested connected ordered branch.
It is not a proof that no disconnected nematic branch exists.

## Reproduction

Run:

```bash
PYTHONPATH=src:. python -W error \
  scripts/check_chapter5_wlc_infinite_length.py
```

Reference controls are `beta=1`, `J=0.3`, `d=0.7`, and `l_p=10`. The
`P16` infinite-length endpoints are:

| `U` | `rho_I` | `rho_N` | `S_N` | `<n>_I` | `<n>_N` | `t_I` | `t_N` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 2.446839 | 2.865136 | 0.602603 | 2.384911 | 3.275769 | -0.543526 | -0.311072 |
| 0.1 | 2.183115 | 2.678647 | 0.633027 | 2.287987 | 3.302235 | -0.574592 | -0.309890 |
| 0.2 | 1.968038 | 2.574409 | 0.669756 | 2.204868 | 3.403386 | -0.604298 | -0.302139 |
| 0.4 | 1.625462 | 2.746042 | 0.771279 | 2.063376 | 4.105694 | -0.662895 | -0.254900 |

All pressure residuals are below `2e-8`; multiplier residuals are below
`9e-14`. Both phase tails are negative in every case.

## Why the finite scan looked unconverged

At `P16`, the exact omitted nematic molecular fractions are:

| `U` | `Lmax=10` | `Lmax=20` | `Lmax=40` |
|---:|---:|---:|---:|
| 0.0 | 0.2362 | 0.01183 | 0.0000423 |
| 0.1 | 0.2337 | 0.01216 | 0.0000446 |
| 0.2 | 0.2499 | 0.01411 | 0.0000604 |
| 0.4 | 0.4042 | 0.03360 | 0.0003622 |

Thus `Lmax=20` still omits between 1.2% and 3.4% of nematic molecular mass.
Comparing `Lmax=20` directly with `40` necessarily fails a `1e-3` endpoint
change threshold. At `Lmax=40`, however, the exact omitted mass is already
below `4e-4`, and the largest endpoint/mean-length difference from the exact
infinite root is `4.17e-4`.

The earlier status `wlc_length_cutoff_not_converged` was correct for the
specified adjacent-cutoff criterion, but it was not evidence of divergence.
The spectral closure removes the cutoff instead of trying to certify it by
successive doubling.

The reproduction gate now checks the complete sequence: for every `U`, the
maximum endpoint/mean-length error relative to the infinite root decreases
strictly from `Lmax=10` to `20` to `40`; the exact omitted masses also decrease
strictly; and the final endpoint error is no more than three times the final
omitted molecular fraction. The ratio is required to lie in `[0.25,3]`, so a
spuriously zero endpoint error cannot satisfy the same-order gate.

## Numerical stability of the spectral formulas

Two extreme-spectrum tests guard formulas outside the reproduction window:

- near the geometric pole, divided-difference degeneracy is judged relative
  to the distance from `x=0`, preventing a midpoint derivative from replacing
  a resolvable pair such as `(-1e-12,-2e-12)`;
- the first and second tail moments are evaluated as sums of positive terms,
  avoiding cancellation for large lower cutoff `m`.
- the common tail prefactor is evaluated directly as `exp(m*x)`, avoiding the
  accumulated rounding error of `exp(x)**m`.

The second-moment test remains positive and accurate at
`m=10^12, x=-10^-12`.

## Modal convergence

The exact infinite solve leaves only the angular modal cutoff. Across all
four `U` values, the largest relative `P12 -> P16` change among coexistence
densities and mean lengths is `2.42e-5`. The bounded `l_p=10` calculation is
therefore modal-converged at the `1e-3` criterion.

This does not supersede the separate high-rigidity warning: as `l_p` grows,
the polar angular boundary layer requires increasing modal resolution.

## Physical law exposed by the closure

The exact roots sharpen the self-consistent feedback:

```text
larger U -> stronger P2 field -> slower nematic length-tail decay
         -> larger <n>_N/<n>_I -> stronger long-chain orientational response.
```

The nematic density is not monotone in `U`: it decreases from `U=0` through
`U=0.2`, then rises at `U=0.4`, while `rho_I` continues to fall and
fractionation strengthens. This separates two effects that a single density
trend would hide: attraction lowers the onset cost of order, but strong order
also stabilizes a denser, longer-chain nematic shadow.

## Claim boundary

Established:

- exact removal of the aggregate-length cutoff in the finite-modal annealed
  WLC theory;
- infinite-length unified Onsager-Maier-Saupe phase and binodal equations;
- normalizable first-order coexistence roots for the tested `U` values;
- exact omitted-tail moments explaining the finite-cutoff drift;
- modal convergence through `P16` for `l_p=10`.

Not established:

- uniform modal convergence as `l_p -> infinity`;
- non-axisymmetric or arbitrary three-dimensional orientation;
- finite-packing or positional-order stability;
- solvent, salt, counterion, or crowding predictions;
- material-specific chromonic parameter inference.
- a global convex-hull proof excluding every disconnected high-density
  nematic branch; the selected result is the seed-independent low-density
  I-to-N crossing on the continued ordered branch.

The next analytic problem is now cleanly separated from length truncation:
derive the high-`l_p` asymptotics of the exact resolvent binodal and determine
whether finite flexibility regularizes the singular rigid-chain limit
uniformly in angular mode number.

## Verification record

- exact infinite-length tests: `19 passed`;
- focused and adjacent WLC tests: `63 passed`;
- reproduction: all finite-root, two-phase-tail, physical-crossing,
  length-removal, and modal gates passed;
- independent review after two correction rounds: no remaining Critical or
  Important findings;
- full repository suite: `615 passed, 1 failed in 441.25s`.

The single full-suite failure is outside this work's owned files:
`tests/test_chapter5_residual.py:4989` expects
`restart_adjacent_interval_parent_homotopy_constrained_predictor_history`,
which is absent from the independently modified residual implementation.
