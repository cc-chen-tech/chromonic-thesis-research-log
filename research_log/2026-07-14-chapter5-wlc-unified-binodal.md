# Chapter 5 Unified Annealed-WLC Binodal

## Question

Can the finite-amplitude first-order I-N transition, annealed length
fractionation, Onsager exclusion, and a rotationally invariant Maier-Saupe
attraction be obtained from one derivative-consistent WLC free energy?

The purpose of the Maier-Saupe term here is not to fit a material. It is a
controlled analytic interaction that tests how an additional `P2` ordering
channel changes the self-consistent feedback among length, flexibility, and
nematic order.

## Unified functional

For aggregate densities `rho_n`, normalized segment moments `f_k`, molecular
density `rho`, and `S=f_2/sqrt(5)`, use

```text
F = sum_n rho_n[log rho_n-1+beta J-log Q_n(w)]
    -rho sum_k>=2 w_k f_k
    +d rho^2 sum_k>=0 kappa_k f_k^2
    -(U/2)rho^2 S^2.                              (1)
```

Stationarity gives

```text
w_2=2d rho kappa_2 f_2-U rho f_2/5,
w_k=2d rho kappa_k f_k, k>=4.                    (2)
```

The isotropic constant field and therefore the physical annealed multiplier
are unchanged:

```text
lambda_phys=lambda_eff-2d rho kappa_0.            (3)
```

Consequently coexistence is still the two-condition root

```text
lambda_phys,I=lambda_phys,N,
Pi_I=Pi_N,                                        (4)
```

but the physical pressure contains the mean-field contribution

```text
Pi=rho_agg+d rho^2 sum_k kappa_k f_k^2
   -(U/2)rho^2 S^2.                               (5)
```

The reduced finite-amplitude profile must restore the off-shell physical
functional. If `F_aniso` is the anisotropic excluded-volume contribution and
`F_MS=-(U/2)rho^2 S^2`, the exact correction is

```text
Phi=F_stationary+2(F_aniso+F_MS)-rho sum_k>=2 w_k f_k. (6)
```

It vanishes at a complete field root. This identity prevents the attractive
term from being counted with the wrong sign in either the free energy or the
pressure.

## Exact fractionation identity

The length-resolved coexistence law is unchanged in form:

```text
log(rho_n^N/rho_n^I)
 =Delta log Q_n-n Delta lambda_eff.                (7)
```

There is no additional explicit `U n` preference. The attraction changes
fractionation through the self-consistent nematic field, phase densities, and
WLC tail eigenvalue. This is important physically: long-chain enrichment is a
collective orientational effect, not a separately imposed binding energy for
the nematic phase.

## Bounded reproduction

Run

```bash
PYTHONPATH=src:. python -W error \
  scripts/check_chapter5_wlc_unified_binodal.py
```

The reference controls are `beta=1`, `J=0.3`, `d=0.7`, and `l_p=10`. The
scan uses `U=(0,0.1,0.2,0.4)`, modes through `P8,P12,P16`, and
`Lmax=(10,20,40)`. The finest finite-cutoff results are:

| `U` | `rho_I` | `rho_N` | `S_N` | `<n>_I` | `<n>_N` | nematic tail |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 2.446829 | 2.865036 | 0.6026 | 2.384907 | 3.275522 | -0.311084 |
| 0.1 | 2.183092 | 2.678474 | 0.6330 | 2.287978 | 3.301864 | -0.309912 |
| 0.2 | 1.968032 | 2.574269 | 0.6697 | 2.204865 | 3.403046 | -0.302152 |
| 0.4 | 1.625483 | 2.745391 | 0.7712 | 2.063385 | 4.103985 | -0.254916 |

All 36 finite roots close, both phase-tail exponents are negative at every
point, and the `P12 -> P16` endpoint changes satisfy the modal convergence threshold. The
length-by-length identity (7) is reconstructed to machine precision. At every
listed endpoint the nematic mean chain length exceeds the isotropic one and
the long-chain relative tail slope is positive.

The finite-grid trend is therefore unambiguous: increasing `U` lowers the
isotropic coexistence density, increases nematic order, and strengthens
length fractionation. This supports a self-consistent feedback loop:

```text
P2 attraction -> stronger order -> larger long-chain orientational advantage
              -> longer nematic chains -> stronger orientational response.
```

## Convergence verdict

The same scan does **not** pass the length-cutoff gate. Between `Lmax=20` and
`40`, the largest changes remain above `1e-3`; at `U=0.4`, for example,
`<n>_N` moves from about `3.983` to `4.104`. The terminal molecular weights
are below `1e-4` at the finest cutoff, so the remaining failure is specifically
endpoint drift rather than a visibly large last retained population.

Therefore the correct bounded status is

```text
wlc_length_cutoff_not_converged
```

for all four interaction strengths. Negative tails prove normalizability of
the continued finite roots, but they do not by themselves prove that the
binodal endpoints have reached their infinite-length values.

The API keeps two claims separate. `root.converged` means that the finite
algebraic coexistence equations close; `status` and
`scan.tails_normalizable` decide whether an inferred infinite annealed tail is
physical. This preserves fixed-support and monodisperse benchmarks without
allowing them through the infinite-tail gate.

## Verification

- focused WLC tests: `44 passed`;
- bounded reproduction: passed all finite-root, two-phase-tail, modal, and
  fractionation-identity gates, while returning
  `wlc_length_cutoff_not_converged` for every `U`;
- independent review: no Critical or Important findings after the two-phase
  tail and reduced-profile parameter fixes;
- full repository suite: `596 passed, 1 failed in 668.36s`.

The single full-suite failure is outside the owned WLC files:
`tests/test_chapter5_residual.py:4989` expects
`restart_adjacent_interval_parent_homotopy_constrained_predictor_history`,
which is absent from the independently modified residual implementation.

## Physical conclusion and claim boundary

Established at finite cutoff:

- one derivative-consistent annealed WLC Onsager-Maier-Saupe free energy;
- its finite-amplitude first-order I-N roots and pressure/multiplier closure;
- exact length-resolved fractionation without a fitted phase offset;
- a robust increase of nematic order and long-chain enrichment with `U`;
- modal convergence through `P16` for the bounded `l_p=10` scan.

Not established:

- infinite-length convergence of the binodal;
- a universal monotonic law for arbitrary `U`, `J`, `d`, or `l_p`;
- the high-rigidity limit `l_p -> infinity`;
- material-specific chromonic predictions.

The unresolved length-cutoff drift is itself the next analytic target. The
spectral tail law should be used to estimate the omitted mass beyond `Lmax`
and derive an extrapolation or rigorous error bound before extending the model
with salt, counterions, crowding, or other Chapter 6 mechanisms.
