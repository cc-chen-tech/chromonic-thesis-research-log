# Chapter 5 Minimal Paper Claim Ledger

This ledger fixes the scope of every central statement in
[manuscript.md](manuscript.md). "Exact-in-length" means that aggregate length
is summed over every `n >= 1`; it does not mean continuum-exact in the angular
basis.

| ID | Statement | Claim level | Analytic source | Numerical gate | Established scope | Forbidden stronger interpretation |
|---|---|---|---|---|---|---|
| A1 | `chi_n(a)=2/a-2[1-exp(-an)]/(a^2 n)` is the isotropic WLC `P2` susceptibility. | Exact analytic | WLC tangent propagator and isotropic `P2` projection | `check_chapter5_wlc_bifurcation.py` | All chain lengths and finite `l_p` in the fixed axisymmetric second-virial model | A nonlinear binodal formula |
| A2 | `(d pi/16) sum_n n rho_n chi_n(3/l_p)=1` is the isotropic `P2` spinodal. | Exact local stability | Diagonal even-Legendre spectrum | Leading-mode, residual, cutoff, rigid-equation, and Jacobian gates | Isotropic state on the fixed model line | Equality with first-order coexistence densities |
| A3 | Long-WLC response saturates at `2 l_p/3`. | Controlled analytic limit | Expansion of `chi_n` for `n/l_p -> infinity` | Eight endpoint all-length table | Single-chain linear response | Uniform saturation of nonlinear nematic order |
| B1 | `L_n=log[sum_i a_i exp(n t_i)]-n t_I`. | Exact finite-modal, exact-in-length identity | Spectral WLC population at a stationary endpoint | Fractionation reconstruction and spectral residual gates | Every `n>=1` at each validated finite angular basis | Continuum angular theorem |
| B2 | Normalizable tails and `Delta t>0` imply eventual nematic enrichment. | Exact implication | Dominant spectral exponent in B1 | Positive relative tail at 9/9 endpoints | Sufficiently long chains, not every chain length | Universal short-chain enrichment |
| B3 | The mean-length ratio grows from `1.42952` to `6.22599` on the checked branch. | Numerical branch evidence | None beyond B1 | Physical roots, pressure direction, and paired-modal errors | The nine endpoints `l_p=10,...,300` | Monotonicity for all parameters or materials |
| C1 | `tau>0` implies a normalizable all-length nematic population and finite mean length. | Exact finite-modal implication | Spectral radius below one | Positive tail gap at 9/9 endpoints | Every validated finite-persistence endpoint | Existence for every finite `l_p` |
| C2 | `rho_N~l_p^(1/5)`, `<n>_N~l_p^(1/2)`, `tau~l_p^(-1/2)`, `1-S_N~l_p^(-4/5)`. | Conditional controlled asymptotic | Harmonic polar boundary layer, pressure equality, annealed balance | Predetermined high-window exponent intervals and paired-modal continuation | Leading powers if the tracked branch enters the derived high-rigidity regime | Converged prefactors or uniform nonlinear remainder |
| C3 | Finite flexibility regularizes pointwise, while the rigid limit is singular. | Exact endpoint fact plus conditional asymptotic | C1 and C2 | Positive finite gaps and closing high-window trend | Tracked axisymmetric branch | Uniform regularization as `l_p->infinity` |
| S1 | The axisymmetric endpoint is locally stable to retained full-sphere modes through degree 12. | Finite-modal local theorem | Reduced Hessian with analytic rotational tangent projection | `check_chapter6_spherical_wlc_axisymmetric_stability.py --mode full` | Zero-endcap, homogeneous endpoint, retained real harmonics | Continuum or global Chapter 6 phase selection |
| S2 | On the certified P2468 low-mode ball, the complete exactly-one-high P10/P12+ response remains below the mixed fourth-tensor target. | Exact computer-assisted robustness condition | 478 exact source keys, P10 support hull, P12+ tail, leafwise outward orthogonal combination | `check_chapter6_wlc_p10_p12_complete_c1.py` | Axisymmetric source and zero P10/P12+ base coordinates | Nonzero high-mode bases, continuum source/coercivity, full sphere, coexistence, or phase selection |
| S3 | On the zero-high-base L60 P2468 slice, exact all-length Arb quadratic and cubic tensors plus the audited 478-leaf fourth-tensor bound certify the Taylor upper `a(0.0045)<=0.350899`; separate L200 residual and high-response scalars leave a positive conditional Schur radius margin. | Exact finite-angular Taylor certificate plus conditional scalar budget | Exact 10/20-direction P2468 frames, Taylor remainder, and positive-form Schur algebra | `check_chapter6_wlc_p2468_slice_response.py --mode full` | Axisymmetric L60 P2468 slice at zero P10+ base; L200 quantities enter only as separate scalar inputs | L60-to-L200 operator transport, slice invariance, nonzero P10/P12+ bases, continuum source/coercivity, full sphere, coexistence, or phase selection |
| S4 | For the identical P60 source represented at L200, a preselected local P2468 box has uniform quadratic-response upper `0.700920`; inserting it into the scalar Schur estimate gives `0.00408817<R=0.0045`, while componentwise correction localization and the symmetric radius-`0.0045` ball remain open. | Exact response enclosure on a preselected box plus conditional scalar budget and explicit open transport gate | Source identity, interval Newton, exact ten-direction quadratic frame, finite length prefix, and aggregate tail | `check_chapter6_wlc_l60_l200_low_tensor_transport.py --mode full` | Axisymmetric P60 source, one preselected P2468 test box, L200 angular truncation, zero omitted source modes | Proof that the correction enters the box, local or uniform correction-ball transport, nonzero P10/P12+ bases, continuum source/coercivity, full sphere, coexistence, or phase selection |
| S5 | The scalar PSD data cannot determine the signs of the four low-mode corrections; the sharp necessary magnitude target is `b<=0.0211111`. Conditional harmonic localization misses this target at L100/P202 but reaches `0.0185400` at L120/P242. | Exact scalar information theorem plus conditional principal-channel exterior bound | Adversarial PSD block construction, sharp Schur-root formula, projected-generator isolation, high-row resolvent, and Legendre support separation | `check_chapter6_wlc_componentwise_schur_localization.py --mode full` | Axisymmetric P60 source, preselected P2468 scalar inputs, strictly exterior P242+ principal channel | The fixed-mass all-length one-high response, coordinate signs, componentwise or local transport, nonzero high-mode bases, continuum source/coercivity, full sphere, coexistence, or phase selection |
| S6 | On the radius-`0.0045` low-mode working ball, the complete fixed-mass, all-chain-length cross response between any unit P2468 direction and any normalized P242+ exterior direction is at most `0.00708785<0.0211111`. | Exact block-majorant and computer-assisted all-length exterior-cross theorem | Fixed-mass multiplier one-Lipschitz lemma, P60/P120/P122+ shell comparison, P2468 bandwidth, P242+ Legendre selection zeros, structured stationary-source tail, Arb matrix-exponential jets, and exact aggregate resolvent | `check_chapter6_wlc_fixed_mass_one_high_transport.py --mode full` | Axisymmetric P60 source neighborhood, operator ball induced by `R=0.0045`, zero exterior base, normalized strictly exterior P242+ directions | Coordinate signs, componentwise correction localization, P10-P240 fixed-mass unification, nonzero P10/P12+ bases, a solved continuum source, continuum coercivity, full sphere, coexistence, or phase selection |

## Evidence Files

- Proposition A data: [data/spinodal.csv](data/spinodal.csv)
- Proposition B data: [data/fractionation.csv](data/fractionation.csv)
- Proposition C data: [data/rigid-scaling.csv](data/rigid-scaling.csv)
- Full derivation record: [main theorem package](../../research_log/2026-07-14-chapter5-wlc-main-theorem-package.md)
- Exact all-length closure: [infinite-length record](../../research_log/2026-07-14-chapter5-wlc-infinite-length.md)
- Rigid-limit derivation: [rigid-limit record](../../research_log/2026-07-14-chapter5-wlc-infinite-rigid-limit.md)

## Fixed Prohibitions

The paper does not establish a **uniform nonlinear binodal theorem**,
**uniqueness for every persistence length**, **converged rigid-limit
prefactors**, a **continuum full-sphere theorem**, a **specific chromonic
material prediction**, or **solvent/salt/counterion/crowding physics**.

The paper also does not identify the spinodal with the binodal, prove global
phase selection, prove uniform angular convergence as `l_p->infinity`, or fit
any experimental chromonic data.
