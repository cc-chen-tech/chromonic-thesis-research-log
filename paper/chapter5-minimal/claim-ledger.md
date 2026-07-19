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
| D1 | At fixed `rho,w_2`, mass and `P4,P6,...` can be locally eliminated when their Jacobian is invertible and the spectral tail is normalizable. | Conditional exact finite-modal theorem | Implicit-function theorem applied to the exact spectral residual | `check_chapter5_wlc_infinite_common_tangent.py` stable-residual gate | A neighborhood of each nondegenerate finite-basis state | Global elimination across folds or tail poles |
| D2 | Stationarity of `Fbar(rho,w_2)` is equivalent to the remaining `P2` field equation when the constrained `P2` response is nonzero. | Conditional exact finite-amplitude theorem | Legendre correction and constrained differentiation | Leading residual and centered derivative gates | Exact in aggregate length at fixed angular basis | Elementary closed-form binodal densities |
| D3 | `partial_w Fbar_N=0`, `mu_I=mu_N`, and `Pi_I=Pi_N` are equivalent to the complete nonlinear binodal residuals. | Conditional exact implicit theorem | `mu=-lambda_phys`, `Pi=rho mu-Fbar`, and D2 | Multiplier, pressure, tangent, and tail gates | Locally nondegenerate, normalizable endpoints | Existence or uniqueness for arbitrary parameters |
| D4 | The baseline `l_p=10` endpoint closes the finite-amplitude common tangent. | Reproducible numerical identity | D1-D3 | All common-tangent checker markers under warnings-as-errors | `beta=1,J=0,d=1,U=0`, retained `P12` basis | A continuum angular or material-specific theorem |
| E1 | If the full square coexistence Jacobian is nonsingular at a normalizable exact root, a locally unique smooth binodal branch exists near that root. | Conditional exact finite-modal theorem | Implicit-function theorem for all field, mass, multiplier, and pressure residuals | `check_chapter5_wlc_branch_certificates.py` pointwise Jacobian gate | A neighborhood whose existence follows from nondegeneracy | A computed neighborhood radius or uniform theorem in `l_p` |
| E2 | The nine retained endpoints have closed residuals, positive numerical minimum singular values, converged Jacobian steps, converged angular errors, and positive tail gaps. | Numerical pointwise evidence | E1 supplies the interpretation, not the numerical fact | Nine-row full-Jacobian table under warnings-as-errors | The sampled endpoints `l_p=10,...,300` in their retained even bases | Uniqueness at unsampled persistence lengths |
| E3 | The sampled neighborhoods cover `10<=l_p<=300` geometrically, but uniform local uniqueness is not certified. | Reproducible fail-closed result | A true atlas requires quantitative IFT radii | Geometric-overlap true, radius-certificate false, uniform-uniqueness false | The distinction between a sample cover and a certified local atlas | Treating chosen half-widths as proved IFT radii |
| E4 | Multistart recovers one physical branch in the declared bounded domain, but bounded global uniqueness and convex-hull selection are not certified. | Reproducible fail-closed result | Branch enumeration needs residual/Jacobian interval extensions; a global thermodynamic verdict additionally needs interval potential bounds and a common-control convex-envelope construction | Physical candidate recovered; interval-extension, coverage, global-uniqueness, and convex-hull gates fail closed | `1<=rho_I<=2.2`, `2<=rho_N<=3.5`, `0.3<=S_N<0.999`, `tau>=0.02` at the checked baseline | Absence of disconnected branches or a global minimum theorem |
| B1 | `L_n=log[sum_i a_i exp(n t_i)]-n t_I`. | Exact finite-modal, exact-in-length identity | Spectral WLC population at a stationary endpoint | Fractionation reconstruction and spectral residual gates | Every `n>=1` at each validated finite angular basis | Continuum angular theorem |
| B2 | Normalizable tails and `Delta t>0` imply eventual nematic enrichment. | Exact implication | Dominant spectral exponent in B1 | Positive relative tail at 9/9 endpoints | Sufficiently long chains, not every chain length | Universal short-chain enrichment |
| B3 | The mean-length ratio grows from `1.42952` to `6.23737` on the checked branch. | Numerical branch evidence | None beyond B1 | Physical roots, pressure direction, and paired-modal errors | The nine endpoints `l_p=10,...,300` | Monotonicity for all parameters or materials |
| C1 | `tau>0` implies a normalizable all-length nematic population and finite mean length. | Exact finite-modal implication | Spectral radius below one | Positive tail gap at 9/9 endpoints | Every validated finite-persistence endpoint | Existence for every finite `l_p` |
| C2 | `rho_N~l_p^(1/5)`, `<n>_N~l_p^(1/2)`, `tau~l_p^(-1/2)`, `1-S_N~l_p^(-4/5)`. | Conditional controlled asymptotic | Harmonic polar boundary layer, pressure equality, annealed balance | Predetermined high-window exponent intervals and paired-modal continuation | Leading powers if the tracked branch enters the derived high-rigidity regime | Converged prefactors or uniform nonlinear remainder |
| C3 | Finite flexibility regularizes pointwise, while the rigid limit is singular. | Exact endpoint fact plus conditional asymptotic | C1 and C2 | Positive finite gaps and closing high-window trend | Tracked axisymmetric branch | Uniform regularization as `l_p->infinity` |
| S1 | The axisymmetric endpoint is locally stable to retained full-sphere modes through degree 12. | Finite-modal local theorem | Reduced Hessian with analytic rotational tangent projection | `check_chapter6_spherical_wlc_axisymmetric_stability.py --mode full` | Zero-endcap, homogeneous endpoint, retained real harmonics | Continuum or global Chapter 6 phase selection |
| S2 | A continuum angular verdict requires an interval finite quotient bound plus outward source, high-tail, low-block, and Goldstone-projector enclosures. | Exact conditional min--max theorem and fail-closed implementation | Fredholm compact correction and physical quotient | `check_chapter5_wlc_q0_fredholm.py` reports all missing enclosures | Baseline `l_p=10` finite rows and the stated sufficient condition | Treating positive `L=4,8,12` trends as continuum coercivity |
| S3 | The homogeneous free energy does not identify finite-wavevector stability because distinct positive normalized spatial kernels can share `H(0)` and give opposite `H(q)` verdicts. | Exact model-identifiability counterexample | Gaussian and slab spatial completions with equal zero-wavevector normalization | `check_chapter5_wlc_wavevector_identifiability.py` | The absence of a spatial Fourier kernel in the homogeneous model | A prediction of actual smectic or columnar instability |
| S4 | The displayed normalized degree-12 physical quotient matrix has an Arb-certified binary64-entry-box lower bound of `0.42`. | Rigorous finite-matrix arithmetic certificate | Symmetric two-ULP entry enclosure and 192-bit interval `LDL^T` | `check_chapter5_wlc_arb_quotient.py` | The 88-dimensional reconstructed binary64 matrix | An interval enclosure of the upstream WLC source, finite-difference Hessian, exact Goldstone quotient, or continuum operator |
| S5 | At baseline `l_p=10`, the heat-semigroup/Sobolev refinement first opens its declared finite source target at `L=200`, with candidate error `0.02853` inside working radius `0.04` and positive low-variation budget `0.05657`. | Exact analytic tail plus finite-center diagnostic | WLC `H1` envelope and Onsager recurrence over `L=80,120,160,200` | `check_chapter5_wlc_source_sobolev.py --mode full` | Baseline source and declared cutoff schedule | A certified low-block derivative, enclosed continuum stationary source, or continuum coercivity |
| S6 | The baseline fixed-mass `P2` fourth response is Arb enclosed and its diagonal variation charge `0.03588` fits the finite budget, but generic polarization gives `0.38271` and cannot certify the full low tensor. | Rigorous one-direction interval result and proof-route no-go | 128-bit Arb all-length fixed-mass jet | `check_chapter5_wlc_arb_low_block.py --mode full` | `L=200`, one whitened `P2` direction | A mixed low-mode tensor bound, physical instability, continuum source enclosure, or continuum coercivity |
| S7 | A low-Jacobian/high-identity two-block preconditioner converts certified response and residual bounds into directed-rounding radii inequalities; the real `L=400`, retained-`P100` constants close algebraically for a deliberately conservative but uncertified low-variation trial. | Exact conditional radii theorem plus finite scale diagnostic | Positive covariance cross-block bound, exact Onsager high-sector rescaling, and componentwise contraction | `test_chapter5_wlc_preconditioned_source.py`, `test_chapter5_wlc_high_sector.py`, and the preconditioned-source record | Requires independently certified center low block, full low variation, high block, residual, and working ball | Treating the low-variation trial, four-direction tensor, or algebraic closure alone as a continuum source enclosure |

## Evidence Files

- Proposition A data: [data/spinodal.csv](data/spinodal.csv)
- Proposition B data: [data/fractionation.csv](data/fractionation.csv)
- Proposition C data: [data/rigid-scaling.csv](data/rigid-scaling.csv)
- Full derivation record: [main theorem package](../../research_log/2026-07-14-chapter5-wlc-main-theorem-package.md)
- Exact all-length closure: [infinite-length record](../../research_log/2026-07-14-chapter5-wlc-infinite-length.md)
- Rigid-limit derivation: [rigid-limit record](../../research_log/2026-07-14-chapter5-wlc-infinite-rigid-limit.md)
- Finite-amplitude binodal reduction: [common-tangent record](../../research_log/2026-07-18-chapter5-wlc-infinite-common-tangent.md)
- Local and bounded branch certificates: [branch-certificate record](../../research_log/2026-07-18-chapter5-wlc-branch-certificates.md)
- Continuum and finite-wavevector stability boundary: [continuum-competitor record](../../research_log/2026-07-19-chapter5-wlc-continuum-competitors.md)
- Arb finite-quotient lower bound: [Arb quotient record](../../research_log/2026-07-19-chapter5-wlc-arb-q0-quotient.md)
- Baseline WLC Sobolev source refinement: [source-Sobolev record](../../research_log/2026-07-19-chapter5-wlc-source-sobolev.md)
- Baseline Arb low-block diagnostic: [Arb low-block record](../../research_log/2026-07-19-chapter5-wlc-arb-low-block.md)
- Preconditioned continuum-source reduction: [preconditioned-source record](../../research_log/2026-07-19-chapter5-wlc-preconditioned-source.md)

## Fixed Prohibitions

The paper does not establish a **uniform nonlinear binodal theorem** or
**global existence of the implicit binodal**,
**uniqueness for every persistence length**, **converged rigid-limit
prefactors**, a **continuum full-sphere theorem**, a **specific chromonic
material prediction**, or **solvent/salt/counterion/crowding physics**.

The paper also does not claim elementary closed-form coexistence densities,
identify the spinodal with the binodal, prove global
phase selection, turn geometric sample overlap into a certified IFT radius,
exclude disconnected branches in the bounded domain, prove uniform angular
convergence as `l_p->infinity`, or fit any experimental chromonic data.
