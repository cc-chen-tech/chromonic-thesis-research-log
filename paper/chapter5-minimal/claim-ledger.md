# Chapter 5 Minimal Paper Claim Ledger

This ledger fixes the scope of every central statement in
[manuscript.md](manuscript.md). "Exact-in-length" means that aggregate length
is summed over every `n >= 1`; it does not mean continuum-exact in the angular
basis. The shared physical assumptions, exclusions, baseline controls, and
claim limits are frozen in the standalone
[model-boundary.md](model-boundary.md).

| ID | Statement | Claim level | Analytic source | Numerical gate | Established scope | Forbidden stronger interpretation |
|---|---|---|---|---|---|---|
| A1 | `chi_n(a)=2/a-2[1-exp(-an)]/(a^2 n)` is the isotropic WLC `P2` susceptibility. | Exact analytic | WLC tangent propagator and isotropic `P2` projection | `check_chapter5_wlc_bifurcation.py` | All chain lengths and finite `l_p` in the fixed axisymmetric second-virial model | A nonlinear binodal formula |
| A2 | `(d pi/16) sum_n n rho_n chi_n(3/l_p)=1` is the isotropic `P2` spinodal. | Exact local stability | Diagonal even-Legendre spectrum | Leading-mode, residual, cutoff, rigid-equation, and Jacobian gates | Isotropic state on the fixed model line | Equality with first-order coexistence densities |
| A3 | Long-WLC response saturates at `2 l_p/3`. | Controlled analytic limit | Expansion of `chi_n` for `n/l_p -> infinity` | Eight endpoint all-length table | Single-chain linear response | Uniform saturation of nonlinear nematic order |
| D1 | At fixed `rho,w_2`, mass and `P4,P6,...` can be locally eliminated when their Jacobian is invertible and the spectral tail is normalizable. | Conditional exact finite-modal theorem | Implicit-function theorem applied to the exact spectral residual | `check_chapter5_wlc_infinite_common_tangent.py` stable-residual gate | A neighborhood of each nondegenerate finite-basis state | Global elimination across folds or tail poles |
| D2 | Stationarity of `Fbar(rho,w_2)` is equivalent to the remaining `P2` field equation when the constrained `P2` response is nonzero. | Conditional exact finite-amplitude theorem | Legendre correction and constrained differentiation | Leading residual and centered derivative gates | Exact in aggregate length at fixed angular basis | Elementary closed-form binodal densities |
| D3 | `partial_w Fbar_N=0`, `mu_I=mu_N`, and `Pi_I=Pi_N` are equivalent to the complete nonlinear binodal residuals. | Conditional exact implicit theorem | `mu=-lambda_phys`, `Pi=rho mu-Fbar`, and D2 | Multiplier, pressure, tangent, and tail gates | Locally nondegenerate, normalizable endpoints | Existence or uniqueness for arbitrary parameters |
| D4 | The baseline `l_p=10` endpoint closes the finite-amplitude common tangent. | Reproducible numerical identity | D1-D3 | All common-tangent checker markers under warnings-as-errors | `beta=1,J=0,d=1,U=0`, retained `P12` basis | A continuum angular or material-specific theorem |
| D5 | For fixed normalizable endpoints `rho_I<rho_N`, every parent density inside the tie line has the unique phase fraction `phi_N=(rho_0-rho_I)/(rho_N-rho_I)`. | Exact derived one-component lever theorem | Conservation of the single annealed molecular-density control | Endpoint, midpoint, tail, reconstruction, and outside-domain gates | Parent densities on one already solved I/N tie line | An additional binodal condition, endpoint uniqueness, or a quenched multicomponent lever rule |
| D6 | Appending the parent lever equation to all internal and coexistence residuals gives a block-triangular monolithic system whose phase-fraction diagonal is `rho_N-rho_I>0`; endpoint solve plus exact lever reduction is equivalent to solving that system jointly. | Exact finite-modal, exact-in-length reduction | Block-triangular Jacobian and one-component conservation | Unified residual maximum `7.22e-9`, positive fraction Jacobian, and endpoint/midpoint checks | One normalizable nondegenerate I/N tie line and parents within it | Parent-dependent binodal endpoints, global endpoint uniqueness, or a multicomponent lever theorem |
| D7 | At the preselected parent density `rho_0=2.0`, the same nine-point endpoint continuation gives one strictly internal phase fraction at every `l_p=10,...,300`, without re-solving or fitting the endpoints. | Reproducible finite-modal branch evidence plus exact lever reduction | D5-D6 applied pointwise to the existing paired-modal continuation | Nine-row parent table; maximum unified residual `1.33e-5`, zero displayed lever residual, positive tail gaps, physical crossings, and modal error below `5e-4` | The fixed parent section of the tracked branch and its nine retained angular bases | A continuum-angular branch, a parent-dependent binodal, or existence and uniqueness between sampled persistence lengths |
| E1 | If the full square coexistence Jacobian is nonsingular at a normalizable exact root, a locally unique smooth binodal branch exists near that root. | Conditional exact finite-modal theorem | Implicit-function theorem for all field, mass, multiplier, and pressure residuals | `check_chapter5_wlc_branch_certificates.py` pointwise Jacobian gate | A neighborhood whose existence follows from nondegeneracy | A computed neighborhood radius or uniform theorem in `l_p` |
| E2 | The nine retained endpoints have closed residuals, positive numerical minimum singular values, converged Jacobian steps, converged angular errors, and positive tail gaps. | Numerical pointwise evidence | E1 supplies the interpretation, not the numerical fact | Nine-row full-Jacobian table under warnings-as-errors | The sampled endpoints `l_p=10,...,300` in their retained even bases | Uniqueness at unsampled persistence lengths |
| E3 | The sampled neighborhoods cover `10<=l_p<=300` geometrically, but uniform local uniqueness is not certified. | Reproducible fail-closed result | A true atlas requires quantitative IFT radii | Geometric-overlap true, radius-certificate false, uniform-uniqueness false | The distinction between a sample cover and a certified local atlas | Treating chosen half-widths as proved IFT radii |
| E4 | Float64 multistart recovers candidate hits near the tracked physical solution after an observable post-filter, but it neither counts branches nor certifies bounded global uniqueness or convex-hull selection. | Reproducible fail-closed numerical diagnostic | The coordinate search box and the `S_N,tau` post-filter are distinct; rigorous enumeration needs directed residual/Jacobian interval extensions, while a thermodynamic verdict additionally needs interval potential bounds and a common-control convex-envelope construction | Near-root separation regression; distinct-branch count unavailable; every float64 interval, coverage, global-uniqueness, and convex-hull gate fails closed | Baseline coordinate box `1<=rho_I<=2.2`, `2<=rho_N<=3.5`, `-3<=w_2<=-0.05`, `|w_{4+}|<=1`, `0.05<=lambda<=5`, followed by `0.3<=S_N<0.999`, `tau>=0.02` filtering | Absence of disconnected branches, completeness of the physical-state parameterization, or a global minimum theorem |
| E5 | The baseline `l_p=10`, retained-`P20` complete coexistence residual has exactly one zero in the componentwise radius-`1e-6` box around the saved endpoint. | Rigorous finite-modal, exact-in-length local theorem | Arb analytic Gaunt/Onsager data, all-length resolvent derivatives, full-box Jacobian enclosure, and directed-rounding Krawczyk inclusion | `check_chapter5_wlc_arb_local_root.py`; relative image radius `0.12040`, positive tail-gap lower bounds | One 13-dimensional local box at `beta=1,J=0,d=1,U=0` | A continuum-angular root, uniqueness at other `l_p`, a uniform branch atlas, or global phase selection |
| E6 | In affine tangent coordinates, the same `P20` finite-modal root continues uniquely for `|log(l_p/10)|<=1e-5`. | Rigorous finite-modal, exact-in-length parametric theorem | Arb enclosure of `F_x`, `F_log(lp)`, tangent-integrated predictor residual, and uniform Krawczyk inclusion | `check_chapter5_wlc_arb_local_root.py`; tube relative image radius below `0.69`; width `3e-5` fails closed | One small nonzero neighborhood of the baseline branch | Coverage of `10<=l_p<=300`, an angular-continuum branch, or global uniqueness |
| E7 | The rigorous tube atlas does not cover `10<=l_p<=300`; its first uncovered interval begins at `10 exp(1e-5)=10.0001000005...`. | Rigorous fail-closed coverage result | Exact union of certified log-persistence intervals | `check_chapter5_wlc_arb_local_root.py`; `sampled_interval_atlas_complete=false` | The current finite-modal parametric certificates | Treating numerical sample overlap or chosen radii as a certified atlas |
| B1 | `L_n=log[sum_i a_i exp(n t_i)]-n t_I`. | Exact finite-modal, exact-in-length identity | Spectral WLC population at a stationary endpoint | Fractionation reconstruction and spectral residual gates | Every `n>=1` at each validated finite angular basis | Continuum angular theorem |
| B2 | Normalizable tails and `Delta t>0` imply eventual nematic enrichment. | Exact implication | Dominant spectral exponent in B1 | Positive relative tail at 9/9 endpoints | Sufficiently long chains, not every chain length | Universal short-chain enrichment |
| B3 | The mean-length ratio grows from `1.42952` to `6.23737` on the checked branch. | Numerical branch evidence | None beyond B1 | Physical roots, pressure direction, and paired-modal errors | The nine endpoints `l_p=10,...,300` | Monotonicity for all parameters or materials |
| C1 | `tau>0` implies a normalizable all-length nematic population and finite mean length. | Exact finite-modal implication | Spectral radius below one | Positive tail gap at 9/9 endpoints | Every validated finite-persistence endpoint | Existence for every finite `l_p` |
| C2 | `rho_N~l_p^(1/5)`, `<n>_N~l_p^(1/2)`, `tau~l_p^(-1/2)`, `1-S_N~l_p^(-4/5)`. | Conditional controlled asymptotic | Harmonic polar boundary layer, pressure equality, annealed balance | Predetermined high-window exponent intervals and paired-modal continuation | Leading powers if the tracked branch enters the derived high-rigidity regime | Converged prefactors or uniform nonlinear remainder |
| C3 | Finite flexibility regularizes pointwise, while the rigid limit is singular. | Exact endpoint fact plus conditional asymptotic | C1 and C2 | Positive finite gaps and closing high-window trend | Tracked axisymmetric branch | Uniform regularization as `l_p->infinity` |
| S1 | The axisymmetric endpoint is locally stable to retained full-sphere modes through degree 12. | Finite-modal local theorem | Reduced Hessian with analytic rotational tangent projection | `check_chapter6_spherical_wlc_axisymmetric_stability.py --mode full` | Zero-endcap, homogeneous endpoint, retained real harmonics | Continuum or global Chapter 6 phase selection |

## Evidence Files

- Proposition A data: [data/spinodal.csv](data/spinodal.csv)
- Proposition B data: [data/fractionation.csv](data/fractionation.csv)
- Fixed-parent branch data: [data/parent-branch.csv](data/parent-branch.csv)
- Proposition C data: [data/rigid-scaling.csv](data/rigid-scaling.csv)
- Full derivation record: [main theorem package](../../research_log/2026-07-14-chapter5-wlc-main-theorem-package.md)
- Exact all-length closure: [infinite-length record](../../research_log/2026-07-14-chapter5-wlc-infinite-length.md)
- Rigid-limit derivation: [rigid-limit record](../../research_log/2026-07-14-chapter5-wlc-infinite-rigid-limit.md)
- Finite-amplitude binodal reduction: [common-tangent record](../../research_log/2026-07-18-chapter5-wlc-infinite-common-tangent.md)
- Exact-in-length parent tie line: [parent-state record](../../research_log/2026-07-25-chapter5-wlc-infinite-parent-tie-line.md)
- Fixed-parent continuation section: [parent-branch record](../../research_log/2026-07-25-chapter5-fixed-parent-branch.md)
- Local and bounded branch certificates: [branch-certificate record](../../research_log/2026-07-18-chapter5-wlc-branch-certificates.md)
- Rigorous baseline finite-modal root: [Arb local-root record](../../research_log/2026-07-25-chapter5-wlc-arb-local-root.md)

## Fixed Prohibitions

The paper does not establish a **uniform nonlinear binodal theorem** or
**global existence of the implicit binodal**,
**uniqueness for every persistence length**, **converged rigid-limit
prefactors**, a **continuum full-sphere theorem**, a **specific chromonic
material prediction**, or **solvent/salt/counterion/crowding physics**.

The paper also does not claim elementary closed-form coexistence densities,
identify the spinodal with the binodal, prove global
phase selection, turn geometric sample overlap into a certified IFT radius,
exclude disconnected branches in the declared coordinate box plus post-solve
filter, prove uniform angular
convergence as `l_p->infinity`, or fit any experimental chromonic data.
