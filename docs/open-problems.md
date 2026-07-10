# Open Problems From Chapters 1-6

This file turns the thesis's unresolved points into concrete research tasks.

## P1. Close the Onsager Nematic Equations

Thesis location: Chapter 5, especially Sections 5.4 and 5.5.

The thesis derives a polydisperse Onsager excluded-volume formulation but leaves
two questions unresolved:

- What are the useful eigenfunctions or numerical representation of the
  operator acting on the angular distribution?
- How should the coupled self-consistent equations for `H(theta)` and
  `lambda_1` be solved?

Working hypothesis:

The useful analytic eigenfunctions of the bare `|sin gamma|` kernel are
spherical harmonics, reducing to Legendre modes in the uniaxial ansatz. The
nematic instability channel is `P_2(cos theta)`. This does not by itself solve
the thesis model, because `H(theta)` is coupled nonlinearly to the length
distribution and to `lambda_1`.

Deliverable:

- A single-phase nematic solver producing `n_l`, `f_l(theta)`, order parameter
  `S_l`, average length, and free energy for fixed model parameters.
- A theory log deriving the finite residual for `H(mu_i)` and `lambda_1`, then
  its linearization around the isotropic state.

Current progress:

- `research_log/2026-07-05-chapter5-6-theory-resolution-design.md` resets the
  next step to a theory-first closure: Chapter 5 single-phase residual,
  phase-resolved I-N coexistence root, Chapter 6 arbitrary-orientation entropy,
  and unified Onsager/Maier-Saupe free energy.
- `research_log/2026-07-06-chapter5-equations-to-closed-finite-system.md`
  re-anchors the Chapter 5/6 work in the thesis formulas: the
  definition-consistent `(H, beta lambda_1)` residual, the limitation of the
  `Ghat` eigenproblem, the thermodynamic I-N conditions, the Chapter 6
  `g_eff[f]` arbitrary-orientation entropy route, and the unified
  Onsager/Maier-Saupe free-energy structure.
- `research_log/2026-07-06-chapter5-common-tangent-theory-closure.md`
  records the theory-first answer to the Chapter 5 critique. The `Ghat`
  question is now separated into a linear Legendre-spectrum problem, while the
  real nematic state is a nonlinear `(H, beta lambda_1)` residual. The I-N
  coexistence problem is specified as a length-resolved common-tangent root in
  `rho_l^I`, `rho_l^N`, phase fraction, chemical potentials, pressure, lever
  rule, and nematic ODF stationarity. The note also fixes how 2019-present
  work may enter: only as method guidance or derivative-consistent
  free-energy terms, not as a replacement for Lu's equations.
- `research_log/2026-07-06-chapter5-derivative-consistent-free-energy-ledger.md`
  turns that common-tangent requirement into an auditable code object:
  `Chapter5CoexistencePhaseState.derivative_contributions` now records, for
  each nonideal term, the free-energy density contribution, length-resolved
  chemical-potential shifts, and the pressure shift computed by
  `Delta Pi = sum_l rho_l Delta mu_l - Delta f`. This is the required gate
  before treating solvent, counterion, crowding, Parsons-Lee, or mean-field
  terms as physical closures rather than pressure-only or `mu_l`-only
  diagnostic patches. The same ledger is now lifted to the two-phase level by
  `chapter5_in_coexistence_derivative_contribution_table(...)`, which reports
  each term's contribution to `mu_l^N - mu_l^I`, `Pi_N - Pi_I`, and
  `f_N - f_I` before summing them into the full common-tangent residual. The
  boundary cloud/shadow residual now also carries a term table including
  `base_stack_mix_orient`, so the current nontrivial boundary-collapse case can
  be decomposed into base Chapter 5 contributions versus optional physical
  control terms. `diagnose_chapter5_cloud_shadow_physical_response_summary`
  further identifies the current mechanism target as a positive nematic-cloud
  osmotic offset that should not distort the already small length-resolved
  chemical-potential residual. That target is now bridged to the unified
  reservoir model by
  `diagnose_chapter5_cloud_shadow_unified_reservoir_mechanism(...)`, which
  builds the unified mechanism ledger, solves the order-coupled Langmuir
  reservoir target, and replays the resulting cloud offset on the actual
  Chapter 5 boundary residual without changing the length-resolved `mu_l`
  vector. This is still a mechanism-derivation target, not a completed
  microscopic binodal theory.
- `research_log/2026-07-06-core-theory-derivation-reset.md` records the
  post-critique reset away from data plumbing: keep both the
  definition-consistent and literal-printed Chapter 5 `H(theta)` residuals,
  derive the I-N binodal from length-resolved `mu_l` and `Pi`, and treat the
  Chapter 6 arbitrary-orientation entropy as
  `g_parallel_lattice(L) + Delta g_orientation[f]` rather than equating the
  continuous Onsager angular excluded volume directly with the aligned
  lattice factor `2L - 1`.
- `research_log/2026-07-06-core-theory-next-derivation-design.md` tightens the
  next step after the critique: PDF/thesis page references are separated, the
  Chapter 5 task is fixed as the nonlinear finite residual for
  `(H, beta lambda_1)` plus a length-resolved common-tangent binodal, the
  Chapter 6 task is the `g_eff[f]` bridge from aligned lattice entropy to
  arbitrary orientation, and 2019-present work is restricted to method and
  derivative-consistent physical free-energy terms.
- `research_log/2026-07-06-sota-gap-audit-for-chapters-1-6.md` maps the six
  thesis open problems against 2019-present work. It separates what recent
  work can supply directly (Legendre/modal and natural-iteration ODF methods,
  Parsons-Lee/finite-density scaffolds, solvent/counterion/crowding free-energy
  mechanisms) from what remains unresolved (an interior derivative-consistent
  binodal and a derived one-mechanism source for the needed `a_N`, `k_N`, and
  `omega_N` channels). It identifies the next concrete design target as a
  Chapter 6 pair-matrix cloud/shadow root using the same `F -> mu_l, Pi`
  acceptance standard.
- `research_log/2026-07-06-chapter5-residual-variant-audit.md` makes that
  Chapter 5 ambiguity executable. The definition-consistent field equation
  closes on the tested isotropic and nematic modal branches
  (`1.7e-6` and `4.1e-7` max field residual), while the literal printed
  quotient leaves large field residuals (`0.537` and `0.0529`). The default
  single-phase backend should therefore remain the definition-consistent
  residual; the printed form is now only an erratum/regression diagnostic.
- `research_log/2026-07-06-chapter5-p2-residual-linearization-bridge.md`
  closes the linear `Ghat` part against the actual finite residual:
  `Kbar[P2] = -pi/32 P2`, so the definition-consistent field-update gain is
  `d rho pi <l^2> / 16`, and the residual Jacobian coefficient is
  `1 - d rho pi <l^2> / 16`. At the computed critical point
  `d_rho = 3.80780557159`, the analytic gain is `1` and the finite-difference
  residual check agrees to about `1.8e-6`. This means the remaining Ch.5
  problem is the nonlinear modal/binodal solve, not the `Ghat` eigenbasis.
- `research_log/2026-07-06-chapter5-legendre-mode-stability-ledger.md` extends
  that bridge from `P2` to the even Legendre spectrum. At the same critical
  branch, `P2` is the leading and first unstable mode with gain `1`, while
  `P4`, `P6`, and `P8` have gains `0.125`, `0.0390625`, and `0.0170898`.
  Thus the `Ghat` spectrum now justifies the observed nonlinear modal route:
  the nematic branch emerges through `P2`, and higher modes enter as stable
  nonlinear corrections.
- `research_log/2026-07-06-chapter5-near-critical-modal-branch.md` connects
  that linear threshold to nonlinear self-consistency. Solving
  `R_def(c0,c2,c4,c6,beta lambda_1)=0` for
  `d_rho/d_rho_crit - 1 = 0.002...0.02` gives converged modal roots with
  maximum residual `2.31e-11`; the `P2` coefficient grows monotonically from
  `4.91e-4` to `5.46e-3` and is nearly linear in the reduced distance. This is
  the first controlled nonlinear branch emerging from the `P2` instability and
  should be the single-phase backend for binodal continuation.
- `research_log/2026-07-07-chapter5-landau-amplitude-expansion.md` compresses
  that branch into a near-critical Landau amplitude relation. With
  `epsilon = d_rho/d_rho_crit - 1` and `A = c2`, the fitted local forms are
  `A ~= 0.270545 epsilon + 0.135465 epsilon^2` and
  `epsilon ~= 3.69350 A - 6.19030 A^2`, with about `10%` maximum relative
  branch-prediction error over `epsilon = 0.002...0.02`. This is the current
  theory-first partial analytic closure: `Ghat` gives the `P2` critical mode,
  while the nonlinear finite residual supplies the Landau branch. It is not a
  closed-form formula for the full `H(theta)` and does not replace the
  length-resolved I-N common-tangent problem.
- `research_log/2026-07-07-chapter5-landau-projection-derivation.md` records
  the theory behind that fit. The Chapter 5 residual is treated as a nonlinear
  finite-dimensional map `R(h, lambda; d_rho) = 0`; at `d_rho_c` its
  linearization has a one-dimensional `P2` kernel, while `P4`, `P6`, and
  higher even modes remain stable. This gives a Lyapunov-Schmidt/Landau
  reduction in which `P0`, `P4`, `P6`, and `lambda` are slaved to the critical
  amplitude `A`. The resulting nonzero branch obeys
  `epsilon = b1 A + b2 A^2 + ...`; the next theory-first upgrade is to compute
  `b1,b2,...` from residual derivative tensors rather than from nearby-root
  fits.
- `research_log/2026-07-07-chapter5-landau-derivative-tensor.md` implements
  that upgrade for the leading coefficient. The finite residual derivative
  diagnostic computes `J = D_x R`, the critical second derivative `R_AA`, the
  stable second-order slaving vector for `(c0,c4,c6,beta lambda_1)`, and the
  isotropic-branch derivative of the P2 linear coefficient. It gives
  `epsilon ~= 3.62714510977 A`, within about two percent of the nearby-root
  fit `3.69350441612 A`. The same diagnostic now computes the adjoint
  critical covector; after P2 normalization its non-P2 entries are below
  `1e-6`, and the adjoint projection changes the reduced quadratic coefficient
  by only `2.04e-13`. It also computes the mixed `A epsilon` stable slaving
  vector with residual `1.06e-22`, closing the stable piece tied to
  `R_Aepsilon`, and the critical third derivative
  `P R_AAA = -12.9681179252` with adjoint-projected value
  `-12.9681161638`. The epsilon derivative of the second-order slaving block
  is also computed as
  `(-0.0718123349888, 0, -0.346924654457, -0.000454467017453, 0.000312227679071)`
  with residual `8.88e-16`. Thus the remaining analytic work is not a
  projection mistake. The same diagnostic now evaluates the direct cubic
  adjoint-projection ladder on `x0 +/- A P2 + A^2 y20`; the estimates are
  negative but precision-limited
  `(-30.1413, -12.3477, -8.2415, -4.6660)`, so the status is
  `precision_limited_cubic_projection_not_full_b2`. The same pass now
  assembles the first Lyapunov-Schmidt `b2` ladder using `L2`, `B1`, and that
  cubic projection:
  `(-63.2672, -20.9625, -11.1999, -2.6991)`. This brackets the reduced-branch
  target `-6.2027`, but the spread is still too large to call it a
  tensor-derived coefficient. A medium-amplitude window fit
  `C(A) = C0 + c2 A^2 + c4 A^4` over `A = 0.0014...0.0032` gives
  `C0 = -6.17378522139` and
  `b2_refined = -6.28390619466`, within `1.31%` of the reduced-branch target.
  This is a useful branch-matching diagnostic, but it is not a final
  coefficient.
- `research_log/2026-07-08-chapter5-landau-b2-refinement-scan.md` performs
  that first stability check. The best point remains the 56-point grid with
  the medium window `A = 0.0014...0.0032`, giving
  `b2 = -6.28390619466` and relative error `0.0131` against the reduced
  branch. But the scan is explicitly not stable: the 40-point grid gives
  `-19.4954` and `-26.2272`, and the alternate 56-point window gives
  `-9.5486`; adding the 72-point grid against the same canonical target gives
  `-1.7944` and `-3.8808`. The status is therefore
  `window_grid_step_sensitive_but_branch_matched`: there is a genuine
  branch-matching tensor estimate, but high-grid drift is visible and this is
  not yet a grid/window independent Chapter 5 coefficient. A subsequent
  linear-leak correction identifies the main numerical pathology: the raw
  cubic ladder contains `L0/A^2` contamination from the small nonzero
  projected critical Jacobian `L0 = -7.30080735008e-06`. Subtracting that term
  stabilizes the cubic coefficient to about `-0.94` with spread `0.00303`,
  but the corrected assembled value becomes `b2 = +6.1595`, opposite in sign
  to the reduced-branch target. At that stage this appeared to mean that the
  cubic Lyapunov-Schmidt assembly was missing a third-order stable-slaving or
  projection contribution. The
  derivative diagnostic now exposes the corrected stable cubic residual
  `(3.7292759363, 0, -0.947028566615, -0.285627010745, -11.7512815205)` and
  solves the corresponding third-order stable slaving vector
  `(-2.39228020867, 0, 1.08232886534, 0.297239587975, 3.56700049786)` with
  residual `4.44e-16` and projection leak `1.53e-11`. This makes the next
  task a formula audit. That audit is now quantified: the reduced-branch
  target `b2 = -6.20267972571` requires scalar cubic projection
  `-6.13962087866`, while the corrected cubic mean is only
  `-0.940008217773`, leaving a missing cubic contribution
  `-5.19961266089`. The direct `P J z3` route shifts `b2` by only
  `3.63e-11`, and the same-order `P J (b1 dy20/depsilon)` projection is only
  `-1.06e-12`; together the stable-linear projection contributes just
  `1.42e-11`, leaving the cubic gap unchanged at `-5.1996126609`. Under the
  now-superseded negative branch target, the apparent term would have had to
  come from explicit mixed third-order tensor contractions rather than the
  solved stable linear block itself. The corrected
  cubic path has also been checked directly:
  `P D2R[e,y20] = 1.21981165695` and
  `P D3R[e,e,e]/6 = -2.16135269397`, giving
  `C0_split = -0.94154103702`, within `0.00153` of the corrected cubic mean.
  Thus the missing `-5.1996` is not a failure to include `D2[e,y20]` in the
  local cubic path. But the branch target itself is now flagged as
  finite-window sensitive: the no-intercept reduced-branch fit gives
  `b2 = -6.20267972571`, while the same four points with an intercept give
  `epsilon ~= 0.000263229486 + 3.48469272652 A + 23.8936445737 A^2`. Thus the
  next step is not to force the tensor formula to match `-6.2027`; it is to
  run a smaller-amplitude/intercept-stability reduced branch scan and only then
  decide which scalar Lyapunov-Schmidt contraction is missing.
- `research_log/2026-07-10-chapter5-landau-asymptotic-branch.md` completes that
  smaller-amplitude audit and changes the conclusion. The old azimuthal
  kernel-matrix residual has a fixed isotropic baseline
  `9.15415648979e-07`; after division by `A^2`, that offset forces the raw
  Newton solve onto a root with `epsilon` not tending to zero. The corrected
  coordinates
  `x = x_iso(epsilon) + A e2 + A^2 y`, `epsilon = A eta` remove the exact
  isotropic branch, and the Onsager operator is applied through its analytic
  Legendre spectrum rather than the two-dimensional kernel matrix. On
  `A = 5e-5...4e-4`, the result is
  `b1_fit = 3.62714516526` and `b2_fit = +6.16201242289`; fixing the analytic
  `b1` gives `b2 = +6.16220826970`. The derivative tensor gives
  `b2 = +6.15951262315`, only `4.06e-4` relative error from the free fit.
  Doubling the amplitude window changes the fit only to `+6.1681857`.
  Therefore the corrected tensor assembly is closed: the old `-6.2027`
  target and apparent missing cubic projection `-5.1996` were quadrature-
  branch artifacts, not missing mixed derivatives. The local Chapter 5 result
  is now `epsilon = 3.62714511 A + 6.16 A^2 + O(A^3)`; the remaining theory
  problem is the phase-resolved I-N common tangent, not the local `b2`
  contraction.
- `research_log/2026-07-10-chapter5-cloud-shadow-functional.md` now supplies
  the first common tangent from a single length- and orientation-resolved
  Chapter 5 functional. Unlike the older fixed-ODF scaffold, every trial
  shadow density vector re-minimizes the length-dependent ODF, and the same
  functional generates `mu_l`, `Pi`, and
  `f_l proportional to exp[-2 d rho_mol l H]`. A monodisperse normalization
  check gives the nontrivial pair
  `rho_I = 4.18916281590`, `rho_N = 5.33674477185`, and
  `S_N = 0.792358634903`, with chemical-potential residual `2.88e-7` and
  pressure residual `7.11e-15`. Parent-composition continuation for
  `l = 1,2,3` reaches `p_l^0 = (0.6,0.3,0.1)` and gives
  `p_l^N = (0.22337,0.30935,0.46727)`: the longest retained aggregates are
  enriched by a factor `4.6727`, while the nematic/isotropic mean-length ratio
  is `1.49593`. This resolves a genuine cloud-shadow and length-fractionation
  subproblem without fitted pressure or chemical-potential offsets. It does
  not yet complete the full binodal: length/grid refinement and continuation
  to a finite phase fraction with the parent lever rule remain required.
- `research_log/2026-07-10-chapter5-interior-binodal.md` completes that next
  finite-fraction step for the truncated pure Onsager model. The isotropic
  density vector is eliminated exactly with
  `rho_l^I = [rho_l^0 - v rho_l^N]/(1-v)`, so the full per-length lever rule
  is satisfied at machine precision while the root solves all retained
  `mu_l^I = mu_l^N` equations and `Pi_I = Pi_N`; the nematic ODF is minimized
  at every trial state. For fixed parent shape `(0.6,0.3,0.1)` and parent
  density `1.42...1.58`, the nematic fraction grows monotonically from
  `0.00689` to `0.08815`, while the nematic/isotropic mean-length ratio grows
  from `1.4990` to `1.53145`. At the final point the phase distributions are
  `p_l^I = (0.63994,0.29441,0.06565)` and
  `p_l^N = (0.23258,0.35144,0.41599)`, with maximum thermodynamic residual
  below `4e-6` and lever residual `1.11e-16`. Thus the original Chapter 5
  coexistence problem is now closed at a reproducible truncated-model level:
  both phase fractions and both length distributions are solved rather than
  fitted. A physical phase-diagram claim still requires length/angular
  refinement, continuation to the nematic-side boundary, and parameter scans.
- `research_log/2026-07-10-chapter5-interior-grid-refinement.md` performs the
  first angular convergence check on the finite-fraction root. Refining
  `(N_mu,N_phi)` from `(16,32)` through `(24,64)` to `(32,96)` changes the
  nematic fraction by at most `8.96e-4`, the mean-length fractionation ratio
  by `2.18e-3`, the isotropic composition by `4.67e-4`, and the nematic
  composition by `1.54e-3`; the longest retained aggregates remain strongly
  enriched in the nematic phase. The tested interior result is therefore
  angular-grid stable at this level. The remaining numerical qualification is
  now primarily the length-cutoff/parent-law refinement, not the angular
  discretization used in the original diagnostic.
- `research_log/2026-07-10-chapter5-length-cutoff-refinement.md` performs that
  parent-law-aware cutoff check with truncated geometric distributions
  `p_l proportional to (1/3)^(l-1)`. The individual cloud-shadow roots all
  converge for `Lmax = 3...6`, but the physical sequence does not: cloud
  density falls from `1.60085` to `1.08141`, the mean-length fractionation
  ratio grows from `1.62506` to `2.60751`, and the newly admitted longest
  length still carries `26.8%` of the `Lmax=6` nematic shadow. The status is
  `length_cutoff_not_converged_long_tail_dominant`. This sharply limits the
  Chapter 5 claim: the finite-length closure and angular discretization work,
  but the infinite-length shadow tail is not regularized by the pure Onsager
  model. The next theoretical problem is therefore an asymptotic tail closure
  or a physical length-regularizing term, not another finite-grid Newton scan.
  The explicit tail fit gives
  `log(1/3)+kappa = 0.31...0.44 > 0` for every `Lmax = 3...6`, corresponding
  to an effective adjacent shadow-tail ratio `1.36...1.55`. Thus the fitted
  infinite-length shadow is non-normalizable in the unregularized pure
  Onsager model.
- `research_log/2026-07-10-chapter5-annealed-coexistence.md` corrects the
  conservation law used for the primary thesis closure. PDF pages 125-128 use
  one multiplier for
  `sum_l l (n_I,l + n_N,l) = N`, so aggregate lengths are annealed reaction
  variables rather than separately conserved parent species. The new
  `src/chromonic/chapter5_annealed.py` solves
  `rho_l = exp[-beta J - beta lambda_1 l] Z_l[H]` together with the full
  `(H, beta lambda_1)` residual, then imposes only multiplier and pressure
  equality between phases. A branch-preserving one-dimensional pressure root
  recovers the monodisperse pair
  `rho_I = 4.18840`, `rho_N = 5.33613`, `S_N = 0.79240` and continues genuine
  ordered roots through `Lmax = 20`. The finite roots display strong annealed
  fractionation: at `Lmax = 20`, `<l>_I = 1.6415` while
  `<l>_N = 10.7031`, and the terminal length still carries `13.4%` of all
  nematic molecules. The isotropic tail exponent is negative, but the nematic
  exponent remains positive (`tau_N = 0.06634` at `Lmax = 20`) and approaches
  zero from above. The correct rigid-chain verdict is therefore a
  polymerization singularity, not a converged infinite-length binodal. Angular
  refinement at `Lmax = 12` keeps `tau_N > 0` through `(48,192)` and makes it
  more positive, although the precise nematic density is not converged because
  the longest-chain ODF develops a narrow director boundary layer. The older
  per-length lever-rule result remains valid as a quenched-polydisperse
  benchmark; it is no longer presented as the direct closure of thesis
  Section 5.5. The next physical theory target is finite persistence length or
  another derived self-limiting assembly mechanism inside the annealed free
  energy.
- `research_log/2026-07-07-chapter5-landau-reduced-amplitude-branch.md`
  computes the next local Landau coefficient by fixing `A = c2` and solving
  the reduced residual for `(c0,c4,c6,beta lambda_1,epsilon)`. This gives
  `epsilon ~= 3.69292125142 A - 6.20267972571 A^2`, matching the earlier
  fixed-density branch fit
  `epsilon ~= 3.69350441612 A - 6.19029785676 A^2` while making the
  Lyapunov-Schmidt structure explicit. The same diagnostic now compares the
  derivative-tensor linear coefficient `3.62714510977` against the
  fixed-amplitude branch coefficient, giving `1.781%` relative error and a
  maximum linear-only residual `2.1355e-4`. This proves the leading tensor
  coefficient is quantitatively close while identifying the remaining
  theory-first gap: derive `b2` from third/mixed residual derivatives rather
  than from a reduced-branch fit. The executable status is now named
  `reduced_branch_target_not_third_derivative_tensor`. The available
  derivative pieces now include `R_AAA`, the `R_Aepsilon` stable slaving
  block, the epsilon derivative of second-order slaving, and the adjoint
  projection plus a direct cubic adjoint-projection ladder and a first
  Lyapunov-Schmidt `b2` assembly ladder. A medium-window refinement gives a
  branch-matching `b2` estimate at `-1.31%` relative error; after the
  linear-leak correction, the corrected assembled `b2` has the wrong sign and
  the missing cubic projection against the no-intercept target is quantified
  as `-5.1996`. The same-order stable-linear audit leaves this gap unchanged,
  but the reduced-branch target is also intercept/window sensitive. The
  smaller-amplitude stability scan has now been completed by
  `2026-07-10-chapter5-landau-asymptotic-branch.md`: it restores the isotropic
  symmetry, obtains `b2 = +6.1620`, and agrees with the corrected derivative
  tensor. Thus no additional mixed-derivative contraction is required to
  reconcile the local branch. The cubic
  path ledger is deliberately marked `precision_limited_path_estimate`: with
  `b1_tensor` the largest-amplitude path estimate is positive `6.4427`, while
  with the reduced-branch `b1_fit` it is `-5.7380`, close to the target
  `-6.2027` but not a replacement for the final adjoint-projected cubic
  assembly. It still does not solve the full length-resolved I-N binodal.
- `research_log/2026-07-07-chapter5-reduced-landau-low-order-root.md` performs
  the first direct handoff from that fixed-amplitude Landau state to the
  low-order I-N projection root. At `A = 0.0027`, the reduced state has
  `epsilon = 0.00986565359749` and modal residual `3.06e-14`; the low-order
  root then closes pressure, global molecule density, projected chemical
  potential, and full-length chemical-potential gaps below `6e-14`, with
  fractionation ratio `1.00000914176`. The remaining physical gap is still the
  required nematic length-selective channel
  `k_N = 3.58378053516e-06`, which must be derived from solvent/counterion/
  crowding/free-volume physics rather than treated as an external shift.
- `research_log/2026-07-07-chapter5-reduced-landau-kN-standard-state-target.md`
  converts that single-point required `k_N` into a derivative-consistent
  standard-state mechanism target:
  `F_mech,N = k_N sum_l l rho_l^N`, with
  `Delta J_N = 3.58378053516e-06`, zero pressure shift, and replayed residual
  `5.70e-14`. This does not yet derive the microscopic solvent/counterion/
  crowding partition function, but it fixes the exact free-energy form that
  such a derivation must reproduce.
- `research_log/2026-07-07-chapter5-reduced-landau-kN-binding-partition-target.md`
  gives a minimal two-state partition-function realization of that
  standard-state target. With `z_alpha = 1 + K_alpha a`,
  `Delta J_N = log[(1 + K_I a)/(1 + K_N a)]`; at `a = 100` and
  `K_I = 0.01`, the required value is
  `K_N/K_I = 0.999992832452`, reconstructing
  `Delta J_N = 3.58378053516e-06` to `6.37e-17`. This makes the microscopic
  target concrete: derive a tiny nematic binding-constant reduction from
  counterion, solvent, or crowding physics.
- `research_log/2026-07-07-chapter5-landau-seeded-parent-binodal-residual.md`
  feeds that Landau branch into the actual Chapter 5 I-N residual ledger. At
  `epsilon = 0.01`, the Landau-predicted `P2` amplitude differs from the
  converged modal root by only `0.62%`, and the modal stationarity block closes
  to `1.23e-12`. The same state still has a common-tangent gap:
  `max_l |mu_l^I - mu_l^N| = 0.10007987143` and
  `Pi_I - Pi_N = -0.2` for the fixed trial densities
  `rho_I = 1.9`, `rho_N = 2.1`, `phi_N = 0.37`. This is the clean handoff from
  the partially analytic single-phase theory to the remaining binodal root:
  vary phase densities and length-fractionation variables until the
  length-resolved chemical-potential and pressure gaps close.
- `research_log/2026-07-07-chapter5-landau-seeded-low-order-root.md` takes that
  handoff one step further. At the same `epsilon = 0.01`, the Landau seed
  initializes a modal root whose stationarity residual is `1.23e-12`; the
  low-order coexistence root then closes pressure, global molecule density, and
  the constant/linear chemical-potential projection with aggregate density
  `1.81341122674`, nematic fraction `0.37`, and fractionation ratio
  `1.00000938648`. The full `mu_l` gap is also only `1.24e-12` on this
  near-critical point, but this closure requires a nonzero nematic linear
  length channel `k_N = 3.58712560229e-06`. The next theory task is therefore
  no longer the local `H(theta)` seed; it is deriving this required `k_N l`
  contribution from a microscopic solvent/salt/counterion/crowding free-energy
  mechanism and replaying it through the derivative-consistent ledger.
- `research_log/2026-07-07-chapter5-landau-seeded-kN-branch.md` turns that
  single-point requirement into a near-critical target curve. Over
  `epsilon = 0.002...0.02`, the required nematic linear length channel rises
  from `3.49165894167e-06` to `4.14167865656e-06`, while the fractionation
  ratio rises from `1.00000051281` to `1.00003654567`. The low-order roots stay
  closed with maximum modal, projected-`mu`, and full-length-`mu` residuals
  around `2.7e-11`. A through-origin law `k_N ~ epsilon` is poor
  (`84%` relative error); the local target is instead
  `k_N(epsilon) ~= 3.33600884031e-06 + 3.74234905513e-05 epsilon`, with
  `3.4%` maximum relative error. This sharpens the solvent/salt/crowding
  mechanism problem: the missing physics must produce a small baseline
  length-selective shift plus a positive near-critical slope.
- `research_log/2026-07-07-chapter5-landau-seeded-kN-activity-map.md` rewrites
  the same target as an activity response. On a `1 -> 100` log-activity
  window, interpreted in the script as `salt_mM`, the required map is
  `k_N(a) = 3.49165894167e-06 + 1.41149987654e-07 log(a/1)`, reconstructing
  the branch `k_N` values exactly. This is not yet a microscopic derivation,
  but it gives a concrete acceptance target for solvent/salt/counterion or
  crowding models: produce the baseline length-selective shift and the
  positive logarithmic activity slope without breaking the derivative-
  consistent pressure and chemical-potential ledger.
- `research_log/2026-07-07-chapter5-landau-seeded-kN-activity-replay.md`
  replays that target as a molecular free-energy response
  `F_mech = k_N(a) sum_l l rho_l^N`, so that
  `Delta mu_l^N = k_N(a) l` replaces the previous bare
  `nematic_linear_shift`. Across the same near-critical branch the replay
  closes with maximum residual `2.69e-11`, pressure residual below
  `2.7e-15`, and zero phase-fraction residual. This moves the mechanism from
  an arbitrary shift to a derivative-shaped molecular term. The remaining
  open problem is microscopic: derive
  `k_N(a) = 3.49165894167e-06 + 1.41149987654e-07 log(a/1)` from a concrete
  counterion, solvent, crowding, or screened-stacking partition function and
  then replay it through the full derivative-contribution ledger.
- `research_log/2026-07-07-chapter5-landau-seeded-kN-counterion-equivalent.md`
  translates the log-activity slope into a counterion-release scale using the
  Chapter 6 sign convention `Delta k_N = -nu log(a_ref/a)`. With
  `a_ref = a_min`, the slope corresponds to only
  `nu_eff = 1.41149987654e-07` released counterions per monomer. For one
  charged site per monomer and isotropic bound fraction `0.5`, the required
  nematic bound fraction is `0.49999985885` and
  `K_N/K_I = 0.9999994354`, so the slope is physically tiny and feasible. The
  baseline `k_0 = 3.49165894167e-06` remains the real missing channel: a pure
  release slope cannot generate it, so the next mechanism must be two-channel
  or include a standard-state/solvent/crowding baseline term.
- `research_log/2026-07-07-chapter5-landau-seeded-two-channel-kN-replay.md`
  implements that two-channel split:
  `k_N(a) = k_baseline + nu_eff log(a/a_min)`, with
  `k_baseline = 3.49165894167e-06` and
  `nu_eff = 1.41149987654e-07` counterions per monomer. Replaying
  `F_mech = k_N(a) sum_l l rho_l^N` through the low-order coexistence residual
  keeps the maximum residual at `2.69e-11`; the separate baseline and release
  channel pressure contributions are below `1e-20`. This is the current
  best-defined physical mechanism target: counterion release can plausibly
  explain the activity slope, while the baseline must come from a distinct
  molecular/standard-state mechanism such as solvent-dependent stacking,
  crowding, or counterion-binding standard-state shifts.
- `research_log/2026-07-06-chapter5-modal-self-consistency-ledger.md` makes
  that backend auditable rather than black-box. At a nontrivial modal point
  with `d_rho = 4.18858612875`, the finite equations
  `H_l = update_l` close through `P0,P2,P4,P6` with maximum modal residual
  `1.48e-11`, while the scalar equation
  `0 = -beta J + d_rho h_excl_squared + log Z` closes to `6.71e-11`. This is
  the concrete finite representation of the thesis `H(theta), lambda_1`
  self-consistency equations.
- `research_log/2026-07-06-chapter5-near-critical-coexistence-residuals.md`
  maps that near-critical modal branch into the Chapter 5 `F -> mu_l, Pi`
  coexistence ledger. At fixed aggregate density `2`, the modal residual stays
  below `2.31e-11`, pressure residual is at floating-point zero, and the
  fractionation ratio rises from `1.0000005` to `1.0000365`; the remaining
  thermodynamic gap is length-resolved chemical-potential equality at about
  `5e-5`. This is not yet a binodal, but it gives the next cloud/binodal solve
  a controlled near-critical residual target.
- `research_log/2026-07-06-chapter5-near-critical-affine-correction.md`
  decomposes that remaining near-critical `mu_l` residual into affine length
  channels. The residual is almost exactly `b_0 + b_1 l`: subtracting the
  required nematic `a_N + k_N l` leaves only `8.9e-15` nonaffine residual. The
  aggregate shift is negligible (`|a_N| <= 2.4e-11`), while the active target
  is a small positive molecular/stacking shift
  `k_N = 3.49e-6...4.14e-6`. This makes the next near-critical cloud solve a
  concrete coefficient problem rather than an arbitrary length-function fit.
- `research_log/2026-07-06-chapter5-near-critical-kN-replay.md` replays that
  `k_N` target through the actual Chapter 5 phase-state ledger as
  `F_missing,N = k_N sum_l l rho_l^N`. Without adding the negligible constant
  `a_N`, the replay closes the length-resolved `mu_l` residual to
  `2.31e-11` while leaving pressure at floating-point zero. Thus the
  near-critical missing channel is a pressure-neutral molecular excess; a true
  cloud/binodal root must still choose phase densities and any separate
  osmotic/finite-density terms needed for pressure and lever-rule closure.
- `research_log/2026-07-06-chapter5-near-critical-kN-density-degeneracy.md`
  tests the tempting cloud shortcut directly. At cloud limit `phi_N = 0`, the
  replayed `k_N` state closes at `rho_N/rho_I = 1` with residual
  `2.31e-11`, while trial density ratios `0.98` and `1.02` give pressure
  residuals `-0.04` and `+0.04` with only `4.44e-15` linearity error. This
  proves the near-critical `k_N` channel is not a pressure-active binodal
  mechanism; the next Ch.5 closure must add a finite-density, osmotic,
  solvent/counterion, or derivative-consistent Parsons-Lee term.
- `research_log/2026-07-06-chapter5-near-critical-pressure-active-cloud-target.md`
  adds that pressure-active target without claiming a binodal. For a prescribed
  near-critical cloud/shadow ratio `rho_N/rho_I = 1.02` and `q_N = 0.004`, the
  same `F -> mu_l, Pi` ledger closes to `7.1e-15` only if the nematic phase
  also has `a_N ~= -0.0198`, `k_N ~= -0.0090`, and
  `omega_N ~= 0.0501`. This converts the next theory task into deriving these
  coupled coefficients from solvent/salt/counterion/crowding physics rather
  than tuning them independently.
- `research_log/2026-07-06-chapter5-near-critical-one-latent-pressure-active-replay.md`
  checks whether that target needs independent coefficients. Using normalized
  `k_N` as one reservoir coordinate `z`, linear functions
  `a_N(z)`, `k_N(z)`, and `omega_N(z)` replay the same nontrivial cloud target
  with maximum parameter error `2.97e-7` and maximum ledger residual
  `2.97e-7`. The resulting mechanism constraint is sharp: a one-coordinate
  solvent/salt/counterion/crowding theory should make `k_N` less negative,
  make `omega_N` slightly smaller, and keep `a_N` nearly fixed across the
  near-critical branch.
- `research_log/2026-07-06-chapter5-near-critical-one-latent-state-map-replay.md`
  closes that loop one step further by predicting the reservoir coordinate
  from the near-critical state. A quadratic map from
  `epsilon = d_rho/d_rho_crit - 1` to `z` has negative curvature, maximum
  latent error `3.36e-4`, and still replays the cloud target with maximum
  ledger residual `2.83e-7`. The next microscopic theory target is therefore a
  reservoir stationarity equation where `epsilon` increases `z` sublinearly,
  `k_N` becomes less negative, `omega_N` decreases slightly, and `a_N` remains
  nearly fixed.
- `research_log/2026-07-06-chapter5-near-critical-reservoir-stationarity-replay.md`
  replaces that empirical state map with the explicit stationarity equation
  `x = z - gamma z(1-z)`, where `x` is normalized distance from the `P_2`
  threshold. A single fitted `gamma = 0.0033069` gives maximum latent error
  `3.43e-4`, stationarity residual at numerical precision, and full
  `F -> mu_l, Pi` replay residual `2.72e-7`. This is now a concrete
  microscopic target: derive a weak positive nonlinear reservoir
  self-response whose coefficient derivatives yield the measured
  `a_N/k_N/omega_N` signs.
- `research_log/2026-07-06-chapter5-near-critical-reservoir-potential.md`
  integrates that stationarity equation into a reservoir potential
  `Phi(z;x) = 1/2 z^2 - gamma(1/2 z^2 - z^3/3) - x z`. The predicted `z`
  points have `max |dPhi/dz| = 5.55e-17` and minimum curvature `0.9967`,
  so the mechanism is now a stable free-energy minimization object. The next
  physical task is to map `z` onto a solvent/counterion/crowding variable such
  as salt activity, screening length, bound-counterion fraction, or crowding
  chemical potential.
- `research_log/2026-07-06-chapter5-near-critical-salt-activity-map.md` makes
  the first of those mappings explicit with
  `I(z) = I_min (I_max/I_min)^z`. Over a `1...100` salt-activity window, the
  four near-critical stationarity points map to `I = 1, 2.159, 7.772, 100`
  and reconstruct `z` exactly, while the full `F -> mu_l, Pi` replay residual
  remains `2.72e-7`. This is only a coordinate bridge; the remaining theory
  task is to derive the required signs and slopes from screened electrostatics,
  counterion binding, or crowding free energy.
- `research_log/2026-07-06-chapter5-in-binodal-root-specification.md` defines
  the finite problem that should count as a real I-N binodal: a
  parent-distribution common-tangent root with length-resolved
  chemical-potential equality, pressure equality, length-resolved lever rule,
  and nematic ODF stationarity. This is now the acceptance standard for moving
  beyond low-order coexistence projections.
- `research_log/2026-07-06-chapter5-parent-binodal-residual-evaluator.md`
  implements the first code-level version of that acceptance standard:
  `evaluate_chapter5_parent_binodal_residual(...)` now evaluates
  length-resolved lever-rule residuals, molecule conservation, full
  length-resolved chemical-potential residuals, pressure residual, phase
  admissibility, and phase-state stationarity diagnostics for a proposed
  parent/two-phase state. This is a residual surface, not yet the nonlinear
  binodal solver.
- `research_log/2026-07-06-chapter5-explicit-density-phase-state.md` removes
  the fixed-length-probability bottleneck from that residual surface:
  `chapter5_coexistence_phase_state_from_densities(...)` now builds the same
  `F -> mu_l, Pi` phase-state ledger from explicit length-resolved aggregate
  densities `rho_l`, which is the state parameterization needed for actual
  length fractionation.
- `research_log/2026-07-06-chapter5-parent-binodal-log-state-vector.md`
  wraps the parent-binodal evaluator in solver-ready unconstrained variables:
  `log rho_l^I`, `log rho_l^N`, and a phase-fraction logit. It returns a flat
  fixed-ODF residual vector ordered as full `mu_l` equality, pressure equality,
  and length-resolved lever rule. The remaining step is to solve this vector
  and then add simultaneous modal ODF stationarity variables.
- `research_log/2026-07-06-chapter5-parent-binodal-fixed-odf-solver.md`
  adds the first finite-difference Gauss-Newton root solver for that
  parent-binodal vector. It is verified in controlled identical-phase limits,
  including recovery from a small common density offset. This proves the
  residual/vector/positivity mechanics, but the physical nontrivial binodal
  still requires solving nematic modal ODF stationarity together with
  length-fractionation variables.
- `research_log/2026-07-06-chapter5-parent-binodal-fixed-odf-nontrivial-attempt.md`
  runs that solver on a genuine isotropic/nematic branch pair with fixed ODFs.
  The solver drives the full length-resolved chemical-potential residual to
  about `2.6e-10`, but collapses toward the phase-fraction boundary
  (`v ~= 0.997`) with a remaining lever-rule residual about `9.1e-3` and large
  ODF-stationarity residual. This rules out the fixed-ODF solve as a physical
  binodal claim and points to the next root: include nematic modal ODF
  stationarity in the same solve.
- `research_log/2026-07-06-chapter5-parent-binodal-modal-residual-scaffold.md`
  implements that next residual scaffold: the parent-binodal vector is now
  concatenated with the nematic modal residual vector, and the nematic
  free-energy diagnostic is recomputed from the supplied modal coefficients.
  This is the first code path where length-fractionation residuals and
  `(H, beta lambda_1)` stationarity live in the same vector; the remaining
  step is the damped nonlinear solve over both density variables and modal
  variables.
- `research_log/2026-07-06-chapter5-parent-binodal-modal-solver.md` adds that
  first combined finite-difference Gauss-Newton solver over `log rho_l^I`,
  `log rho_l^N`, phase-fraction logit, nematic modal coefficients, and
  nematic `beta lambda_1`. It is verified in the exact isotropic limit, where
  the combined residual is already at quadrature-level tolerance and the
  solver converges without stepping. The next required check is a nontrivial
  I-N branch attempt.
- `research_log/2026-07-06-chapter5-parent-binodal-modal-nontrivial-attempt.md`
  runs that combined solver on the same nontrivial branch/parent setup that
  failed in the fixed-ODF test. Modal stationarity is now essentially closed
  (`~6e-14`), and the full length-resolved chemical-potential residual is
  about `1.9e-10`, but the solution still collapses toward `v ~= 0.997` with a
  lever-rule residual about `9.1e-3`. This shifts the remaining blocker from
  "ODF not solved" to "current free-energy/parent setup lacks an interior
  physical binodal"; the next closure must add a physical molecular/osmotic,
  solvent/counterion/crowding, or cloud-shadow continuation mechanism.
- `research_log/2026-07-06-chapter5-parent-binodal-physical-controls.md`
  connects that next physical channel to the actual parent-binodal root
  vector. The log-state and modal-binodal evaluators, plus their
  finite-difference solvers, now accept phase-specific molecular excess and
  osmotic offset controls. The sign test is explicit: nematic molecular excess
  shifts `mu_l^I - mu_l^N` by `-k_N l`, while nematic osmotic offset shifts
  `Pi_I - Pi_N` by `+omega_N`. This gives the next solve the correct physical
  knobs, but also preserves the important negative conclusion: these terms do
  not directly repair the length-resolved lever-rule boundary collapse.
- `research_log/2026-07-06-chapter5-full-length-affine-reservoir-diagnostic.md`
  adds the full-length check needed to justify the existing low-order
  cloud/shadow roots. At the standard nontrivial parent-binodal/modal point,
  the uncorrected length-resolved chemical-potential residual is about
  `9.94e-2`, but its best `a_N + k_N l` reservoir fit leaves only
  `9.04e-7` non-affine residual and the fitted osmotic offset cancels pressure
  exactly. This narrows the physical target to a reservoir/crowding theory for
  three coupled outputs: aggregate standard-potential shift `a_N`, molecular
  stacking shift `k_N`, and osmotic grand-potential offset `omega_N`.
- `research_log/2026-07-06-chapter5-affine-reservoir-branch-targets.md`
  extends that full-length affine-reservoir diagnostic along the tested
  Chapter 5 branch. For fixed `rho_I=1.9`, `rho_N=2.1`, and `phi_N=0.37`, the
  corrected full-length residual remains at numerical precision
  (`max ~= 2.1e-14`). The required `k_N` increases monotonically from
  `6.6e-4` to `9.8e-3` as `<l>_N/<l>_I` rises from `1.0027` to `1.0090`,
  while `a_N` is nearly constant and `omega_N=0.2` for this fixed-density
  setup. This converts the solvent/counterion/crowding problem into a concrete
  target: derive `a_N(z)`, `k_N(z)`, and `omega_N(z)` and insert them into
  cloud/shadow continuation.
- `research_log/2026-07-06-chapter5-parent-binodal-fractionation-ledger.md`
  turns that same corrected branch into explicit coexisting length
  distributions. The enrichment ratio `p_N(l)/p_I(l)` is strictly increasing
  in `l` at every tested point: `l=1` is depleted in the nematic phase
  (`0.997 -> 0.991` across the branch), while `l=12` is strongly enriched
  (`3.80 -> 105`). This upgrades the P2 evidence from mean-length
  fractionation to a full length-distribution fractionation ledger.
- `research_log/2026-07-06-chapter5-affine-reservoir-trend-functions.md`
  compresses those discrete affine-reservoir targets into quadratic response
  functions over `fractionation_ratio`. The fitted `k_N` slope is positive,
  matching the mechanism target that stronger nematic length fractionation
  requires a stronger length-proportional reservoir/stacking shift. The fit is
  intentionally treated as a surrogate, not an exact theory: the maximum trend
  residual is about `2.55e-4`, dominated by `k_N`, while the underlying
  full-length affine correction still closes the tested branch to numerical
  precision.
- `research_log/2026-07-06-chapter5-aggregate-excess-free-energy-channel.md`
  moves the constant affine-reservoir component `a_N` into the actual
  coexistence phase-state ledger as `f_agg = a_alpha sum_l rho_l`. This shifts
  every aggregate chemical potential by `a_alpha`, adds `a_alpha rho_agg` to
  free energy, and leaves pressure unchanged by Euler homogeneity. With this
  channel plus the existing molecular `k_N l` and osmotic `omega_N` channels,
  the calibrated full-length affine reservoir controls close the nontrivial
  parent-binodal/modal ledger through `F -> mu_l, Pi`, not just by
  postprocessing a residual vector.
- `research_log/2026-07-06-chapter5-affine-reservoir-trend-replay.md`
  replays the fitted `a_N(x), k_N(x), omega_N(x)` trend functions through the
  actual phase-state ledger. The replay is thermodynamically consistent and
  stays below `3.1e-3` full parent-binodal residual on the tested branch, but
  it also exposes a length-amplification issue: a `k_N` trend error of about
  `2.5e-4` becomes a `3e-3` chemical-potential residual on the length grid.
  This makes the next mechanism step more precise: replace the empirical
  quadratic surrogate with a reservoir stationarity equation or a microscopic
  solvent/counterion/crowding response model.
- `research_log/2026-07-06-chapter5-one-latent-affine-reservoir-fit.md`
  checks whether the three full-length affine-reservoir targets really need
  three independent controls. Using normalized `k_N` as the latent coordinate
  `z`, the branch targets fit `a_N(z)`, `k_N(z)`, and `omega_N(z)` with maximum
  parameter error about `1.5e-9`; `z` is monotone along the tested branch. This
  is a positive mechanism result: the next physical model can focus on deriving
  one reservoir stationarity equation for `z`, with `k_N` as the active
  response and `a_N`, `omega_N` nearly constant in this fixed-density scan.
- `research_log/2026-07-06-chapter5-one-latent-state-map-replay.md`
  takes the next step toward a predictive mechanism by fitting `z(d_rho)` and
  replaying the predicted `a_N(z), k_N(z), omega_N(z)` through the actual
  phase-state ledger. The state-map replay residual is about `6.4e-4`, much
  lower than the direct `fractionation_ratio` trend replay residual of about
  `3.1e-3`. This is still a surrogate, but it identifies the target for a
  microscopic solvent/counterion/crowding theory: derive a stationarity
  equation that produces the observed monotone `z(d_rho)`.
- `research_log/2026-07-05-chapter5-phase-resolved-thermodynamic-closure.md`
  derives the phase-resolved free-energy route for coexistence: compute both
  length-resolved chemical potentials and osmotic pressure from the same
  `F -> mu, Pi` object, rather than patching pressure and chemical-potential
  residuals independently.
- `research_log/2026-07-05-chapter5-phase-state-legendre-pressure.md` changes
  the current reduced coexistence phase state so that `Pi` is computed as
  `sum_l rho_l mu_l - f`. For the fixed-internal-factor scaffold this still
  reduces numerically to `rho_a`, but the pressure now has an explicit
  free-energy source.
- `research_log/2026-07-05-chapter5-phase-state-orientation-excess.md` moves
  the phase-structured `a S^2 rho_a^2` hook from the residual layer into the
  coexistence phase state, so the same term now contributes to free-energy
  density, length-resolved chemical potentials, and pressure.
- `research_log/2026-07-05-chapter5-phase-state-kernel-excess.md` adds the
  next scalar Onsager-kernel contraction `a rho_a^2 H_excl^2` to the phase
  state. This uses the self-consistent `B_lm[f]` contraction already computed
  by Chapter 5, while keeping the remaining full matrix derivative boundary
  explicit.
- `research_log/2026-07-05-chapter5-b-matrix-chemical-potential.md` exposes
  the full length-resolved `B_lm[f]` matrix in the single-phase diagnostic and
  adds the phase-state derivative `mu_l = 2 a sum_m rho_m B_lm`. This is the
  first coexistence scaffold where the Onsager kernel contributes a
  length-dependent chemical-potential vector rather than a scalar shift.
- `research_log/2026-07-05-chapter5-parsons-lee-b-matrix-free-energy.md`
  implements the finite-density Parsons-Lee term
  `f_PL = (d/2) G(phi) rho^T B rho`, including both the direct `G(phi) B rho`
  chemical-potential contribution and the `G'(phi)` packing-fraction
  derivative.
- `research_log/2026-07-05-chapter5-parsons-lee-density-fraction-scan.md`
  scans the new Parsons-Lee `B_lm` term over positive coefficients and packing
  scales with the artificial `nematic_linear_shift` disabled. The best point is
  the null Parsons-Lee point, so positive finite-density excluded volume does
  not supply the missing low-order coexistence closure on this branch.
- `research_log/2026-07-05-chapter5-phase-dependent-molecular-excess.md`
  moves the required positive nematic length-proportional shift into a
  phase-dependent molecular free-energy term `k_alpha sum_l rho_l l`, showing
  that it changes `mu_l` without directly changing pressure and closes the full
  length-resolved chemical-potential residual on the tested equal-density
  branch.
- `research_log/2026-07-05-chapter5-molecular-excess-density-fraction-family.md`
  traces the resulting density/fraction family and shows why this is still not
  an isolated binodal: the molecular excess term closes `mu_l` but has zero
  Legendre pressure contribution, so the phase fraction remains degenerate.
- `research_log/2026-07-05-chapter5-molecular-quadratic-pressure-response.md`
  adds the minimal density-dependent extension
  `k rho_molecule + 1/2 q rho_molecule^2`; after retuning `k_N`, the
  length-resolved chemical potentials still close while the term contributes
  `1/2 q_N rho_molecule,N^2` to pressure.
- `research_log/2026-07-05-chapter5-qn-only-root-boundary.md` attempts the
  fixed-total-density root with unknown `rho_I`, `rho_N`, `phi_N`, and `k_N`.
  For the tested `q_N`-only model the solver hits the phase-fraction boundary
  with nonzero residual, so this is not yet a physical binodal.
- `research_log/2026-07-05-chapter5-osmotic-offset-closure.md` adds a
  phase-dependent solvent/counterion grand-potential density `omega_alpha`.
  It changes pressure by `-omega_alpha` without changing `mu_l`, allowing the
  `q_N` pressure signal to be cancelled inside the same `F -> mu, Pi`
  interface.
- `research_log/2026-07-05-chapter5-molecular-osmotic-closure-branch.md`
  extends that calibrated closure along a short Chapter 5 branch, producing
  the required functions `k_N(d rho)`, `omega_N(d rho)`, and
  `fractionation_ratio(d rho)` that a physical solvent/counterion/crowding
  model would need to explain.
- `research_log/2026-07-05-chapter5-molecular-osmotic-trend-fits.md`
  compresses those pointwise closure targets into centered trends versus
  `fractionation_ratio`. The required molecular shift and `k_N` increase along
  the branch, while the required osmotic offset decreases; the positive
  curvature means a constant or strictly linear correction is only a local
  surrogate.
- `research_log/2026-07-05-chapter5-onsager-theory-closure.md` rewrites the
  Section 5.4 and 5.5 equations as finite residual systems.
- `research_log/2026-07-05-onsager-kernel-linearization.md` fixes the
  half-range kernel normalization and records `Kbar[P_2] = -pi / 32 P_2`.
- `research_log/2026-07-05-chapter5-onsager-legendre-spectrum.md` promotes
  that single-channel result to a reusable operator diagnostic:
  `Kbar[P_l] = lambda_l P_l` for even Legendre modes under the apolar
  half-range normalization, with `lambda_0 = pi/4`, `lambda_2 = -pi/32`, and
  `lambda_4 = -pi/256`. The current quadrature kernel verifies `P_0, P_2,
  P_4, P_6, P_8` with maximum residual about `5.3e-8`.
- `research_log/2026-07-05-chapter5-field-legendre-modal-closure.md` projects
  solved nonlinear `H(mu)` branch fields onto that same even Legendre basis.
  On the tested above-critical branch, `P2` is the dominant nonconstant mode,
  `P4` is smaller and negative, and `P6` is another order smaller; a `P0+P2+
  P4+P6` truncation reconstructs the solved field with maximum residual below
  `3.3e-5`. The next true closure step is therefore a native modal residual
  solve for `(c0, c2, c4, c6, beta lambda_1)`.
- `research_log/2026-07-05-chapter5-native-modal-residual.md` defines that
  native modal residual:
  `R(c0,c2,c4,c6,beta lambda_1) = (r0,r2,r4,r6,r_scalar)`, where each `r_l` is
  the projected self-consistent field residual and `r_scalar` is the existing
  length-distribution scalar residual. Evaluated at projected grid-root
  coefficients, the residual is below `6.4e-7` along the tested branch. The
  remaining P1 closure task is now a direct nonlinear solve of this five-
  dimensional modal system and refinement against more modes.
- `research_log/2026-07-05-chapter5-native-modal-root.md` implements that
  direct solve. Starting from lightly perturbed projected coefficients, the
  `P0,P2,P4,P6,beta lambda_1` Newton solve converges on all tested branch
  points in three iterations, with modal residuals around `1e-12` and
  coefficient differences from the grid-projected roots below `3.5e-6`. This
  is the first native finite-dimensional closure of the Chapter 5 single-phase
  Onsager equations.
- `research_log/2026-07-05-chapter5-modal-cutoff-refinement.md` performs the
  first cutoff refinement of that modal root at the deepest tested branch
  point. Against a `P0+P2+P4+P6+P8+P10` reference, the `P6` shared low-mode
  coefficient error is about `3.5e-6`, the `P8` error drops to about `6.1e-8`,
  and the added tail modes satisfy `|c8| = 3.7e-5`, `|c10| = 3.1e-6`.
- `research_log/2026-07-05-chapter5-modal-grid-refinement.md` performs that
  angular-grid refinement for the `P0+P2+P4+P6+P8,beta lambda_1` modal root.
  Against a 48-point angular-grid reference at the deepest tested branch point,
  the 32-point coefficient error is about `1.3e-6` and the 40-point error drops
  to about `4.2e-7`; the corresponding `beta lambda_1` errors are `9.0e-6` and
  `3.1e-6`.
- `research_log/2026-07-05-chapter5-modal-length-refinement.md` checks the
  aggregate-length cutoff for the same `P0+P2+P4+P6+P8,beta lambda_1` root.
  Against an `lmax = 14` reference, the `lmax = 10` coefficient error is only
  about `7.5e-13`, and the `lmax = 12` error is about `3.3e-15`. In the tested
  branch segment, length truncation is therefore not the limiting single-phase
  error.
- `research_log/2026-07-05-chapter5-direct-modal-continuation.md` removes the
  last full-grid dependency from the single-phase solve path. Starting from
  `c0 = H0`, `c2 = 0.04`, and zero higher modes, the
  `P0+P2+P4+P6+P8,beta lambda_1` branch continues directly over the tested
  `d rho` values. All modal roots converge, with residuals below `1e-11` and
  coefficient errors versus the projected full-grid branch below `7.3e-8`.
  This closes the current single-phase self-consistency backend.
- `research_log/2026-07-05-chapter5-modal-phase-state-bridge.md` connects that
  direct modal backend to the existing `F -> mu_l, Pi` coexistence interface.
  The modal-root phase state agrees with the full-grid phase state with maximum
  molecule-density difference about `3.4e-8`, maximum chemical-potential vector
  difference about `5.7e-8`, and pressure difference at machine precision. The
  remaining Chapter 5 task is now the actual I-N coexistence / length-
  fractionation root, not the single-phase backend.
- `research_log/2026-07-05-chapter5-modal-coexistence-residual-bridge.md`
  lifts that single-point bridge to the full branch-level coexistence residual.
  The direct modal branch now produces the same `Chapter5BranchFreeEnergyComparison`
  type as the old full-grid path, and its I-N residual differs from the
  full-grid residual by less than `6e-8` in the length-resolved chemical-
  potential vector while pressure residuals agree at machine precision.
- `research_log/2026-07-05-chapter5-modal-low-order-root.md` drives the existing
  low-order coexistence root directly from the modal branch. At the deepest
  tested point, the modal root closes pressure, global molecule conservation,
  and constant/linear chemical-potential projections with `converged = True`;
  the inferred nematic linear shift differs from the full-grid reference by
  about `4.4e-9`.
- `research_log/2026-07-05-chapter5-modal-molecular-quadratic-root.md` runs the
  first physical density/fraction root from the modal backend. It reproduces
  the old qN-only negative result: both modal and full-grid paths hit
  `phi_N = 1.0`, report `boundary_hit = True`, and leave a residual about
  `3.7e-3`. The failure is therefore a model limitation rather than a full-grid
  artifact.
- `research_log/2026-07-05-chapter5-modal-state-dependent-molecular-osmotic-closure.md`
  moves the fitted state-dependent molecular/osmotic replay onto the direct
  modal backend. The modal replay and full-grid replay both close within the
  `6e-4` tolerance, and their maximum residuals differ by only about `5.4e-9`.
  This confirms that the `k_N(x), omega_N(x)` candidate closure is not a
  full-grid artifact, while preserving the boundary that it is still a fitted
  branch replay rather than a predictive binodal.
- `research_log/2026-07-05-chapter5-p2-residual-linearization.md` linearizes
  the definition-consistent single-phase residual and gives the first
  length-moment bifurcation condition `d rho pi m_2 / 16 = 1`.
- `research_log/2026-07-05-chapter5-p2-isotropic-gain-check.md` turns that
  condition into a numerical isotropic-branch diagnostic that reports
  `alpha`, `H_0`, `m_1`, `m_2`, and `P_2` gain.
- `research_log/2026-07-05-chapter5-critical-p2-threshold.md` solves the
  critical excluded-volume scale where the isotropic branch reaches
  `P_2` gain equal to one.
- `research_log/2026-07-05-chapter5-p2-linearized-update-benchmark.md`
  converts the critical point into a below/above-threshold linearized update
  regression benchmark.
- `research_log/2026-07-05-chapter5-residual-jacobian-p2-check.md`
  implements the finite residual evaluator and verifies that its numerical
  `P_2` Jacobian matches the analytic length-moment gain.
- `research_log/2026-07-05-chapter5-first-fixed-point-step.md` adds the
  first damped nonlinear fixed-point step, solving `beta lambda_1` from the
  scalar residual at each field update and checking that a small `P_2`
  perturbation contracts below the critical excluded-volume scale and expands
  above it.
- `research_log/2026-07-05-chapter5-fixed-point-multistep.md` iterates the
  same closed map for 40 steps and records that the field anisotropy contracts
  below the `P_2` threshold and grows above it.
- `research_log/2026-07-05-chapter5-root-branch.md` solves the full finite
  residual at one above-critical nonconstant point, closing `H(mu)` and
  `beta lambda_1` simultaneously to residual tolerance.
- `research_log/2026-07-05-chapter5-branch-continuation.md` traces a short
  above-critical nonconstant branch by natural continuation in `d rho`.
- `research_log/2026-07-05-chapter5-branch-free-energy.md` adds a reduced
  single-phase free-energy component diagnostic for matching isotropic and
  nematic branch points.
- `research_log/2026-07-05-chapter5-coexistence-residual.md` builds the first
  explicit I-N coexistence residual scaffold with phase density, pressure,
  global conservation, phase fraction, and low-order chemical-potential
  projection targets.
- `research_log/2026-07-05-chapter5-low-order-coexistence-root.md` closes the
  first low-order coexistence targets by introducing an explicit linear
  length-shift control for the nematic aggregate chemical potential.
- `research_log/2026-07-05-chapter5-nematic-length-penalty.md` replaces the raw
  shift interface with a named `nematic_length_penalty` correction object,
  recording the required length-proportional scale while keeping the surrogate
  boundary explicit.
- `research_log/2026-07-05-chapter5-parsons-lee-length-penalty.md` tests a
  finite-density Parsons-Lee quadratic length penalty against that target:
  it matches the low-order linear scale but leaves a measurable high-order
  length-curvature residual.
- `research_log/2026-07-05-chapter5-parsons-lee-scaled-branch.md` wires a
  Parsons-Lee excluded-volume scale into the Chapter 5 residual/free-energy
  closure itself and shows that the matched scale changes the branch only
  weakly, motivating the full density-derivative term.
- `research_log/2026-07-05-chapter5-parsons-lee-density-derivative.md`
  implements the first `F_Onsager G'(phi) d phi / d n_l` chemical-potential
  scaffold and finds that, under the current reduced sign convention, it gives
  a linear length shift opposite in sign to the required positive nematic
  penalty.
- `research_log/2026-07-05-chapter5-unified-free-energy-sign-ledger.md`
  records the current coexistence residual sign convention and identifies
  solvent/counterion/crowding or phase-dependent effective stacking as the
  most direct candidates for the required positive nematic length penalty.
- `research_log/2026-07-05-chapter5-screened-crowding-penalty.md` implements
  the first explicitly positive screened solvent/counterion/crowding-style
  penalty. It matches the required low-order positive length scale but leaves a
  measurable high-order curvature residual.
- `research_log/2026-07-05-chapter5-screened-crowding-scan.md` scans screening
  length and shows that larger screening lengths reduce high-order curvature
  while preserving the positive low-order target, approaching the linear
  length-penalty surrogate.
- `research_log/2026-07-05-chapter5-positive-penalty-family-comparison.md`
  compares linear, screened, and surface-like positive nematic penalties on
  the same coexistence target. The linear penalty is the exact numerical
  closure baseline; the best tested physical-shape candidate is the large
  screening-length family, while surface-like sublinear powers leave larger
  curvature residuals.
- `research_log/2026-07-05-chapter5-positive-penalty-switch.md` moves the
  positive correction families into the coexistence residual interface itself.
  Linear, screened, and surface-like corrections can now be applied as named
  switches while separately reporting low-order projection closure and
  remaining length-resolved curvature.
- `research_log/2026-07-05-chapter5-positive-penalty-branch-scan.md`
  continues the switched residual diagnostic across several above-critical
  branch points. In the fixed-density/fixed-fraction scaffold, the required
  positive length penalty grows along the branch and the nematic mean length
  stays above the isotropic mean length, while screened and surface-like
  physical-shape residual curvature grows with branch strength.
- `research_log/2026-07-05-chapter5-density-fraction-family.md` attempts the
  next density/fraction root step and shows why the current reduced pressure
  scaffold is underdetermined: with `Pi = aggregate_density`, pressure equality
  fixes equal aggregate densities, while phase fraction remains a free
  parameter that only changes the implied total molecular density.
- `research_log/2026-07-05-chapter5-density-fraction-residual.md` makes the
  low-order density/fraction root vector explicit:
  pressure equality, global conservation, phase-fraction admissibility, and the
  constant/linear chemical-potential projections. It confirms that the ideal
  pressure scaffold has a continuum of near-zero residuals rather than an
  isolated binodal root.
- `research_log/2026-07-05-chapter5-nonideal-pressure-hook.md` adds the first
  non-ideal pressure hook `Pi(rho) = rho + a rho^2` to that explicit residual
  vector. It changes pressure residuals for unequal aggregate densities, but it
  does not by itself break the equal-density zero family because no matching
  chemical-potential contribution has been added yet.
- `research_log/2026-07-05-chapter5-thermodynamic-excess-hook.md` adds the
  matching chemical-potential contribution from `f_ex(rho) = a rho^2`, verifying
  `mu_ex = 2 a rho` and `Pi_ex = a rho^2` in the residual vector. This makes
  the non-ideal hook thermodynamically consistent, but a scalar
  aggregate-density-only term still cannot select phase fraction on the
  equal-density family.

Next step:

- Stop treating the coexistence residual as an isolated code object. First
  derive pressure and all length-resolved chemical potentials from one
  phase-resolved free energy, then solve the cloud-point and full phase-fraction
  roots from that thermodynamic system.

## P2. Compute I-N Coexistence and Length Fractionation

Thesis location: Chapter 5.3 and 5.5.

The thesis writes separate isotropic and nematic populations, `n_iso,l` and
`n_nem,l`, but does not compute coexistence curves or fractionation.

Working hypothesis:

I-N coexistence should be solved by equality of chemical potentials and osmotic
pressure while preserving global molecular conservation.

Deliverable:

- Binodal curves in a reduced parameter space.
- Coexisting length distributions for isotropic and nematic phases.
- A check that longer aggregates preferentially enter the nematic phase, or a
  clear explanation of when that statement fails.

First scaffold:

- Use `research_log/2026-07-05-chapter5-6-theory-resolution-design.md` as the
  current design boundary: a binodal claim requires small length-resolved
  chemical-potential residuals, pressure equality, phase stationarity, lever-rule
  closure, and stability under `Lmax` and angular-grid refinement.
- Use `research_log/2026-07-05-chapter5-phase-resolved-thermodynamic-closure.md`
  as the thermodynamic boundary for the next implementation: every non-ideal
  correction must provide a free-energy density contribution, its
  length-resolved chemical-potential derivative, and its matching pressure
  contribution.
- Use `research_log/2026-07-05-chapter5-modal-phase-state-bridge.md` as the new
  single-phase backend boundary: the coexistence residual can now be driven
  from direct modal roots instead of full angular-grid branch diagnostics.
- Use `research_log/2026-07-05-chapter5-modal-coexistence-residual-bridge.md`
  as the branch-level backend boundary: the next root should consume the modal
  `Chapter5BranchFreeEnergyComparison` directly and solve the density/fraction
  variables, rather than rebuilding a full angular-grid branch first.
- Use `research_log/2026-07-05-chapter5-modal-low-order-root.md` as the reduced
  root boundary: the modal backend can now close the low-order target with a
  fitted length-linear nematic shift. The next step is to replace that fitted
  shift with physical state variables and solve the full density/fraction root.
- Use `research_log/2026-07-05-chapter5-modal-molecular-quadratic-root.md` as a
  negative control for that physical root: qN-only pressure response is not
  enough and should be augmented with a state-dependent molecular/osmotic or
  reservoir variable instead of retuned alone.
- Compute reduced aggregate chemical potentials, osmotic pressure, and
  stationarity residuals for any finite length distribution.
- Compare isotropic and nematic diagnostics without yet claiming coexistence;
  the nonzero residuals define the target for the later binodal/root solve.
- For Chapter 5 branch diagnostics, compute a pressure/conservation/fraction
  aware I-N residual and project the length-resolved chemical-potential
  mismatch onto low-order length moments.
- Close the constant/linear low-order coexistence targets with an explicit
  linear shift; use the required shift scale as the target for physical
  correction terms rather than treating it as a final binodal.
- Replace the raw linear shift with a named nematic length-penalty correction;
  this improves the model interface but still requires physical calibration
  before it can be interpreted as a real coexistence mechanism.
- Match a Parsons-Lee finite-density quadratic correction to the required
  low-order length scale; treat the remaining length-curvature residual as the
  next target for a physical free-energy derivative rather than as a solved
  binodal.
- Wire the corresponding Parsons-Lee scale into the Chapter 5 branch solve;
  the direct branch perturbation is small at the fitted scale, so the next
  coexistence task is the true length-resolved finite-density chemical
  potential rather than another global rescaling.
- Evaluate the first Parsons-Lee density-derivative chemical-potential term;
  it is length-linear but has the opposite sign from the required penalty,
  making sign-convention and additional-physics checks the next bottleneck.
- Use the unified free-energy sign ledger to avoid adding attractive
  mean-field or excluded-volume terms with the wrong sign for the current
  coexistence residual.
- Add a screened positive crowding penalty as the first sign-correct family;
  it closes the constant/linear projection but leaves enough curvature that a
  shape/parameter scan is required before calling it a physical mechanism.
- Scan the screened penalty length scale; large screening lengths reduce
  curvature below the Parsons-Lee quadratic diagnostic but approach the
  original linear surrogate, so physical calibration remains open.
- Compare positive correction families directly; the exact linear penalty
  closes the current finite low-order residual, while screened and surface-like
  shapes quantify how far plausible finite-length mechanisms are from that
  target.
- Apply the positive correction through a switchable coexistence residual
  interface. The next task is to continue this interface over density/branch
  points and report how residual curvature changes coexisting mean lengths.
- Continue the switched diagnostic along an above-critical branch. The current
  fixed-density/fixed-fraction scaffold shows `mean_length_N >
  mean_length_I`, with the fractionation ratio increasing from about `1.0027`
  to `1.0090`; the next missing root variables are total density and phase
  fraction.
- Trace the density/fraction coexistence family at fixed aggregate density.
  Under the current ideal aggregate pressure, phase fraction is not selected:
  pressure equality and low-order chemical-potential closure hold for a
  continuum of phase fractions, with total molecular density implied by the
  lever rule. The next binodal step must add density-dependent pressure or a
  full tangent construction.
- Make the density/fraction residual vector explicit. The current vector is
  ready for a solver, but with ideal pressure it has a zero-residual family.
  The next test should compare ideal pressure against a non-ideal pressure term
  on the same residual vector.
- Add a non-ideal pressure hook to the residual vector. This verifies the
  pressure interface but also shows the next required constraint: the same
  non-ideal free-energy term must add matching chemical-potential shifts before
  it can select a unique phase fraction.
- Add the matching chemical-potential shift for `f_ex(rho)=a rho^2`. This
  separates pressure-only hacks from thermodynamically consistent terms, but it
  also proves that scalar aggregate-density-only non-ideality is insufficient
  to break the equal-density phase-fraction degeneracy.
- Keep the Parsons-Lee `B_lm` term as part of the baseline free energy, but do
  not expect it to replace the missing positive nematic length penalty on its
  own. The next coexistence mechanism to test should be sign-controlled
  solvent/counterion/crowding or phase-dependent effective stacking, evaluated
  through the same `F -> mu, Pi` phase-state interface.
- Treat the phase-dependent molecular excess coefficient `k_alpha` as the next
  calibration or derivation target. It closes the tested equal-density branch
  when applied in the nematic phase, but it must still be derived from a
  concrete solvent/counterion/crowding or effective-stacking model and embedded
  in a root that selects aggregate density and phase fraction.
- The next density/fraction mechanism must either make `k_alpha` depend on a
  physical state variable or add a thermodynamically consistent free-energy term
  with nonzero pressure response; a constant per-molecule nematic excess alone
  leaves the phase fraction unselected.
- The next root should solve for aggregate density and phase fraction with this
  pressure-responsive molecular excess term enabled in a richer model than
  qN-only, then test whether the resulting coexistence point is stable under
  length-grid and angular-grid refinement.
- The solvent/counterion offset closure gives a calibrated coexistence
  scaffold, not a predictive phase diagram. The next physical task is to derive
  `omega_alpha`, `k_alpha`, and `q_alpha` from solvent concentration, salt,
  screening, or crowding variables and then rerun the root without fitting them
  pointwise.
- Use the molecular-osmotic closure branch as the calibration target for that
  physical derivation; a candidate theory should predict the branch trends, not
  merely close one selected state.
- Use the molecular-osmotic trend fits as the next theory target: derive a
  solvent/counterion/crowding or effective-stacking free-energy term whose
  state derivatives predict the positive `k_N` slope, negative `omega_N` slope,
  and observed curvature before claiming a predictive coexistence mechanism.
- Use the unified excluded-volume target-match scan as a negative control:
  positive fixed-ODF excluded volume matches the required linear target only on
  the first part of the branch, then its linear response changes sign and would
  require a negative coefficient. The next predictive mechanism must therefore
  combine hard-core pressure/stability with a separate state-dependent
  solvent/counterion/crowding or effective-stacking contribution.
- `research_log/2026-07-05-state-dependent-molecular-osmotic-closure.md`
  replays the molecular-osmotic branch with smooth quadratic functions of the
  fractionation ratio instead of pointwise target values. The replay stays
  within `2.57e-4` residual on the tested branch, so the next theoretical
  target is no longer just a list of fitted points: it is a pair of state
  functions `k_N(x)` and `omega_N(x)` that a physical solvent/counterion/
  crowding/effective-stacking model must derive.
- `research_log/2026-07-05-one-latent-reservoir-replay.md` tightens that
  target again by replacing the independently fitted `omega_N(x)` with a
  one-latent relation `omega_N = a + b Delta J_eff,N`, evaluated from the
  direct modal branch. The replay remains within `2.57e-4` residual, so the
  next physical derivation can first target one reservoir/screening coordinate
  instead of two unrelated state functions.
- `research_log/2026-07-05-one-latent-reservoir-root.md` attempts the stronger
  density/fraction root with unknowns `rho_I, rho_N, phi_N, z`. It reduces the
  qN-only maximum residual from about `3.6e-3` to about `6.7e-5`, but still
  drives the phase fraction to a boundary. This rules out the current
  one-latent algebraic coupling as a complete interior-binodal mechanism.
- `research_log/2026-07-06-chapter5-parent-binodal-boundary-collapse.md`
  classifies the nontrivial parent-binodal/modal attempt as the same kind of
  cloud-limit routing case rather than an interior binodal. The solve closes
  length-resolved chemical potentials to `1.85e-10` and modal stationarity to
  `6.48e-14`, but lands at `v_N = 0.99695` with a remaining lever-rule
  residual `9.14e-3`. Since the boundary is `v_N -> 1`, the corresponding
  cloud/shadow problem is nematic cloud / isotropic shadow, not another forced
  interior parent-binodal solve. The reduced cloud/shadow equality residual is
  `1.22e-3` after dropping the lever-rule block, and it is a pure pressure
  residual: a positive nematic-cloud osmotic offset
  `omega_cloud,N = 0.00122208136345` closes it while leaving the
  length-resolved chemical-potential residual at `1.85e-10`. The physical
  mechanism question is now whether salt/counterion/crowding/solvent activity
  can derive that sign and scale. The unified mechanism ledger below shows that
  this target needs a reservoir/grand-potential-like osmotic term: the existing
  counterion molecular channel is pressure neutral, while raw salt-screened
  excluded volume is pressure-active but also changes length chemical
  potentials.
- `research_log/2026-07-05-one-latent-cloud-point-root.md` reinterprets that
  boundary result as an isotropic-cloud / nematic-shadow problem and solves the
  reduced root with unknowns `rho_cloud,I`, `rho_shadow,N`, and `z`. At the
  tested branch point, pressure and low-order chemical-potential equality close
  to about `1e-10`, with `<l>_N / <l>_I = 1.0050`. This is the first reduced
  cloud-point / length-fractionation closure from the one-latent modal backend.
- `research_log/2026-07-05-one-latent-cloud-point-branch.md` continues that
  reduced cloud-point root along the short modal branch. The two middle branch
  points close to `1e-13` scale, while the shallow and deep endpoints hit the
  calibrated reservoir bounds `z -> 0` and `z -> 1`. The length-fractionation
  ratio increases monotonically from about `1.0027` to `1.0090`, but the
  current one-latent reservoir range covers only part of the cloud line.
- `research_log/2026-07-05-one-latent-cloud-point-modal-cutoff-refinement.md`
  checks the two interior cloud points against a `P0..P10` modal reference.
  The maximum cloud-density error is about `3.2e-9`, the maximum latent-
  coordinate error is about `1.6e-8`, and the maximum fractionation-ratio error
  is about `1.2e-9`. The interior cloud window is therefore not a `P0..P8`
  modal truncation artifact at this resolution.
- `research_log/2026-07-05-one-latent-cloud-point-grid-refinement.md` checks
  the same interior cloud points against a 32-point angular-grid reference. The
  cloud-density and shadow-density errors are about `6.9e-5`, the latent-
  coordinate error is about `1.4e-3`, and the fractionation-ratio error stays
  below `4e-7`. The cloud densities have visible but controlled angular-grid
  sensitivity; the length-fractionation trend is much more stable.
- `research_log/2026-07-05-one-latent-cloud-point-length-refinement.md` checks
  the same interior cloud points against an `lmax = 14` aggregate-length
  reference. The maximum cloud-density error is about `8.0e-11`, the maximum
  latent-coordinate error is about `4.1e-11`, and the maximum fractionation-
  ratio error is about `4.3e-14`. The interior cloud window is therefore not an
  aggregate-length truncation artifact; angular quadrature and reservoir-range
  physics are now the active limitations.
- `research_log/2026-07-05-unbounded-one-latent-cloud-point-branch.md` removes
  the artificial `[0, 1]` clipping on the fitted reservoir coordinate while
  keeping the same one-latent `omega_N(Delta J_eff,N)` relation. The full
  four-point cloud branch then closes with maximum residual about `3.8e-11`.
  The endpoints require only a modest extrapolation, `z = -0.00385` and
  `z = 1.01313`, so the bounded endpoint failures are reservoir-range
  failures rather than cloud/shadow equation failures.
- `research_log/2026-07-05-screening-reservoir-map.md` converts that
  unbounded `z` requirement into a finite screening-coordinate target using
  `z_eff(u) = z0 + chi log(u/(1-u))`. Mapping `u = 0.05...0.95` onto the
  required cloud-branch range gives `chi = 0.1727`, with reconstruction error
  at machine precision. This is now the quantitative target for a physical
  salt/counterion/crowding derivation.
- `research_log/2026-07-05-salt-log-reservoir-map.md` replaces the abstract
  screening coordinate with an ionic-strength scale. If the same branch spans
  `I = 1...100 mM`, the required response is
  `z_eff(I) = -0.00385 + 0.22083 ln(I / 1 mM)`, with the two interior cloud
  points mapping to about `2.15 mM` and `9.40 mM`.
- `research_log/2026-07-05-debye-length-reservoir-map.md` rewrites that same
  salt target as a Debye-length target using
  `lambda_D[nm] ~= 0.304 / sqrt(I[M])`. The branch spans
  `lambda_D = 9.61...0.96 nm`, and the required response is
  `d z_eff / d ln(lambda_D) ~= -0.442`.
- `research_log/2026-07-05-screened-exponential-reservoir-map.md` tests the
  first microscopic-shaped candidate,
  `z_eff = z0 + A exp(-a/lambda_D)`. The best single-length fit gives
  `a = 2.98 nm`, maximum `z` error about `1.8e-2`, and opposite residual signs
  at the two middle branch points. One screened exponential captures the main
  trend but is not yet a complete reservoir mechanism.
- `research_log/2026-07-05-two-scale-screened-reservoir-map.md` adds a second
  screened channel while keeping both lengths above `0.5 nm`. The best fit uses
  `a1 = 1.37 nm` and `a2 = 10.72 nm`, reducing the maximum `z` error from
  `1.8e-2` to about `1.0e-7`. The cloud branch can therefore be represented by
  two screened response channels, but those channels still need microscopic
  free-energy assignments.
- `research_log/2026-07-05-two-scale-screened-cloud-point-replay.md` converts
  the two-scale predicted `z_eff(lambda_D)` back into `k_N` and `omega_N` and
  reevaluates the cloud/shadow residual. The maximum replay residual is about
  `9.3e-10`, so the two-scale response preserves pressure and low-order
  chemical-potential equality on the tested branch.
- `research_log/2026-07-05-two-scale-screened-free-energy-response.md` removes
  the latent-coordinate indirection and fits the same two screened bases
  directly to `k_N(lambda_D)` and `omega_N(lambda_D)`. The maximum errors are
  about `9.4e-10` and `4.4e-11`, respectively, and the replay residual remains
  about `9.3e-10`. The next step is therefore a microscopic derivation of
  these two free-energy response channels.
- `research_log/2026-07-05-screened-free-energy-model.md` packages that result
  as an explicit excess free-energy interface,
  `F_extra,N = k_N(lambda_D) rho_molecule,N + omega_N(lambda_D)`. The fitted
  sign target is now concrete: both screened molecular amplitudes are negative,
  while both screened osmotic amplitudes are positive. A microscopic theory
  must now predict these six coefficients rather than only replay them.
- `research_log/2026-07-05-screened-free-energy-predicted-cloud-root.md` uses
  that model predictively: after fixing `lambda_D`, `k_N(lambda_D)`, and
  `omega_N(lambda_D)`, it solves the overdetermined cloud root using only
  `rho_I` and `rho_N`. The branch still converges with maximum residual about
  `8.9e-9` and density errors below `7.2e-7`, so the fitted screened response
  supports an actual predicted cloud-root calculation on this test branch.
- `research_log/2026-07-05-screened-free-energy-mechanism-ledger.md` extracts
  the falsifiable mechanism target from that model. In the `1...100 mM` salt
  window, increasing salt raises `k_N` from about `-7.87e-3` to `1.49e-3` and
  lowers `omega_N` from about `9.10e-3` to `8.66e-3`. Any microscopic
  solvent/counterion/crowding/effective-diameter model must reproduce this
  sign ledger before it can be used as the predictive closure.
- `research_log/2026-07-05-screened-free-energy-mechanism-candidate-score.md`
  adds the pass/fail interface for those microscopic candidates. A candidate
  must pass the four amplitude sign checks and the two salt-trend checks, and
  its four screened amplitudes can now be compared by maximum relative error.

## P3. Extend Rigid-Cylinder Mixing Entropy Beyond Aligned Cylinders

Thesis location: Chapter 6.

The thesis derives mixing entropy for aligned rigid cylinders and for a less
dilute limit, but not for arbitrarily oriented cylinders coupled to nematic
order.

Working hypothesis:

The arbitrary-orientation version should be treated as an orientation-dependent
excluded-volume/mixing free-energy term. The aligned-cylinder formula is a
limit; the general theory needs an integral over orientational distributions
and a consistent finite-density correction.

Deliverable:

- A derivation comparing the aligned-cylinder entropy with an
  arbitrary-orientation form.
- A switchable free-energy term separating ideal aggregate mixing,
  orientational entropy, and excluded-volume/finite-density corrections.

Current design:

- Replace the aligned scalar `V_ex` in Chapter 6 by the ODF-averaged excluded
  volume `Vbar_ex[f] = integral integral f f' V_excl(Omega,Omega')`, with
  `V_excl = 2 L^2 D |sin gamma|` as stated in Chapter 10.
- `research_log/2026-07-05-chapter6-arbitrary-orientation-cylinder-entropy.md`
  implements the first arbitrary-orientation closure:
  `rho(log rho - 1) + rho integral f log f + 1/2 rho^2 Vbar_ex[f]`.
  The isotropic limit recovers `<|sin gamma|> = pi/4`; the parallel slender-rod
  angular term tends to zero.
- `research_log/2026-07-06-chapter6-orientation-limit-ledger.md` puts those
  limits into one executable interpolation. For
  `f_kappa(mu) proportional to exp(kappa P2(mu))`, increasing `kappa` raises
  the order parameter from `0` to `0.9969`, lowers the angular excluded-volume
  average from `pi/4` to `0.0571`, and increases the orientational entropy
  cost monotonically. This makes the aligned-cylinder Chapter 6 expression a
  controlled limit of the ODF-averaged entropy rather than a disconnected
  formula.
- `research_log/2026-07-06-chapter6-effective-excluded-cell-bridge.md`
  tightens that connection by inserting
  `g_eff[f] = (2L - 1) + Vbar_ex[f] / v_cell` directly into the Chapter 6
  less-dilute combinatorial entropy. This keeps the aligned lattice count and
  the continuous Onsager angular excluded-volume correction as separate terms:
  the aligned limit recovers `g(L)=2L-1`, while the isotropic limit adds the
  expected `2 L^2 D (pi/4) / v_cell` excluded-cell contribution. The same
  bridge now has a fixed-solvent `F -> mu, Pi` ledger:
  `mu_cyl = partial(beta F) / partial N` is checked against centered finite
  difference, and `Pi_proxy = N mu_cyl - beta F`. This is the thermodynamic
  interface needed before lifting the effective-cell entropy to a full
  length-resolved mixture. The same log now adds that first lift: for common
  ODF, `g_l[f] = 2L_l - 1 + 2L_l^2 D <|sin gamma|>_f / v_cell`, the
  polydisperse less-dilute entropy reduces to the one-length bridge and its
  analytic `mu_l` vector is checked by centered finite differences. The
  same log now closes the full cross-length pair matrix
  `g_lm[f_l,f_m] = L_l + L_m - 1 + 2 L_l L_m D <|sin gamma|>_lm / v_cell`.
  The pair-matrix `F -> mu_l, Pi` ledger reduces to the monodisperse bridge,
  is symmetric for two length-dependent ODFs, and matches centered finite
  differences. The pair-matrix ledger is now also exposed as a two-phase
  residual surface with `mu_l^N - mu_l^I`, `Pi_N - Pi_I`, and
  `<L>_N/<L>_I`. It now also has a fixed-ODF cloud/shadow root scaffold,
  `solve_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_root(...)`,
  where the unknowns are the cloud total count and length-resolved shadow
  counts. Identical pair-matrix states close to zero residual, and a two-length
  nontrivial fixed-ODF setup lowers the residual while preserving positive
  cloud/shadow counts. The same effective-cell log now adds
  `chapter6_effective_excluded_cell_pair_matrix_variational_derivative(...)`,
  which differentiates the pair-matrix free energy through
  `Q[f] = n^T g[f] n` and verifies the resulting ODF Euler field by centered
  finite difference. The ODF stationarity residuals are now concatenated with
  `Pi_shadow - Pi_cloud` and `mu_l^shadow - mu_l^cloud` by
  `evaluate_chapter6_effective_excluded_cell_pair_matrix_coupled_residual(...)`.
  This gives the correct equation vector for an ODF-coupled pair-matrix
  cloud/shadow solver. The same log now adds
  `chapter6_effective_excluded_cell_pair_matrix_natural_iteration_step(...)`
  and `solve_chapter6_effective_excluded_cell_pair_matrix_odf(...)`, a
  fixed-count constrained Euler-residual descent that lowers the pair-matrix
  free energy while keeping each ODF normalized. The first bridge between the
  two halves is now
  `iterate_chapter6_effective_excluded_cell_pair_matrix_cloud_shadow_once(...)`:
  it evaluates the initial coupled residual, solves the fixed-ODF count root,
  relaxes both ODF sets at the new fixed counts, and re-evaluates the coupled
  residual. This is still one alternating diagnostic step, not a complete
  nonlinear continuation, but it is the first executable link between phase
  count coexistence and ODF stationarity for the arbitrary-orientation
  pair-matrix entropy.
- `research_log/2026-07-07-chapter6-arbitrary-orientation-effective-entropy-functional.md`
  makes the single-phase formula explicit before the heavier pair-matrix
  machinery:
  `S/kB = S_pos[g_eff[f]]/kB - N int f log f`, with
  `g_eff[f] = 2L - 1 + Vbar_ex[f] / v_s`. For the representative
  `N = 2`, `M = 106`, `L = 3`, `D = 0.2` case, the isotropic state has
  `g_eff = 7.82743252579`, angular excluded cells `2.82743252579`, and zero
  orientational free-energy cost. A nematic `kappa = 8` state lowers angular
  excluded cells to `1.30734066511` but pays orientational free energy
  `4.15048517909`. A strongly aligned `kappa = 960` state reduces the
  positional entropy error relative to the aligned Chapter 6 formula to
  `0.00238412570253`. This gives the clean formula-level answer to the
  aligned-to-arbitrary-orientation entropy question; the remaining Chapter 6
  task is still the coupled cloud-shadow/ODF binodal continuation.
- `research_log/2026-07-07-chapter6-arbitrary-orientation-entropy-closure-ledger.md`
  adds a compact closure ledger for the same arbitrary-orientation entropy.
  It records the symmetric pair excluded-cell matrix
  `[[3.93581589223, 6.79512253326], [6.79512253326, 9.50284403154]]`, verifies
  zero pair-matrix asymmetry, and runs a fixed-count ODF relaxation. The free
  energy decreases monotonically from `-11.0181273428` to `-11.0181854152`
  with reduction `5.80724413375e-5`, while the max stationarity residual
  increases slightly from `0.00960174417783` to `0.00973434899834`. This is an
  important calibration: the current natural step is an energy-descent
  diagnostic for the arbitrary-orientation entropy, not yet a residual
  corrector. The next Chapter 6 task is to couple the pair-matrix entropy
  ledger to a cloud-shadow root with a true ODF residual corrector.
- `research_log/2026-07-07-chapter6-pair-matrix-stationarity-corrector.md`
  adds that missing single-step residual corrector. Moving in the positive
  projected Euler-residual direction with damping `1` lowers the max
  stationarity residual from `0.00960174417783` to `0.00947178199023`, a
  reduction of `1.29962187602e-4`, while increasing the free energy by
  `5.68100203964e-5`. This explicitly separates the energy-descent and
  residual-correction directions in the Chapter 6 pair-matrix entropy. The
  next solver-level task is a coupled constrained Newton or least-squares
  corrector that balances phase residuals, ODF stationarity, and thermodynamic
  consistency in one cloud-shadow system.
- `research_log/2026-07-07-chapter6-cloud-shadow-stationarity-corrected-step.md`
  connects that ODF residual corrector to the cloud-shadow ledger. The split
  diagnostic first solves the fixed-ODF count root, reducing the phase residual
  from `0.365004460162` to `1.45988782378e-5`, then applies one
  stationarity-correction step to both cloud and shadow ODFs at fixed counts.
  The corrected phase residual is `1.45929700146e-5`, cloud stationarity moves
  from `1.38230293206e-10` to `1.38230252223e-10`, and shadow stationarity
  moves from `1.52312343355e-5` to `1.5231077218e-5`. This is the first
  two-phase ledger connection for the arbitrary-orientation pair-matrix ODF
  residual, but still a split step rather than the final simultaneous
  counts/ODF Newton solve.
- `research_log/2026-07-07-chapter6-stationarity-corrected-split-iteration.md`
  repeats that split diagnostic until the next fixed-ODF count root leaves the
  excluded-cell feasible domain. Two accepted split steps reduce the maximum
  coupled residual from `0.365004460162` to `1.5231077218e-05` and then to
  `3.37201087852e-06`; the shadow stationarity residual falls from
  `0.00646074751407` to `2.12244971023e-07`. The termination reason is
  `root_failed`, which is the useful boundary result: Chapter 6 now has an
  improving split corrector, but the next theoretical solver must be a
  simultaneous constrained counts/ODF Newton or least-squares system.
- `research_log/2026-07-07-chapter6-p2-coupled-count-odf-corrector.md`
  builds the first simultaneous version of that solver architecture. The state
  contains log-count variables and one `P2` Boltzmann ODF strength per length in
  each phase, and the residual combines pressure equality, length-resolved
  chemical-potential equality, and both cloud/shadow ODF Euler stationarity
  blocks. In six accepted least-squares steps, the raw maximum residual falls
  from `0.365004460162` to `0.000181731980976`, while the shadow stationarity
  residual falls from `0.00646074751407` to `0.000113129343682`. This is not as
  small as the best split residual, but it removes the artificial separation
  between count and ODF updates. The next Chapter 6 closure should extend this
  `P2` ansatz to a constrained even-Legendre multimode Newton/least-squares
  system.
- `research_log/2026-07-07-chapter6-even-legendre-multimode-corrector.md`
  performs that first extension with `P2,P4,P6` ODF modes in the same
  simultaneous count/ODF residual. Relative to the P2-only coupled corrector,
  the six-step raw maximum residual improves from `0.000181731980976` to
  `8.51598553941e-05`, and the shadow stationarity residual improves from
  `0.000113129343682` to `4.08927417086e-05`. This is now a true multimode
  finite-dimensional approximation to the arbitrary-orientation cylinder
  entropy closure. It still does not beat the best split residual before the
  split root hits the excluded-cell feasibility boundary, so the next required
  solver ingredient is a feasibility-barrier or constrained continuation
  version of the multimode corrector.
- `research_log/2026-07-07-chapter6-barrier-multimode-corrector.md` adds that
  feasibility ingredient to the same simultaneous `P2,P4,P6` count/ODF state.
  With `feasibility_margin_floor = 0.05`, the recorded minimum remaining-cell
  fraction stays at `0.914513219287` or above, while the raw maximum residual
  falls further to `1.13836147957e-05` and the shadow stationarity residual to
  `7.49301443337e-07`. This is the strongest local Chapter 6 arbitrary-ODF
  corrector so far, but the corrected counts are very small; the next step is
  therefore parent-density or activity continuation using the barrier
  multimode block, not a claim of a completed phase diagram.
- `research_log/2026-07-07-chapter6-anchored-barrier-multimode-corrector.md`
  fixes that count-collapse caveat by adding log-total-count anchors and a hard
  minimum total-count fraction to the same `P2,P4,P6` barrier corrector. With
  `minimum_total_count_fraction = 0.25` and `count_anchor_weight = 0.05`, the
  raw residual remains at the same scale, `1.14038205972e-05`, but the final
  cloud and shadow totals stay near the starting branch
  (`1.75782848423` and `1.75781715321`, versus the unanchored totals near
  `0.02196`). The recorded minimum total-count fraction is
  `0.429355681001`, and the remaining-cell fraction stays at
  `0.914513219287` or above. This is now the preferred local Chapter 6
  arbitrary-ODF Newton block; the remaining problem is parent-density
  continuation, not accepting the near-empty unanchored branch.
- `research_log/2026-07-07-chapter6-anchored-parent-density-continuation.md`
  makes the first prescribed parent-density continuation from that anchored
  block. Over scale factors `1` and `1.05`, the final residuals are
  `1.14038205972e-05` and `1.21815774826e-06`; the final cloud totals increase
  from `1.75782848423` to `1.8414778129`, and the final shadow totals increase
  from `1.75781715321` to `1.84147747909`. The branch keeps the same recorded
  safety floors: minimum total-count fraction `0.429355681001` and minimum
  remaining-cell fraction `0.914513219287`. This is now the first Chapter 6
  arbitrary-ODF continuation scaffold; the missing step is to replace the
  externally prescribed scale grid by a true cloud-shadow binodal continuation
  with parent density, phase fraction, pressure equality, chemical-potential
  equality, and ODF stationarity solved together.
- `research_log/2026-07-07-chapter6-continuation-residual-ledger.md`
  decomposes that prescribed-scale branch by residual block. At scale `1`, the
  controlling block is pressure
  (`final_pressure_residual = -1.14038205972e-05`); at scale `1.05`, the
  controlling block is shadow ODF stationarity
  (`final_shadow_stationarity_residual = 1.21815774826e-06`). The corresponding
  maximum chemical-potential residuals are `7.80668521916e-06` and
  `2.5563889583e-07`, while cloud stationarity is already near `8e-09`. The
  current fractionation signal is weak but explicitly recorded:
  `1.00000067151,1.00000002471`. This ledger clarifies the next binodal task:
  the continuation must solve the individual pressure, chemical-potential,
  cloud-stationarity, and shadow-stationarity blocks, not only a scalar max
  residual.
- `research_log/2026-07-07-chapter6-parent-lever-rule-ledger.md` adds the
  missing parent-composition check for that same branch. A least-squares lever
  rule over `p_parent = (1 - phi_N) x_cloud + phi_N x_shadow` gives
  `parent_phase_fraction_candidates = 0,0` and zero parent-fraction
  reconstruction error, but the phase-fraction identifiability is only
  `8.3938664136e-07,3.08873959742e-08`. This is a useful negative diagnostic:
  the branch is not yet an identifiable two-phase binodal, because cloud and
  shadow length fractions are almost identical. The next Chapter 6 binodal
  solve must separate the two length distributions while retaining the
  pressure, chemical-potential, and ODF-stationarity closures.
- `research_log/2026-07-07-chapter6-binodal-residual-vector.md` turns the
  Chapter 6 binodal target into one explicit 165-dimensional residual vector:
  pressure, two chemical-potential residuals, cloud stationarity, shadow
  stationarity, and two parent lever-rule residuals. For the first anchored
  branch point the vector has `max_abs_residual = 1.14038205972e-05`,
  `max_phase_residual = 1.14038205972e-05`, shadow stationarity
  `7.69845258998e-06`, and zero lever-rule residual. This is the right
  residual interface for the next root solve, but the phase fraction is still
  not physical because `phase_fraction_identifiability = 8.3938664136e-07`;
  the future solve must move unknowns so that the two phase compositions
  separate while these residual blocks close together.
- `research_log/2026-07-05-chapter6-polydisperse-orientation-entropy.md`
  extends that closure to a length distribution with a common ODF:
  `sum_l rho_l(log rho_l - 1) + rho_total int f log f
  + D <|sin gamma|>_f (sum_l rho_l L_l)^2`. The monodisperse limit matches the
  existing Chapter 6 cylinder state, and the arbitrary-orientation tradeoff
  between orientational entropy and excluded volume is now explicit.
- `research_log/2026-07-05-chapter6-length-dependent-odf-entropy.md` implements
  the full prescribed-ODF pair-sum ledger:
  `sum_l rho_l int f_l log f_l + D sum_lm rho_l rho_m L_l L_m int int f_l f_m
  |sin gamma|`. When all `f_l` are identical it reduces to the common-ODF
  closure; when longer aggregates are more ordered, the pair angular matrix
  shows reduced excluded volume for long-long pairs.
- `research_log/2026-07-05-chapter6-variational-odf-bridge.md` takes the
  variational derivative of that `f_l` ledger. The Euler field is
  `log f_l + 2 D L_l sum_m rho_m L_m K[f_m]`, up to a normalization gauge, and
  a finite-difference test verifies the derivative against the full free
  energy.
- `research_log/2026-07-05-chapter6-natural-iteration-bridge.md` turns that
  Euler field into a natural-iteration update
  `f_l proportional to exp[-2 D L_l sum_m rho_m L_m K[f_m]]`. On the current
  prescribed-ODF scan, one damped step lowers the Chapter 6 free energy from
  `-1.3376` to `-1.4440` and reduces the stationarity residual from `6.09` to
  `2.15`.
- `research_log/2026-07-05-chapter6-natural-iteration-solver.md` iterates that
  update to a fixed point and verifies the parameter mapping to the existing
  Chapter 5-style length-dependent Onsager ODF solver:
  `molecular_weights_l = L_l rho_l`, `concentration = sum_l L_l rho_l`, and
  `excluded_volume_scale = D`. In the current low-density/small-diameter scan
  the solver converges in 72 iterations to the isotropic ledger
  `F = -1.59302183139`, with final step residual `8.12e-9` and stationarity
  residual `2.47e-8`.
- `research_log/2026-07-05-chapter6-thermodynamic-phase-residual.md` adds the
  `F -> mu_l, Pi` bridge for the length-dependent cylinder ledger. The
  chemical potentials are verified by fixed-ODF finite difference and the
  pressure by `Pi = sum_l rho_l mu_l - F`. A manually chosen longer-chain
  candidate phase gives `fractionation_ratio = 1.1503`, but still has pressure
  residual `-0.1263` and maximum chemical-potential residual `0.3456`, so it is
  a residual target, not a binodal.
- `research_log/2026-07-05-chapter6-cloud-shadow-root.md` turns that residual
  into a fixed-parent cloud/shadow root over `rho_cloud,I` and the
  length-resolved `rho_shadow,N,l`. Starting from the same long-chain-enriched
  candidate shadow, the root closes pressure and all length-resolved chemical
  potentials to `2.34e-12`, but lands on identical cloud and shadow densities
  with `fractionation_ratio = 1`. This is a negative control: the Chapter 6
  hard-cylinder entropy interface can solve the equations, but this parameter
  set does not produce a nontrivial I-N binodal.
- `research_log/2026-07-05-chapter6-maier-saupe-cloud-root.md` adds a
  length-dependent Maier-Saupe term to the same Chapter 6 ledger,
  `F_MS = -1/2 epsilon (sum_l rho_l L_l S_l)^2`. Its ODF Euler contribution,
  fixed-ODF chemical potential, and pressure contribution are all verified from
  the same free energy. At `epsilon = 4` the root has nonzero mean-field order
  density about `0.918`, but still closes to identical cloud/shadow length
  composition with `fractionation_ratio = 1.00000000001`.
- `research_log/2026-07-05-chapter6-parsons-lee-cloud-root.md` adds a
  Parsons-Lee finite-density scale
  `G(phi) = (1 - 3 phi / 4) / (1 - phi)^2` with
  `phi = a sum_l rho_l L_l` to the Chapter 6 excluded-volume term. The
  fixed-ODF chemical potential includes both the direct `G dF_base/d rho_l`
  piece and the `F_base G'(phi) a L_l` density derivative, verified by finite
  difference. At `a = 0.2`, the root reaches packing fraction `0.2198` but
  still closes to identical cloud/shadow length composition with
  `fractionation_ratio = 1.00000000001`.
- `research_log/2026-07-05-chapter6-phase-dependent-molecular-osmotic-root.md`
  adds the first phase-dependent molecular/osmotic response to the same
  Chapter 6 root:
  `F_mol = k_alpha sum_l rho_l L_l`, `F_omega = omega_alpha`. The molecular
  term shifts `mu_l` by `k_alpha L_l` with zero pressure contribution, while
  the osmotic term shifts pressure by `-omega_alpha` without changing `mu_l`.
  With `k_N = -0.10` and `omega_N = 0.03`, the cloud/shadow root closes to
  `9.15e-14` maximum residual and gives a nontrivial shadow with
  `fractionation_ratio = 1.05488528828`.
- `research_log/2026-07-05-chapter6-molecular-osmotic-grid-refinement.md`
  checks that nontrivial Chapter 6 root against angular-grid refinement. The
  `24/96` and `32/128` polar/azimuth roots both converge, with
  `fractionation_ratio` changing by only `3.57e-8` and maximum cloud/shadow
  density errors below `6e-9`. The fractionation signal is therefore not a
  coarse angular-grid artifact at this resolution.
- `research_log/2026-07-06-chapter6-screened-free-energy-bridge.md` connects
  the Chapter 5 two-channel screened free-energy model directly to the Chapter
  6 arbitrary-orientation root through
  `lambda_D -> k_N(lambda_D), omega_N(lambda_D)`. At `lambda_D = 9.61 nm`, the
  predicted coefficients are `k_N = -0.00786861475766` and
  `omega_N = 0.00909856308006`; the Chapter 6 root converges to
  `1.78e-9` maximum residual and gives a weak but positive
  `fractionation_ratio = 1.00320095135`.
- `research_log/2026-07-06-chapter6-screened-amplitude-gap.md` quantifies why
  the screened bridge is not yet enough. Relative to the stronger effective
  Chapter 6 target `k_N = -0.10`, `omega_N = 0.03`, the Chapter 5 screened
  prediction needs about `12.71x` more molecular-channel response, `3.30x`
  more osmotic response, and `17.15x` more fractionation signal.
- `research_log/2026-07-06-chapter6-screened-scale-target.md` asks the inverse
  calibration question: if the Chapter 5 screened response shape is kept fixed,
  what one response scale reproduces the Chapter 6 target fractionation? The
  answer is `16.289x`, giving `scaled_k_N = -0.128172117445`,
  `scaled_omega_N = 0.148206785005`, and a fractionation-ratio error of only
  `1.44e-8`. This shows that a uniform amplification can match fractionation
  but badly overproduces the pressure-only osmotic offset relative to the
  hand-selected `omega_N = 0.03` target.
- `research_log/2026-07-06-chapter6-molecular-channel-scale-target.md` repeats
  the scale calibration in a channel-specific way: hold `omega_N = 0.03` fixed
  and scale only the screened molecular channel. The required scale is
  `12.7086x`, giving `scaled_k_N = -0.0999989803041` and
  `fractionation_ratio = 1.0548846371`, within `6.51e-7` of the target. This
  avoids the uniform-scale osmotic overproduction and points to a stronger
  length-linear molecular/effective-diameter mechanism as the more plausible
  Chapter 6 route.
- `research_log/2026-07-06-chapter6-molecular-channel-candidate-score.md`
  turns that target into an executable candidate score. A molecular-only
  effective-diameter-style candidate passes with molecular scale `12.7086x` and
  osmotic amplification `1`, while the uniform screened multiplier is rejected:
  its molecular relative error is `0.282` and its osmotic amplification error is
  `3.94`.
- `research_log/2026-07-06-chapter6-molecular-channel-mechanism-ledger.md`
  converts the accepted molecular-channel target into a coefficient budget. At
  `beta = 1`, the low-salt screened bridge supplies
  `k_N = -0.00786861475766`, the Chapter 6 target is
  `k_N = -0.0999989803041`, and the missing mechanism must provide
  `Delta k_N = -0.0921303655465` while keeping `omega_N = 0.03`.
- `research_log/2026-07-06-chapter6-counterion-release-target.md` gives the
  first microscopic inversion of that budget. If
  `Delta k_N = -nu_release log(c_ref / c_s)` over the `1 mM -> 100 mM` salt
  window, the required release is `nu_release = 0.0200058546863` counterions per
  monomer, with zero residual against the coefficient target and no osmotic
  amplification.
- `research_log/2026-07-06-chapter6-counterion-release-salt-window-sensitivity.md`
  checks that this counterion-release target is not singular to one salt
  window. Across `1 -> 10`, `1 -> 100`, and `1 -> 1000 mM`, the required
  release ranges from `0.0400` down to `0.0133` counterions per monomer. This
  keeps the microscopic target in a small few-percent-per-monomer range.
- `research_log/2026-07-06-chapter6-counterion-binding-feasibility.md`
  translates that release range into a bound-counterion occupancy shift. With
  `q_site = 2` and `theta_I = 0.25`, the required per-site drop is only
  `0.0067...0.0200`, so the release target is not rejected by occupancy scale.
- `research_log/2026-07-06-chapter6-counterion-binding-free-energy-closure.md`
  adds the missing free-energy accounting. The Langmuir binding cost opposes
  release by `0.0177...0.0526`, leaving a required nematic
  binding/electrostatic/order bonus of about `-1.32 kBT` per released
  counterion.
- `research_log/2026-07-06-chapter6-counterion-order-coupled-binding-closure.md`
  checks the simplest order-coupled version of that bonus. With
  `S_N - S_I = 0.8`, a shared `epsilon_order = 1.6533 kBT` per released
  counterion closes the tested salt-window coefficient targets to
  `2.7e-4` residual.
- `research_log/2026-07-06-chapter6-counterion-binding-law-two-scale-diagnostic.md`
  then checks whether the same `epsilon_order` can be placed directly into the
  Langmuir binding constant `ln K_alpha = ln K0 - epsilon S_alpha`. It cannot:
  `epsilon = 1.6533` over-releases `0.337` counterions per monomer, while the
  release-matching coupling is only `0.045...0.137` and leaves
  `1.21...1.29 kBT` per released counterion of missing bonus. The next
  counterion model therefore needs two channels: weak occupancy shift plus a
  separate order/electrostatic free-energy bonus.
- `research_log/2026-07-06-chapter6-counterion-two-channel-binding-closure.md`
  closes that two-channel coefficient ledger. The occupancy channel needs
  `epsilon_theta = 0.0449...0.1372`, while the separate bonus channel needs
  `epsilon_bonus = 1.5077...1.6144`; together they reproduce
  `Delta k_N = -0.0921303655465` with zero residual while preserving the
  `omega_N` budget.
- `research_log/2026-07-06-chapter6-counterion-two-channel-thermodynamic-ledger.md`
  maps the two-channel closure into the Chapter 6 `F -> mu_l, Pi` interface.
  For the `1 -> 100 mM` representative point, the counterion term gives
  `f_c = -0.124376`, `mu_l,c = -0.0921304 l`, and pressure zero to numerical
  precision. This confirms it currently behaves as a pressure-neutral molecular
  excess term rather than a reservoir/osmotic term.
- Treat this as a first closure, not an exact entropy. The stronger route is to
  fold it into a Parsons-Lee or scaled-particle `F_excluded` term that has the
  aligned Chapter 6 entropy as a limit.
- The next Chapter 6 refinement is to derive the successful
  `k_N, omega_N` response from physical solvent/counterion/crowding/screening
  variables, then test the resulting cloud/shadow root under length-cutoff and
  parameter refinement. Maier-Saupe attraction and simple Parsons-Lee rescaling
  remain useful controls but are insufficient on their own.

## P4. Unify Onsager Volume Exclusion and Maier-Saupe Mean Field

Thesis location: Chapter 5.

The thesis compares Maier-Saupe and Onsager formulations, but real chromonic
systems may contain stacking attraction, orientational mean-field attraction,
hard-core excluded volume, electrostatic repulsion, and solvent effects
simultaneously.

Working hypothesis:

Start from a unified free energy:

```text
F = F_stack + F_mix + F_orient + F_excluded + F_meanfield
```

Keep the Onsager/Parsons-Lee excluded-volume term and a Maier-Saupe-like
attraction term independently switchable so their effects on length
distribution and transition order can be compared.

Current sign audit:

- Onsager/Parsons-Lee corrections explored so far do not directly supply the
  positive nematic length penalty required by the low-order coexistence
  residual.
- A Maier-Saupe-like attraction probably lowers the nematic chemical potential
  of longer aligned aggregates, so it should be added only with explicit sign
  checks.
- A unified interface must distinguish free-energy terms that favor long
  nematic aggregates from terms that penalize them.

Deliverable:

- A unified free-energy interface where terms can be enabled or disabled.
- A controlled comparison explaining why Maier-Saupe and Onsager interactions
  produce different average-length trends in the thesis.

Current design:

- Keep the unified model at the free-energy level:
  `F_stack + F_mix + F_orient + F_excluded + F_meanfield +
  F_solvent/counterion`.
- `research_log/2026-07-05-unified-onsager-maier-saupe-free-energy-ledger.md`
  implements the first switchable ledger:
  `beta J sum rho_l + sum rho_l(log rho_l - 1) +
  rho_a integral f log f + D L0^2 <|sin gamma|> rho_m^2 -
  1/2 epsilon rho_m^2 S^2`. This makes the Onsager penalty and Maier-Saupe
  attraction independent terms with explicit signs.
- `research_log/2026-07-05-unified-free-energy-chemical-potentials.md`
  differentiates that ledger at fixed ODF:
  `mu_l = beta J + log rho_l + s_orient + 2 A rho_m l -
  epsilon rho_m S^2 l` and
  `Pi = rho_a + A rho_m^2 - 1/2 epsilon rho_m^2 S^2`.
- `research_log/2026-07-06-unified-onsager-maier-saupe-competition.md`
  turns that formula into a competition ledger. On the tested ordered ODF,
  the excluded-volume length slope is `+0.143676`, the Maier-Saupe slope is
  `-epsilon rho_m S^2`, and the crossover is
  `epsilon_c = 0.327046`. Below this strength, longer aggregates are penalized;
  above it, Maier-Saupe attraction favors longer aligned aggregates.
- `research_log/2026-07-07-unified-onsager-maier-saupe-length-trend-scan.md`
  makes that crossover a reproducible scan over Maier-Saupe strength. For
  `U = 0, 0.25, 0.5, 1, 2`, the Onsager excluded-volume length slope stays
  fixed at `+0.143675963427`, while the Maier-Saupe slope runs from `0` to
  `-0.878628304503`. The net slope crosses between `U = 0.25` and `0.5`,
  with analytic zero `U_c = 0.327046061891`; the first scanned point favoring
  long aggregates is `U = 0.5`. This directly encodes the thesis trend
  distinction: below `U_c` excluded volume penalizes long aggregates, above
  `U_c` mean-field attraction favors them.
- `research_log/2026-07-05-unified-phase-state-residual-sign-check.md`
  feeds the fixed-ODF unified terms into the Chapter 5 phase-state residual.
  On the tested branch, positive Maier-Saupe attraction shifts the low-order
  linear residual negatively, while the unified excluded-volume term shifts it
  positively.
- `research_log/2026-07-05-unified-residual-shift-branch-scan.md` extends that
  check along the branch. Maier-Saupe remains negative, but the unified
  excluded-volume linear shift turns slightly negative at the deepest tested
  branch point even though its pressure shift stays positive.
- `research_log/2026-07-05-unified-excluded-target-match-branch.md` compares
  the required positive molecular-osmotic target shift against the unified
  excluded-volume response per coefficient. The required coefficient is
  positive on the first three tested branch points but becomes negative at the
  deepest point, so the current fixed-ODF hard-core term cannot be the
  standalone Chapter 5 closure mechanism.
- Do not use Maier-Saupe attraction as a patch for the Chapter 5 coexistence
  residual unless its chemical-potential sign is checked against the
  length-resolved residual.
- The next step is to keep the unified excluded-volume term as a pressure and
  stability contribution, but derive the missing positive length trend from a
  separate state-dependent solvent/counterion/crowding or effective-stacking
  term before running a density/fraction root.

## P5. Add Solvent, Salt, Counterion, and Crowding Effects

Thesis location: Chapter 10 suggested future research, but it affects Chapters
3-6 directly.

The thesis treats stacking energy, excluded volume, and solvent effects mostly
as fixed parameters.

Working hypothesis:

Use effective parameters first, not a full molecular model:

```text
J_eff(T, c_salt, c_crowder)
D_eff(T, c_salt)
kappa_D or q_eff for electrostatic screening
chi_eff for solvent/crowding mixing
```

Deliverable:

- A reduced model showing how phase boundaries move under parameter changes.
- A later calibration layer using literature data or simulation.
- A sign-controlled positive penalty family that can be compared against the
  measured Chapter 5 coexistence target before full solvent/counterion
  calibration.

Important constraint:

Do not let this become the next main track before P1 and P2 are mathematically
clean. Solvent/crowding terms should enter after the Chapter 5 closure and
coexistence equations are explicit.

Current target:

- The state-dependent molecular-osmotic replay compresses the Chapter 5 branch
  target into functions of fractionation ratio. Along the tested branch,
  `k_N(x)` increases and crosses from negative to positive while `omega_N(x)`
  decreases. A solvent/salt/counterion/crowding theory should now be judged by
  whether its free-energy derivatives reproduce those signs and curvature,
  not merely whether it can close one selected coexistence point.
- `research_log/2026-07-05-effective-stacking-solvent-mechanism.md` translates
  the same target into thesis variables: `k_N(x)` is an effective nematic
  stacking shift `beta Delta J_eff,N(x)`, while `omega_N(x)` is a grand-potential
  offset with pressure contribution `-omega_N(x)`. On the current branch,
  `J_eff,N` rises from about `1.3922` to `1.4014` as fractionation increases,
  and the pressure offset becomes less negative. This is the immediate
  sign/curvature target for a microscopic solvent or counterion model.
- `research_log/2026-07-05-one-latent-reservoir-coupling.md` checks whether
  `Delta J_eff,N` and `omega_N` need two unrelated controls. On the tested
  branch they are nearly one-dimensional:
  `omega_N = 0.0087318 - 0.0466152 Delta J_eff,N`, with maximum residual
  `7.22e-5`. This suggests the next microscopic model can first try one
  reservoir/screening coordinate that simultaneously raises `J_eff,N` and
  lowers `omega_N`.
- `research_log/2026-07-05-one-latent-reservoir-replay.md` verifies that this
  one-latent relation is not just a correlation plot: when the coupled
  `omega_N(Delta J_eff,N)` is replayed through the Chapter 5 residual from the
  direct modal branch, the maximum residual remains about `2.57e-4`.
- `research_log/2026-07-05-one-latent-reservoir-root.md` then uses the same
  coupling in the actual density/fraction root. The residual improves by
  roughly two orders of magnitude against qN-only, but `phi_N` collapses to the
  phase-fraction boundary. The next solvent/counterion/crowding model must
  therefore add either a cloud-point formulation or an explicit stationarity
  equation for the reservoir coordinate.
- `research_log/2026-07-05-one-latent-cloud-point-root.md` takes the first of
  those routes. Removing `phi_N` and solving the cloud/shadow conditions gives
  a converged isotropic-cloud / nematic-shadow point with residuals below
  `1e-10`. The next P2 task is now cloud-point continuation and refinement,
  not another attempt to force this state into an interior phase fraction.
- `research_log/2026-07-05-one-latent-cloud-point-branch.md` performs the first
  continuation attempt. It identifies an interior convergence window rather
  than a full cloud line: middle points close, endpoints require reservoir
  values outside the current calibrated range. The next P2 step is refinement
  inside that window and then extension of the reservoir model.
- `research_log/2026-07-05-one-latent-cloud-point-modal-cutoff-refinement.md`
  completes the first of those refinement checks for the interior window. The
  next numerical checks should be angular-grid and length-cutoff stability
  before broadening the reservoir model.
- `research_log/2026-07-05-one-latent-cloud-point-grid-refinement.md` completes
  the angular-grid check.
- `research_log/2026-07-05-one-latent-cloud-point-length-refinement.md`
  completes the length-cutoff check. The next P2 step is no longer another
  cutoff refinement; it is extending the one-latent reservoir model so the
  cloud line can continue past the current endpoint saturations.
- `research_log/2026-07-05-unbounded-one-latent-cloud-point-branch.md` shows
  that a tiny effective reservoir extrapolation is enough to close those
  endpoints. The next P2 step is now to replace this unbounded diagnostic with
  a physical nonlinear reservoir map from solvent, salt, counterion, or
  crowding variables.
- `research_log/2026-07-05-screening-reservoir-map.md` provides the first
  finite-coordinate version of that replacement target. The remaining P2 task
  is microscopic: derive whether ionic screening, counterion release, or
  crowding free volume can generate an effective logit susceptibility near
  `0.173` while preserving the one-latent pressure/osmotic relation.
- `research_log/2026-07-05-salt-log-reservoir-map.md` expresses the same target
  directly in salt language: over `I = 1...100 mM`, the cloud branch needs
  `dz_eff / d ln I ~= 0.221`. The next solvent/salt model should derive the
  sign and magnitude of this response from Debye screening, counterion release,
  or crowding free volume rather than fitting `z` pointwise.
- `research_log/2026-07-05-debye-length-reservoir-map.md` turns that into a
  screening-length requirement: over `lambda_D = 9.61...0.96 nm`, the effective
  reservoir coordinate must increase with slope
  `d z_eff / d ln(lambda_D) ~= -0.442`. A microscopic electrostatic model can
  now be checked directly against this sign and scale.
- `research_log/2026-07-05-screened-exponential-reservoir-map.md` performs
  that first check. A single screened-exponential term gives a plausible
  length scale near `3 nm` but leaves `~0.018` residual in `z_eff`, so the next
  solvent/salt model should add either a second screened term, a counterion-
  release entropy term, or a crowding/free-volume contribution.
- `research_log/2026-07-05-two-scale-screened-reservoir-map.md` tests the first
  of those extensions. Two screened channels with scales near `1.4 nm` and
  `10.7 nm` reproduce the fitted reservoir coordinate to `1e-7` scale. The
  remaining solvent/salt task is now to derive these two channels from explicit
  electrostatic, counterion, or crowding free-energy terms.
- `research_log/2026-07-05-two-scale-screened-cloud-point-replay.md` checks the
  same two-channel response at the actual residual level. Replaying the
  predicted `k_N` and `omega_N` keeps the cloud/shadow residual below `1e-9`.
  The next task is therefore an explicit two-channel free-energy derivation,
  not another phenomenological replay.
- `research_log/2026-07-05-two-scale-screened-free-energy-response.md` makes
  that target sharper by fitting `k_N(lambda_D)` and `omega_N(lambda_D)`
  directly from the short and long screened bases. The numerical closure now
  identifies two fitted free-energy response functions, not just a fitted
  reservoir proxy.
- `research_log/2026-07-05-screened-free-energy-model.md` turns those response
  functions into the free-energy form that the coexistence residual actually
  consumes. This preserves the thermodynamic split between a length-linear
  molecular excess and a pressure-only osmotic offset.
- `research_log/2026-07-05-screened-free-energy-predicted-cloud-root.md`
  tightens the coexistence check from coefficient replay to a fixed-response
  cloud root. With the screened model coefficients fixed by `lambda_D`, the
  two remaining density variables can still satisfy the three low-order cloud
  conditions to `1e-8` scale on the current branch.
- `research_log/2026-07-05-screened-free-energy-mechanism-ledger.md` gives the
  next pass/fail test for physical mechanisms: the model must make the
  screened molecular channel negative and the screened osmotic channel
  positive, while giving `d k_N / d I > 0` and `d omega_N / d I < 0` across the
  tested salt window.
- `research_log/2026-07-05-screened-free-energy-mechanism-candidate-score.md`
  turns that test into a reusable candidate score. This is the interface the
  next microscopic derivation should satisfy before being used in a cloud-root
  or binodal calculation.
- `research_log/2026-07-06-unified-salt-screened-effective-diameter-response.md`
  tests the cleanest salt-to-free-energy insertion:
  `D_eff(lambda_D) = D_hard + D_screen exp(-a / lambda_D)` inside the unified
  Onsager excluded-volume term. Over `lambda_D = 9.61, 3.04, 0.961 nm`, the
  effective diameter falls from `0.1125` to `0.0850`, the excluded length
  coefficient falls from `0.1616` to `0.1221`, and the excluded pressure falls
  from `0.0970` to `0.0733`. This is a thermodynamically consistent positive
  osmotic/excluded-volume salt response, but it cannot by itself provide the
  negative molecular/effective-stacking channel required by the Chapter 5/6
  screened mechanism targets.
- `research_log/2026-07-06-unified-counterion-molecular-channel.md` inserts the
  complementary negative channel into the same unified `F -> mu_l, Pi` ledger:
  `f_c = k_c sum_l l rho_l` with `k_c = -0.09213` gives
  `mu_l,c = k_c l`, counterion pressure `1.4e-17`, and leaves the total
  osmotic pressure unchanged at `0.90910`. Reassigning the same free-energy
  density as a reservoir offset would create a spurious pressure shift
  `0.1244` and remove a maximum length-resolved chemical-potential correction
  `0.3685`. The current mechanism split is therefore explicit:
  screened `D_eff(lambda_D)` for positive excluded-volume/osmotic response,
  plus a counterion/effective-stacking molecular term for the negative length
  slope.
- `research_log/2026-07-06-unified-counterion-binding-derived-channel.md`
  removes the last hand-inserted coefficient in that negative channel for the
  representative `1 -> 100 mM` salt window. The unified coefficient is now
  derived from the two-channel binding ledger:
  `k_release = -0.09213`, `k_Langmuir = +0.02650`,
  `k_occupancy_bonus = -0.00108`, and
  `k_extra_order_bonus = -0.02542`, summing to
  `k_c = -0.09213` with zero coefficient residual. Passing this derived
  coefficient through the unified `F -> mu_l, Pi` ledger keeps pressure
  neutral and preserves the osmotic pressure.
- `research_log/2026-07-06-unified-cloud-shadow-osmotic-mechanism-targets.md`
  scores those unified channels against the new Chapter 5 cloud-shadow pressure
  target `omega_cloud,N = 0.00122208136345`. A pure reservoir/grand-potential
  offset closes the target exactly without changing length-resolved chemical
  potentials. The counterion molecular channel is rejected for this target
  because its pressure shift is `1.4e-17`. The salt-screened effective-diameter
  channel has the correct pressure direction, but its shift is about `24.5x`
  too large on the tested state and it changes the excluded-volume length
  chemical potentials. The next microscopic solvent/salt/counterion/crowding
  derivation must therefore produce a positive nematic-cloud osmotic offset
  whose leading effect is grand-potential-like.
- `research_log/2026-07-06-unified-reservoir-activity-osmotic-offset.md`
  turns that grand-potential target into an ideal activity-response scale:
  `omega_cloud = chi_res log(a/a0)`. For a `1 -> 100 mM` activity window, the
  required susceptibility is `chi_res = 2.6537e-4`; over one to three decades
  the range is `1.77e-4...5.31e-4`. This gives the next microscopic
  solvent/counterion/crowding derivation a quantitative acceptance target:
  produce a positive nematic-cloud reservoir susceptibility in that range while
  keeping the leading length-resolved chemical-potential perturbation small.
- `research_log/2026-07-06-unified-langmuir-reservoir-osmotic-offset.md`
  converts that susceptibility target into a phase-dependent Langmuir
  reservoir model,
  `omega = Gamma log[(1 + K_N a)/(1 + K_I a)]`. Across `1 -> 100 mM` and with
  `Gamma = 1`, the required nematic/isotropic binding multiplier is modest:
  `K_N/K_I = 1.0015...1.0136` for tested `K_I = 0.1...0.001`. The next
  microscopic step is therefore not an unconstrained offset fit, but deriving a
  slightly stronger nematic-cloud reservoir coupling at the `10^-3...10^-2`
  level from counterion, solvent, or crowding physics.
- `research_log/2026-07-06-unified-order-coupled-langmuir-reservoir.md`
  maps that binding multiplier onto
  `ln K_alpha = ln K0 + epsilon_res S_alpha`. For `S_N - S_I = 0.8`, the
  required positive coupling is `epsilon_res = 0.00187...0.01689`, depending on
  the baseline `K_I`. This is a pressure-only reservoir channel with the
  opposite sign and much smaller scale than the Chapter 6 counterion-release
  order coupling; it should be derived separately as a nematic-cloud
  grand-potential term, not folded into the length-linear molecular channel.
- `research_log/2026-07-06-chapter5-cloud-shadow-unified-reservoir-replay.md`
  replays that order-coupled Langmuir reservoir on the actual Chapter 5
  boundary-collapse residual. For the representative `K_I = 0.01`,
  `1 -> 100 mM`, and `S_N - S_I = 0.8` case, the required
  `epsilon_res = 0.003115` reconstructs the cloud offset
  `0.00122208136345` and reduces the corrected cloud-shadow residual to the
  already-closed chemical-potential scale `1.85e-10`, while preserving the
  length-resolved chemical-potential residual vector. This upgrades the
  reservoir channel from a separate unified target to a direct closure of the
  current Chapter 5 cloud-shadow pressure mismatch, but the microscopic
  solvent/counterion/crowding derivation remains open.
- `research_log/2026-07-06-unified-order-coupled-langmuir-site-free-energy.md`
  derives that order-coupled reservoir from a variational site free energy
  `x log x + (1-x) log(1-x) - x log(K0 a) - epsilon_res S x`. Stationarity
  gives `x* = K0 a exp(epsilon_res S)/(1 + K0 a exp(epsilon_res S))`, and the
  minimized site grand potential gives
  `-log[1 + K0 a exp(epsilon_res S)]`. For the representative `K_I = 0.01`
  case, the occupancy shift is tiny (`0.5 -> 0.500623`) but reconstructs the
  same `0.00122208136345` cloud offset with zero stationarity residual. The
  remaining microscopic problem is now narrower: derive the small positive
  `epsilon_res` from a specific solvent, counterion, or crowding free-energy
  mechanism.
- `research_log/2026-07-06-unified-crowding-free-volume-order-coupling.md`
  provides the first such microscopic-shaped mechanism:
  `epsilon_res = beta Pi_crowder Delta v1`, where an occupied reservoir site
  releases an order-dependent free volume
  `Delta v_free(S) = Delta v0 + Delta v1 S`. With representative
  `beta Pi_crowder = 0.25`, the Chapter 5 cloud-shadow target requires only
  `Delta v1 = 0.01246`, or a nematic-isotropic free-volume difference
  `0.00997` over `S_N - S_I = 0.8`. This reproduces the same reservoir offset
  without changing length-resolved chemical potentials. The remaining physical
  input is no longer the sign or algebra of the mechanism, but estimating the
  actual crowder osmotic pressure and site free-volume anisotropy from a
  specific solvent/counterion/crowding geometry.
- `research_log/2026-07-06-unified-crowding-free-volume-pressure-window.md`
  turns that single-point estimate into a feasibility window. With the working
  criterion `Delta v_between <= 0.05`, the tested
  `beta Pi_crowder = 0.025` point is too weak because it requires
  `Delta v_between = 0.09968`, while `beta Pi_crowder >= 0.1` is feasible
  (`0.02492`, `0.00997`, and `0.00249` for `0.1`, `0.25`, and `1.0`). The
  next solvent/counterion/crowding step is therefore a calibrated estimate of
  both `beta Pi_crowder` and the site free-volume anisotropy, checked against
  this pressure window.
- `research_log/2026-07-06-unified-ideal-crowder-concentration-window.md`
  maps that pressure criterion to a toy concentration scan with
  `beta Pi_crowder = c_crowder v_site`. For representative `v_site = 2`, the
  tested concentrations `0.01, 0.05, 0.125, 0.5` map to
  `beta Pi_crowder = 0.02, 0.1, 0.25, 1.0`, so the minimum feasible
  concentration is `c_crowder = 0.05` under the same
  `Delta v_between <= 0.05` bound. This makes the crowding route directly
  plottable as a concentration threshold; the remaining task is to replace the
  ideal equation of state with a calibrated solvent/crowder/counterion model.
- `research_log/2026-07-06-unified-virial-crowder-concentration-window.md`
  adds the first non-ideal crowder EOS,
  `beta Pi_crowder = c_crowder v_site + B2 c_crowder^2`. With
  representative `v_site = 2` and `B2 = 20`, the pressure at
  `c_crowder = 0.04` becomes `0.112`, so this point is feasible even though
  it would be below the ideal threshold. The minimum feasible concentration in
  the tested grid shifts from `0.05` to `0.04`. The remaining calibration task
  is to estimate `B2` for a concrete solvent/crowder/counterion system and
  replay that EOS through the Chapter 5 cloud-shadow residual.

## P6. Explain Length-Distribution and Phase-Transition Mechanisms

Thesis location: Chapters 3-6, especially the Chapter 5 comparison of
Maier-Saupe and Onsager nematic solutions.

The thesis obtains important qualitative conclusions, such as different average
length trends under Maier-Saupe versus Onsager interactions, but it does not yet
turn those conclusions into a complete computable phase-diagram theory.

Working hypothesis:

The mechanism should be explained through competing terms in the aggregate
chemical potential:

```text
stacking gain
mixing entropy
orientational entropy
excluded-volume penalty
mean-field attraction
phase coexistence constraints
```

The key question is when these terms make longer aggregates enter the nematic
phase, when they shorten the nematic distribution, and when they force I-N
coexistence rather than a single homogeneous transition.

Deliverable:

- A reduced phase-mechanism map linking model terms to average-length trends,
  transition order, and coexistence/fractionation behavior.
- A clear distinction between numerical evidence, analytic mechanism, and
  parameter-calibration assumptions.

Current mechanism constraints:

- Maier-Saupe attraction is sign-wrong for the missing positive nematic length
  shift in the current reduced residual.
- Fixed-ODF hard-core excluded volume is sign-right only near the shallow part
  of the branch and becomes sign-wrong for the required target deeper on the
  branch.
- The unified Onsager/Maier-Saupe competition ledger gives the baseline
  mechanism: excluded volume contributes a positive length slope in `mu_l`,
  Maier-Saupe contributes a negative slope, and their tested crossover is
  `epsilon_c ~= 0.327`. This explains the opposite average-length tendencies
  without yet solving the solvent/counterion/crowding closure.
- A state-dependent molecular/osmotic term can replay the branch target with a
  small residual if its derivative makes `k_N` increase with fractionation and
  its pressure offset `omega_N` decrease. This is the current mechanism map
  target for the next physical derivation.
- In thesis notation, the same target is an increasing nematic effective
  stacking energy `J_eff,N(x) = J + k_N(x)/beta` plus a decreasing
  grand-potential offset `omega_N(x)`. The next mechanism map should derive
  those two state functions from a reservoir/screening variable rather than
  fitting them directly to the branch.
- The one-latent reservoir fit tightens this target: at current resolution,
  the reservoir variable can be taken as a monotone proxy for
  `Delta J_eff,N`, and `omega_N` is nearly linear with negative slope against
  that proxy. A successful microscopic explanation should now derive both the
  sign of this slope and the scale of the residual curvature.
- The one-latent reservoir replay keeps the residual within the same
  `2.57e-4` scale after replacing independent `omega_N(x)` fitting by the
  coupled relation `omega_N(Delta J_eff,N)`. The next mechanism map should
  therefore propose a concrete reservoir free energy and solve the latent
  coordinate with the coexistence variables, not merely fit it along the branch.
- The one-latent density/fraction root is the current negative control for that
  mechanism map: it improves pressure balance but still selects a boundary
  phase fraction. A complete mechanism must explain phase-fraction selection,
  not only the signs of `Delta J_eff,N` and `omega_N`.
- The cloud-point reformulation gives the first positive mechanism-level
  coexistence result: the same one-latent coupling closes pressure and
  low-order chemical-potential equality for an isotropic cloud with a slightly
  longer nematic shadow. A complete phase-diagram theory still needs
  continuation, refinement, and a microscopic derivation of the reservoir
  coupling.
- The first cloud-point branch continuation shows that the length-fractionation
  trend is monotone, but the fitted reservoir coordinate saturates at both ends
  of the scanned branch. This gives a concrete mechanism target: a microscopic
  reservoir theory must explain not only the slope of `omega_N(Delta J_eff,N)`,
  but also the accessible reservoir range or nonlinear continuation beyond the
  current calibrated interval.
- The modal-cutoff refinement shows that the interior part of this mechanism
  map is numerically stable under adding the `P10` angular-field mode. The
  remaining uncertainty is now less about modal truncation and more about
  reservoir physics, angular-grid refinement, and length-cutoff refinement.
- The angular-grid refinement shows that the fractionation trend is stable, but
  cloud density and `z` should be quoted with an angular-grid uncertainty at
  the current 24-point resolution. A production cloud-line calculation should
  use the 32-point grid or carry this error estimate forward.
- The length-cutoff refinement shows that aggregate truncation is not the
  limiting uncertainty in the current interior cloud window: `lmax = 12` and
  `lmax = 14` agree to about `1e-10` in cloud/shadow density and `1e-14` in the
  fractionation ratio. The mechanism question has therefore shifted back to
  reservoir physics and endpoint continuation.
- The unbounded-reservoir diagnostic narrows that mechanism question further:
  the current four-point cloud line only needs the fitted reservoir coordinate
  to extend from `[0, 1]` to approximately `[-0.004, 1.013]`. A microscopic
  reservoir model should therefore explain this effective range, not just the
  local slope of `omega_N(Delta J_eff,N)`.
- The screening-reservoir map turns that range into a response-amplitude
  target: a finite physical coordinate spanning `u = 0.05...0.95` needs
  `chi ~= 0.173` in `z_eff = z0 + chi logit(u)`. This makes the mechanism
  question falsifiable against candidate solvent/salt/counterion/crowding
  models.
- The salt-log map gives a more concrete experimental/theory target: if the
  relevant salt window is `1...100 mM`, the mechanism must supply
  `dz_eff / d ln I ~= 0.221`, with interior branch points near `2.15 mM` and
  `9.40 mM`. This can now be compared against Debye-length or counterion-
  release estimates.
- The Debye-length map translates that salt target into a physical screening
  length scale: the same branch requires `lambda_D` to decrease from about
  `9.6 nm` to `1.0 nm`, with `d z_eff / d ln(lambda_D) ~= -0.442`. This is the
  current quantitative bridge from the fitted reservoir coordinate to
  electrostatic screening theory.
- The screened-exponential map gives the first pass/fail mechanism check:
  one term with `a ~= 3.0 nm` captures the broad trend but leaves systematic
  middle-point errors around `1.8e-2` in `z_eff`. The mechanism explanation
  therefore needs at least one additional physical contribution beyond a
  single screened repulsion shape.
- The two-scale screened map shows that adding a second screened channel is
  sufficient at the current four-point level: `a1 ~= 1.4 nm` and
  `a2 ~= 10.7 nm` reduce the effective-reservoir error to `1e-7`. The physical
  explanation should therefore focus on assigning these short and long
  screening channels to specific contributions to `J_eff`, excluded diameter,
  counterion entropy, or osmotic pressure.
- The two-scale cloud replay closes the loop from mechanism coordinates back
  to coexistence equations: `lambda_D -> z_eff -> k_N, omega_N` keeps
  cloud/shadow residuals below `1e-9`. The remaining mechanism problem is now
  the derivation of those two channels from free-energy terms, not whether the
  two-channel response can support the observed length-fractionating cloud
  branch.
- The direct two-scale free-energy response sharpens that mechanism problem:
  `lambda_D -> k_N, omega_N` can be represented with the same short and long
  screened bases to `1e-9`-level cloud residuals. A theory solution should now
  assign the molecular channel mainly to a stacking/excluded-diameter response
  and the osmotic channel to solvent, counterion, or crowding free energy, then
  predict the fitted coefficients instead of retuning them.
- The screened free-energy model makes this coefficient target explicit:
  `k_short < 0`, `k_long < 0`, `omega_short > 0`, and `omega_long > 0` for the
  current branch fit. This sign ledger should be used to reject candidate
  solvent/salt mechanisms that move pressure and length fractionation in the
  wrong direction.
- The predicted screened cloud root shows that the same coefficient target is
  not merely a residual replay artifact: after fixing the coefficients from
  `lambda_D`, the cloud densities remain recoverable from an overdetermined
  pressure/chemical-potential root. The next mechanism test should therefore
  be microscopic coefficient prediction, not another fitted branch replay.
- The screened free-energy mechanism ledger turns that into a concrete
  falsification rule: a candidate salt/counterion/crowding theory must predict
  negative screened amplitudes in the molecular channel, positive screened
  amplitudes in the osmotic channel, and the observed salt trends
  `k_N` increasing while `omega_N` decreases from `1` to `100 mM`.
- The mechanism candidate score now makes that falsification rule executable:
  a wrong-sign molecular short-channel candidate is rejected before any cloud
  root is solved.
- The Chapter 6 screened bridge shows the same free-energy interface is
  portable across the arbitrary-orientation cylinder entropy root, but the
  current Chapter 5-calibrated amplitudes produce only weak Chapter 6
  fractionation (`1.00320` versus the hand-selected effective root's
  `1.05489`). A microscopic theory must therefore explain both the sign and the
  larger Chapter 6 amplitude if this mechanism is to resolve the rigid-cylinder
  length-distribution problem.
- The Chapter 6 amplitude-gap diagnostic turns that qualitative boundary into
  a coefficient target: about `12.71x` molecular-channel amplification,
  `3.30x` osmotic-channel amplification, and `17.15x` fractionation-signal
  amplification relative to the current Chapter 5 screened response. Candidate
  effective-diameter, counterion-release, or crowding-pressure models should be
  judged against this amplitude target before being treated as explanations.
- The scale-to-target diagnostic adds a sharper constraint: a one-scale
  amplification of the screened response needs `s = 16.289` to match the target
  fractionation. That same scale makes the osmotic channel too large
  (`0.1482` versus the effective `0.03` target), so the next microscopic model
  should not be a uniform screened-response multiplier; it should create a
  channel-specific molecular/effective-diameter response or a coupled ODF
  mechanism that avoids overproducing pressure-only osmotic offset.
- The molecular-channel scale diagnostic identifies the better channel-specific
  target: with `omega_N` fixed at the effective `0.03` value, scaling only the
  screened molecular channel by `12.7086x` recovers the target fractionation
  while keeping osmotic amplification exactly `1`. This makes
  length-linear effective stacking, effective diameter, counterion release into
  aggregate length, or length-dependent screened excluded volume the next
  mechanisms to derive and test.
- The molecular-channel candidate score makes the next falsification step
  cheap: a mechanism should first report its molecular response scale and
  osmotic amplification. It should pass the `12.7086x`, osmotic-amplification
  `1` target before being sent through the expensive Chapter 6 cloud/shadow
  root. The current uniform screened multiplier fails this score.
- The molecular-channel mechanism ledger gives the next derivation a concrete
  coefficient: find a physical term that contributes about
  `Delta k_N = -0.09213` to the nematic length-linear chemical potential while
  leaving `omega_N` near `0.03`. This is the coefficient-level bridge from the
  current effective root to a microscopic effective-stacking, effective-diameter,
  counterion-release, or length-dependent screened-excluded-volume model.
- The counterion-release inversion turns that coefficient into a small physical
  target: roughly `0.020` released counterions per monomer across `1 mM` to
  `100 mM` salt would supply the missing `Delta k_N` without changing
  `omega_N`. A proper counterion model should now derive or reject this release
  number from binding/electrostatic physics.
- The salt-window sensitivity keeps that target calibrated: the release target
  stays in the `0.013...0.040` counterions-per-monomer range over one to three
  salt decades. This makes the next counterion-binding derivation a small
  quantitative problem rather than an arbitrary large correction.
- The counterion-binding feasibility gate translates that release target into
  a bound-fraction shift. With two charged sites per monomer and isotropic
  bound fraction `0.25`, the required per-site occupancy drop is only
  `0.0067...0.0200`, with `K_N / K_I = 0.896...0.965`. The next theoretical
  step is therefore an explicit binding/electrostatic free energy for
  `theta_alpha(c_s, rho_alpha, S_alpha)`, not another fitted amplitude scan.
- The explicit counterion-binding free-energy ledger adds that missing check:
  reducing the nematic bound fraction carries a Langmuir site cost
  `q ln[(1 - theta_N)/(1 - theta_I)] = 0.0177...0.0526` in the tested salt
  windows. Pure release entropy therefore does not close the mechanism by
  itself; a microscopic theory must also provide about `-1.32 kBT` per released
  counterion as a nematic binding/electrostatic/order bonus while preserving
  the `omega_N` budget.
- The order-coupled counterion binding diagnostic supplies the first compact
  candidate for that bonus: with `S_N - S_I = 0.8`, a single
  `epsilon_order = 1.6533 kBT` per released counterion closes the three tested
  salt windows to `2.7e-4` coefficient residual. The remaining task is to put
  this into an explicit `theta_alpha(c_s, rho_alpha, S_alpha)` binding law and
  derive its molecular and osmotic derivatives through `F -> mu_l, Pi`.
- The explicit binding-law diagnostic falsifies the simplest single-parameter
  version of that idea. If `epsilon_order = 1.6533` also weakens
  `ln K_alpha`, the model releases `0.337` counterions per monomer, far above
  the `0.013...0.040` target. Matching the occupancy shift needs only
  `epsilon_theta = 0.045...0.137`, so the next model must separate
  `epsilon_theta` from an additional order/electrostatic bonus channel.
- The two-channel binding closure supplies that separation at the coefficient
  level: `epsilon_theta = 0.0449...0.1372` controls counterion release, while
  `epsilon_bonus = 1.5077...1.6144` supplies the missing order/electrostatic
  free-energy channel. The next unresolved step is physical assignment and
  thermodynamic differentiation, not another one-parameter binding scan.
- The two-channel thermodynamic ledger completes the first differentiation pass:
  at the representative `1 -> 100 mM` point, it contributes
  `mu_l,c = -0.0921304 l` and zero pressure. This is consistent with treating
  the counterion mechanism as a molecular-excess channel; if the bonus is later
  assigned to an explicit reservoir, a separate osmotic pressure term must be
  derived rather than assumed away.
- `research_log/2026-07-06-chapter6-counterion-bonus-assignment.md` makes that
  assignment constraint executable. Reassigning the extra counterion/order
  bonus as a reservoir offset gives zero length-resolved chemical potential,
  a maximum chemical-potential gap `0.1017`, and a pressure shift `+0.0343`.
  Therefore the current counterion candidate must be derived as a length-linear
  molecular/effective-stacking term, not as an `omega_N` substitute.
- The unified counterion molecular-channel diagnostic ports this assignment
  into the Chapter 3/5/6 common free-energy ledger. With
  `k_c = -0.09213`, it gives the required negative length slope, preserves
  osmotic pressure, and rejects reservoir reassignment with a larger full-grid
  chemical-potential gap `0.3685`. This links the Chapter 6 counterion
  mechanism directly to the unified Onsager/Maier-Saupe/free-volume framework.
- The unified binding-derived diagnostic then removes the direct coefficient
  insertion for the representative salt window: the same `k_c` is reconstructed
  from release entropy, Langmuir cost, occupancy bonus, and extra
  order/electrostatic bonus with zero residual. This gives the current
  mechanism map a real binding-law route into the unified free energy, although
  the order/electrostatic bonus still needs microscopic assignment.
- `research_log/2026-07-07-chapter5-reduced-landau-low-order-root.md` gives a
  more formula-first Chapter 5 route: a fixed reduced-Landau amplitude
  `A = 0.0027` determines `epsilon = 0.00986565359749`,
  `d_rho = 3.84537206232`, and a low-order I-N projection root with pressure
  residual `-2.66e-15`, projected/full chemical-potential gaps below `6e-14`,
  fractionation ratio `1.00000914176`, and remaining nematic length-linear
  channel `k_N = 3.58378053516e-06`. This is the cleanest handoff from
  near-critical Landau theory to the coexistence residual.
- `research_log/2026-07-07-chapter5-reduced-landau-kN-standard-state-target.md`
  and
  `research_log/2026-07-07-chapter5-reduced-landau-kN-binding-partition-target.md`
  translate that residual channel into a pressure-neutral standard-state
  molecular term and then into a two-state binding partition target. At
  `a = 100`, `K_I = 0.01`, the target is
  `K_N/K_I = 0.999992832452`, reconstructing the standard-state shift
  `3.58378053522e-06` with residual `6.37e-17`.
- `research_log/2026-07-07-chapter5-reduced-landau-kN-order-coupled-binding-target.md`
  rewrites the same binding ratio as an order-coupled law
  `ln K_alpha = ln K0 - chi S_alpha`. The molecular-weighted nematic
  order-parameter magnitude is `S_N = 0.00498712718186`, so the required
  penalty is only `chi = 0.00143721498421`; it reconstructs
  `K_N/K_I = 0.999992832452` exactly at printed precision and the
  standard-state shift with residual `6.65e-17`. This does not yet derive the
  mechanism from solvent, salt, or crowding variables, but it makes the
  microscopic acceptance target explicit.
- `research_log/2026-07-07-chapter5-reduced-landau-kN-order-coupled-site-free-energy.md`
  derives that reduced-Landau binding law from an explicit site free energy
  `x log x + (1 - x) log(1 - x) - x log(K0 a) + chi S x`. At
  `a = 100`, `K0 = 0.01`, the occupancy shifts from
  `x_I = 0.5` to `x_N = 0.499998208107`; stationarity closes exactly at
  printed precision, and replaying the minimized site grand-potential
  difference as `F_mech,N = Delta J_N sum_l l rho_l^N` gives pressure residual
  `-2.66e-15` and max full chemical-potential residual `5.77e-14`. The
  remaining microscopic problem is therefore to derive the small
  `chi = 0.00143721498421` from concrete solvent, counterion, crowding, or
  stacking physics.
- `research_log/2026-07-07-chapter5-reduced-landau-kN-crowding-free-volume-cost.md`
  maps that `chi` to a crowding/free-volume control
  `chi = beta Pi_crowder delta v_excl,per-order`. The required scale is very
  small: for `beta Pi_crowder = 0.25`,
  `delta v_excl,per-order = 0.00574885993685`, and the actual
  isotropic-to-nematic excluded-volume difference is only
  `2.86702956557e-05` because the reduced-Landau order gap is
  `0.00498712718186`. Even at `beta Pi_crowder = 0.025`, the required
  phase-to-phase volume difference is `2.86702956557e-04`. This suggests the
  scale is feasible; the unresolved physics is the sign and geometry of the
  microscopic crowding/solvation/counterion environment that would make nematic
  binding slightly weaker.
- The Chapter 5 Landau-seeded two-channel `k_N(a)` ledger now separates the
  low-order coexistence correction into a baseline molecular length channel and
  a counterion-release length channel. Both are explicit `F -> Delta mu_l -> Pi`
  derivative contributions, reconstruct the total `k_N(a) l` shift to
  `6.8e-21`, and remain pressure-neutral. The activity slope has a counterion
  interpretation; the nonzero baseline is now the clean unresolved microscopic
  target, likely a standard-state stacking, solvent, crowding, or binding
  offset rather than another numeric residual patch.
- `research_log/2026-07-07-chapter5-landau-seeded-baseline-stacking-shift.md`
  maps that baseline target to a nematic standard-state stacking shift rather
  than a naked residual coefficient. At `beta = 1`, the required assignment is
  `Delta J_eff,N = 3.49165894167e-06`, giving
  `J_eff,N = 1.40000349166` from the base `J = 1.4`. This exactly reproduces
  the baseline length-linear `Delta mu_l` with zero pressure shift. The next
  microscopic problem is therefore to derive
  `Delta J_eff,N(c_s, phi_c, theta, S)` from solvent/crowding/counterion or
  screened-electrostatic physics while also preserving the log-activity slope
  already assigned to the counterion-release channel.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-stacking-response.md`
  combines the baseline and log-activity slope into a compact response law:
  `J_eff,N(a) = 1.4 + 3.49165894167e-06
  + 1.41149987654e-07 log(a/1)`. This reconstructs the full near-critical
  `k_N(a)` branch with maximum length-shift error `6.8e-21`, zero pressure
  shift, and low-order replay residual `2.69e-11`. This is now the concrete
  acceptance target for solvent/crowding/counterion/screened-electrostatic
  theories: derive the intercept and log slope of `Delta J_eff,N(a)` before
  inserting the mechanism into a parent-binodal or cloud-shadow root.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-phase-diagram-replay.md`
  exposes the associated low-order phase table. Along the activity map
  `a = 1 -> 100`, `J_eff,N` rises from `1.40000349166` to
  `1.40000414168`, aggregate density rises from `1.81047746042` to
  `1.81701503487`, and fractionation rises from `1.00000051281` to
  `1.00003654567`, with residual below `2.7e-11`. This is the current
  reproducible phase-diagram interface for Chapter 5, not a completed binodal:
  the next solve must let parent density, phase fraction, and cloud/shadow
  distributions be determined by the full chemical-potential, pressure, and
  lever-rule conditions while using `J_eff,N(a)` instead of a naked `k_N(a)`.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-parent-binodal-seed.md`
  converts that phase table into solver-ready parent-binodal seeds. For each
  activity point, the parent length distribution is built as
  `rho_l^p = (1 - phi_N) rho_l^I + phi_N rho_l^N`; the length-resolved lever
  rule and global molecule residual are exactly zero, the pressure residual is
  below `2.7e-15`, and the corrected common-tangent gap
  `mu_l^I - mu_l^N - beta Delta J_eff,N(a) l` is below `2.7e-11`.
  This is still not an interior binodal because phase fraction and parent
  density are inherited from the low-order slice, but it is now a valid initial
  state for a full parent-binodal or cloud-shadow continuation.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-parent-log-state-seed.md`
  fixes the unconstrained solver layout for those seeds. With `lmax = 12`, the
  state vector is 25-dimensional:
  `[log rho_l^I, log rho_l^N, logit phi_N]`, and the residual vector is
  `[corrected mu_l, pressure, lever_l]`. The maximum residual remains
  `2.69e-11`, and the vector reconstruction error is exactly zero. This is the
  immediate interface for the next full fixed-ODF parent-binodal Newton or
  continuation solve.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-parent-continuation-tangent.md`
  adds the activity-continuation predictor direction on the same 25-dimensional
  log-state layout. Adjacent seed endpoints are reconstructed exactly, the
  maximum residual-tangent scale is `2.25e-10`, and all fractionation tangents
  are positive. The next missing component is therefore the Newton corrector:
  predict a new activity state, evaluate the full parent-binodal residual, and
  solve back to zero in `[log rho_l^I, log rho_l^N, logit phi_N]`.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-parent-predictor.md`
  turns that tangent into a concrete target-activity secant predictor. At the
  midpoint of the second activity interval
  `1.12465968548 -> 1.96668435053`, the predicted activity is
  `1.48722916967`, the state and residual vectors are both 25-dimensional,
  `phi_N = 0.37`, the fractionation ratio is `1.00000593014`, and all
  reconstructed phase densities remain positive. Endpoint reconstruction gives
  zero state error and `3.23e-27` residual error. This still is not a corrected
  interior binodal; it fixes the predictor half of the required
  predictor-corrector loop.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-parent-residual-replay.md`
  connects that predicted log-state to the true fixed-ODF parent-binodal
  residual evaluator. At the interval endpoint, the raw residual is
  `4.30e-5`, and inserting the activity-dependent nematic stacking correction
  lowers the corrected residual to `1.24e-12`, matching the existing seed.
  At the midpoint, evaluated against the interval-end fixed ODF, the corrected
  residual is still `2.07e-3` with lever residual `1.15e-6`; this exposes the
  actual next step as a Newton corrector on
  `[log rho_l^I, log rho_l^N, logit phi_N]`, followed later by a
  target-activity ODF/modal update.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-parent-corrector.md`
  runs that fixed-ODF Newton corrector at the midpoint activity. The corrected
  residual drops from `2.0716e-3` to `7.48e-8` in 13 iterations, a reduction
  factor of about `2.77e4`, after the line search is made robust to invalid
  density/overflow candidates. The corrected state, however, has
  `phi_N = 1` and `boundary_hit = 1`, with a large log-state update. Thus the
  density-only fixed-ODF corrector finds a boundary/cloud-shadow state, not an
  interior I-N binodal. The next aligned step is a target-activity modal/ODF
  update coupled to the parent corrector, or an explicit cloud-shadow
  continuation with the boundary phase fraction handled as such.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-parent-cloud-shadow.md`
  makes that routing explicit. The activity midpoint boundary state is a
  nematic cloud with isotropic shadow, with cloud fraction `1`, shadow fraction
  `0`, and pressure convention `Pi_cloud - Pi_shadow`. The cloud-shadow
  residual is `7.48e-8`, the parent-cloud distribution mismatch is
  `5.93e-8`, and the pressure residual is `4.61e-8`. The large stationarity
  residual (`7.08`) prevents claiming a full target-activity ODF solution, so
  the next real Chapter 5 step is explicit cloud-shadow continuation coupled
  to a modal/ODF update, not another density-only parent-binodal correction.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-cloud-shadow-stationarity.md`
  turns that warning into a solver-ready residual target. The joint vector is
  `37`-dimensional: `13` cloud-shadow chemical-potential/pressure residuals,
  `12` cloud-stationarity residuals, and `12` shadow-stationarity residuals.
  The cloud-shadow block is already small (`7.48e-8`), but the stationarity
  block dominates (`7.08`), so the next missing closure is a target-activity
  modal/ODF update, not another fixed-ODF density correction.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-cloud-shadow-modal-update.md`
  tests that next local operation. Re-solving the nematic cloud modal equation
  at the target activity closes the modal residual to `1.07e-12` and shifts
  the `P2` coefficient to `0.00273721432175`, but the cloud stationarity
  residual only changes from `7.07770080194` to `7.0776893863`, while the
  retained shadow stationarity residual remains `7.07768106598`. Thus the
  target-activity ODF update is a necessary component but not a solution by
  itself; the next real residual must be a coupled cloud-shadow/modal
  corrector that updates phase densities and modal coefficients together.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-coupled-cloud-shadow-modal-residual.md`
  makes that coupled corrector target explicit. The residual vector is
  `42`-dimensional:
  `13` cloud-shadow `mu_l/Pi` residuals, `5` cloud modal residuals, `12`
  cloud-stationarity residuals, and `12` shadow-stationarity residuals. At the
  current activity midpoint, the modal block is closed (`1.07e-12`), but the
  stationarity block remains `7.08`; after the modal update the cloud-shadow
  chemical-potential block is `1.64e-5`. This proves the next Chapter 5 step
  must be a simultaneous Newton/continuation solve in density variables and
  modal coefficients, not a sequential fixed-ODF solve followed by a
  single-phase ODF update.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-coupled-cloud-shadow-modal-gauss-newton.md`
  takes the first actual descent step on that coupled residual. The state
  vector has `29` variables
  `[log rho_cloud,l, log rho_shadow,l, modal coefficients, beta lambda_1]`, the
  finite-difference Jacobian is `42 x 29`, and a damped Gauss-Newton step with
  damping `0.125` reduces the max residual from `7.0776893863` to
  `6.19297814329`. This is not yet a solved binodal: the stationarity block
  still dominates, and the cloud-shadow block rises to `1.80` during the
  unscaled step. The next numerical task is therefore a scaled, iterated
  coupled Newton/continuation corrector, not another one-shot diagnostic.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-scaled-coupled-cloud-shadow-modal-gauss-newton.md`
  implements that scaling at the one-step level. The block scales are
  `1.6370829627e-5` for cloud-shadow, `1e-6` for the modal block, and
  `7.0776893863` for stationarity. A damped scaled step with damping
  `0.03125` lowers the scaled max residual from `1` to `0.968750002498` and
  the raw max residual from `7.0776893863` to `6.85651161066`, while keeping
  the cloud-shadow block controlled at `1.58355464066e-5` rather than the
  unscaled comparison value `1.80`. This makes the next solver architecture
  concrete: iterate the block-scaled coupled Newton corrector and track both
  scaled and physical residual blocks.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-iterated-scaled-coupled-cloud-shadow-modal-gauss-newton.md`
  carries out that iteration at the activity midpoint. In three accepted
  steps with damping history `0.03125, 1, 1`, the scaled residual drops
  monotonically from `1` to `1.43932738153e-7`; the raw max residual drops from
  `7.0776893863` to `1.01871121316e-6`; the cloud-shadow block closes to
  `1.02140518266e-14`; and the modal block closes to `1.04155577883e-16`.
  This is the first local near-closure of the coupled activity
  cloud-shadow/modal system. It is still a single-point closure, not a full
  binodal or phase diagram; the next step is continuation over activity with
  length distributions, fractionation ratio, and cloud/shadow identities
  recorded at each corrected point.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-iterated-scaled-cloud-shadow-modal-continuation.md`
  wraps that corrector into a two-point activity continuation scaffold. At
  activity midpoints `1.48722916967` and `14.0238523614`, the corrected
  nematic/isotropic mean-length fractionation rises from `1.00000925832` to
  `1.00003643623`. The maximum final cloud-shadow residual is `1.78e-9`, the
  modal residual is at numerical precision, and the largest stationarity
  residual is `1.74e-6`. The second point is not yet strictly converged under
  the `1e-6` scaled tolerance, but it is already at `1.09e-4` scaled residual.
  The next implementation target is a proper predictor-corrector continuation
  that seeds each point from the previous corrected state rather than from the
  original interval endpoint.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-predictor-corrected-scaled-cloud-shadow-modal-continuation.md`
  implements that predictor-corrector continuation. The robust predictor
  transports the previous corrected displacement,
  `current local state + previous corrected state - previous local state`,
  instead of copying the previous activity state directly. In the repository
  default Python environment, this lowers the two-point maximum scaled residual
  from `1.08820307703e-4` to `2.81609021582e-8`; the second point is now
  converged, the cloud-shadow block closes to `1.42e-14`, and the corrected
  fractionation sequence remains increasing
  (`1.00000925832`, `1.00003643596`). This is a genuine Chapter 5 continuation
  advance, but it is still not the full binodal: the next target is a denser
  activity branch with adaptive step control and then a reconstructed
  I-N/fractionation phase diagram.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-dense-predictor-corrected-branch.md`
  turns the predictor-corrector into a resolved branch diagnostic. It attempts
  all current activity intervals `0,1,2`, rejects interval `0` explicitly, and
  keeps the converged branch over intervals `1,2`. The resolved branch has
  activity values `1.48722917767,14.0238523914`, increasing fractionation
  ratios `1.00000925832,1.00003643596`, and maximum scaled residual
  `2.81609021582e-8`. This is the first branch-level evidence suitable for a
  Chapter 5 I-N/fractionation table, while also documenting that the low
  activity interval still needs adaptive subdivision or a different initial
  basin before it can be counted as solved.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-binodal-fractionation-table.md`
  renders that resolved branch as explicit I/N table rows. The table preserves
  `attempted_interval_indices=0,1,2` and `rejected_interval_indices=0`, then
  reports two resolved activity rows with fractionation ratios
  `1.00000925832` and `1.00003643596`, isotropic mean lengths
  `1.1028899493` and `1.1006914388`, nematic mean lengths `1.10290016021` and
  `1.10073154355`, and maximum scaled residual `2.81609021582e-8`. The
  absolute aggregate-density totals are still internal log-state-scaled values,
  so the current claim is a residual-closed I/N fractionation table, not a
  final physical-concentration phase diagram. The next missing pieces are a
  physical concentration scale for the table and adaptive recovery of the
  rejected low-activity interval.
- `research_log/2026-07-07-chapter5-landau-seeded-activity-bidirectional-recovered-binodal-branch.md`
  shows that the low-activity rejection was a continuation-basin issue rather
  than evidence of a missing local root. Starting from the first converged
  forward point and continuing backward with the same corrected-delta predictor
  recovers interval `0`: its final scaled residual is `2.78984260712e-8`,
  cloud-shadow residual is `1.42e-14`, and fractionation is
  `1.00000234123`. The resulting branch covers all current intervals with
  activity values `1.06049973728,1.48722917767,14.0238523914`, increasing
  fractionation ratios `1.00000234123,1.00000925832,1.00003643596`, and maximum
  scaled residual `2.81609021582e-8`. Thus the present Chapter 5 status is a
  residual-closed three-row I/N length-fractionation branch in internal
  log-state coordinates. The remaining binodal task is no longer recovering
  the low-activity point, but attaching this branch to a physical concentration
  scale and rendering the final phase diagram.
- `research_log/2026-07-07-chapter5-activity-binodal-residual-vector.md`
  adds the explicit residual object needed for that next solve. For one
  corrected activity cloud-shadow/modal point, the vector layout is
  `cloud_shadow, modal_self_consistency, cloud_stationarity,
  shadow_stationarity, lever_rule`. In the diagnostic midpoint-parent check,
  the residual vector has size `54`, the existing coupled residual block has
  size `42`, the appended normalized lever-rule block has size `12`, and the
  max residual is `1.01871128777e-06`. The midpoint parent gives
  `phase_fraction_candidate = 0.500000000004` and lever-rule residual
  `2.77555756156e-17`, so this is a structural solver interface rather than a
  final physical concentration phase diagram. The next Chapter 5 binodal step
  is to use this residual vector with physical parent-density and phase-fraction
  unknowns.
- `research_log/2026-07-07-chapter5-activity-augmented-binodal-evaluator.md`
  turns that static residual object into a solver-facing evaluator
  `R(state_vector, phase_fraction_logit; parent)`. The state vector has size
  `29` (`log cloud densities`, `log shadow densities`, modal coefficients, and
  `beta lambda_1`), the residual vector has size `54`, and the block layout is
  still `cloud_shadow, modal_self_consistency, cloud_stationarity,
  shadow_stationarity, lever_rule`. On the corrected midpoint-parent diagnostic
  the evaluator reports `phase_fraction = 0.5`,
  `phase_fraction_identifiability = 7.5547695858e-06`, and
  `max_abs_residual = 1.01871128777e-06`. This is now the direct entry point for
  a Newton or pseudo-arclength solve over physical parent-density/activity and
  phase-fraction unknowns.
- `research_log/2026-07-07-chapter5-activity-augmented-binodal-gauss-newton-step.md`
  takes the first actual finite-difference Gauss-Newton step on that augmented
  evaluator. The unknown vector is `30` dimensional (`29` state variables plus
  `phase_fraction_logit`), the Jacobian is `54 x 30`, and the full damping
  candidate is accepted. On the midpoint-parent diagnostic the max residual
  drops from `1.01871128777e-06` to `9.1123236618e-08`, with phase fraction
  moving from `0.5` to `0.498696248682`. This is the first solver-level descent
  over the combined state/parent-fraction target, but it is still a one-step
  diagnostic; the remaining task is to iterate it and then continue the parent
  and activity variables to a physical phase diagram.
- `research_log/2026-07-07-chapter5-activity-augmented-binodal-newton-corrector.md`
  wraps that descent into a local augmented Newton corrector. For the same
  midpoint-parent target, the corrector records residual history
  `1.01871128777e-06 -> 9.1123236618e-08`, accepts one full-damping step,
  and reaches the working `1e-7` augmented max-residual threshold with
  `phase_fraction = 0.498696248682`. This upgrades the Chapter 5 activity
  binodal object from a one-shot diagnostic to a reusable local corrector. It
  is still not the final physical concentration phase diagram: the next
  unresolved step is to use this corrector inside parent-density/activity
  continuation and then render the length-fractionation binodal.
- `research_log/2026-07-07-chapter5-activity-augmented-binodal-branch-corrector.md`
  applies the augmented Newton corrector along the resolved activity branch
  rather than at a single point. On the two-point continuation
  `activity = 1.48722917767, 14.0238523914`, the branch ledger reports phase
  fractions `0.498696248682, 0.499633756744`, fractionation ratios
  `1.00000925832, 1.00003643593`, and final augmented residuals
  `9.1123236618e-08, 1.5379635207e-07`. This is the first branch-level
  activity binodal/fractionation ledger with explicit parent phase fractions.
  It still uses a diagnostic midpoint parent; the next closure is to continue
  parent density/activity as actual external controls.
- `research_log/2026-07-07-chapter5-activity-augmented-binodal-parent-phase-scan.md`
  varies the parent phase-fraction target for one resolved activity point. For
  targets `0.25, 0.5, 0.75`, the augmented residual closes to
  `9.11193164807e-08, 9.1123236618e-08, 9.11250186118e-08`, while the recovered
  phase fractions are `0.24687922995, 0.498696248682, 0.750526196817`. The
  maximum phase-fraction error is `0.00312077005013`, consistent with the weak
  current length-fractionation signal. This turns the lever-rule/phase-fraction
  part of the binodal into an explicit scan rather than a single midpoint
  check; the remaining task is to replace diagnostic parent mixtures with
  physical parent-density/activity continuation.
- `research_log/2026-07-07-chapter5-activity-augmented-binodal-phase-table.md`
  renders the final augmented-corrector states as an activity phase table. For
  activities `1.48722917767, 14.0238523914`, the table reports phase fractions
  `0.498696248682, 0.499633756744`, isotropic mean lengths
  `1.1028899703, 1.10069147372`, nematic mean lengths
  `1.10290011583, 1.10073146763`, and fractionation ratios
  `1.00000919905, 1.00003633526`, with max residual
  `1.5379635207e-07`. This is the first artifact that directly combines
  activity, phase fraction, final I/N length distributions, and residual
  closure from the augmented binodal corrector.
- `research_log/2026-07-07-chapter5-activity-augmented-parent-tie-line-fit.md`
  adds the external-parent diagnostic needed before a physical parent-controlled
  binodal continuation. For a parent exactly on the first augmented tie-line,
  the best-fit phase fraction is `0.499999999995` and the lever-rule residual
  is `2.77555756156e-17`. For a deliberately perturbed parent, the best fit
  is pushed to phase fraction `1`, but the residual remains
  `9.90240307972e-04`. This proves that arbitrary external parent
  distributions cannot be handled by changing phase fraction alone; the phase
  states must move in a parent-controlled augmented binodal solve.
- `research_log/2026-07-07-chapter5-activity-augmented-parent-tie-line-scan.md`
  lifts that parent diagnostic from one tie-line to the whole resolved
  activity table. A parent constructed as a `phi_N = 0.75` mixture on the
  second activity row is correctly assigned to
  `activity = 14.0238523914`, with best phase fraction
  `0.749999999994` and max lever-rule residual `1.39e-16`. The first activity
  row gives a nonzero L2 tie-line distance `0.00232677565558` and max distance
  `0.00178870343912`. This is now the outer diagnostic needed for physical
  parent-control: if no current activity row has small distance, activity and
  phase states must be continued rather than forcing a fixed-row lever rule.
- `research_log/2026-07-07-chapter5-activity-augmented-parent-tie-line-family-scan.md`
  turns the same tie-line diagnostic into a controlled parent path. Parents
  generated on the second activity row with `phi_N = 0.25, 0.5, 0.75` all
  recover `activity = 14.0238523914` and best row `1`, with recovered phase
  fractions `0.249999999999, 0.499999999998, 0.749999999994`. The maximum L2
  residual over the family is `1.82695385285e-16`, so the finite activity table
  is internally consistent for synthetic on-tie parent paths. The next gap is
  no longer the lever-rule projection itself, but continuation for external
  parent compositions or activity controls that are not already on a resolved
  tie-line.
- `research_log/2026-07-07-chapter5-activity-augmented-parent-activity-interpolation-scan.md`
  adds the first continuous activity seed for external parents. A parent
  constructed between the two resolved activity rows at interpolation fraction
  `t = 0.4` and phase fraction `phi_N = 0.65` is not represented exactly by
  either endpoint tie-line: the best discrete-row L2 distance is
  `0.000928555930987`. Interpolating the I/N distributions between adjacent
  rows in log activity recovers `t = 0.4`, `phi_N = 0.65`, and
  `activity = 3.64899838443`, with max residual `2.17e-19`. This is not the
  final parent-controlled binodal because stationarity, pressure equality, and
  length-resolved chemical-potential equality are not recomputed at the
  interpolated activity; it is the seed layer needed before the nonlinear
  continuation/corrector.
- `research_log/2026-07-07-chapter5-activity-augmented-targeted-parent-corrector.md`
  connects that continuous seed to the nonlinear predictor-corrector. At the
  interpolated seed `activity = 3.64899838443`, the targeted cloud-shadow/modal
  continuation reaches cloud-shadow residual `9.55e-09` and modal residual
  `2.66e-15`, but feeding the same external parent into the augmented Newton
  residual leaves a lever-rule residual `0.0010868654939` and
  `augmented_converged=False`. This is a useful negative result: endpoint
  tie-line interpolation is not a binodal solution after nonlinear phase-state
  correction. A first target-activity scan improves the lever residual slightly
  at `activity = 4.01389822288`, where the lever residual is
  `0.00103998787159`, but the coupled residual rises to `0.000173813916149`
  and the phase fraction collapses to the boundary. Extending the scan to a
  two-dimensional `(activity, phase_fraction_seed)` grid gives a best balanced
  residual `0.00103745842035` at `activity = 4.01389822288` and
  `phi_seed = 0.45`, with coupled residual `0.000229472359251`. This confirms
  that manual outer scans are not enough. A first finite-difference outer
  Gauss-Newton step over `[log activity, logit phi_seed]` lowers the balanced
  residual from `0.001086865442` to `0.00106743326332`, but it does so by
  driving `phi_seed` to `3.61e-72`, i.e. the phase-fraction boundary. A bounded
  line search with `0.05 <= phi_seed <= 0.95` keeps the accepted step interior,
  `phi_seed = 0.123361789085`, and lowers the balanced residual slightly to
  `0.00106740834044`, but the coupled residual rises to `0.000427966207781`.
  Adding a phase-anchor residual `0.01(phi_seed - 0.65)` changes the outer
  Jacobian to `55 x 2`, accepts a full step to
  `activity = 3.66109872945` and `phi_seed = 0.649504045213`, and lowers the
  balanced residual to `0.00106228203636`; however the coupled residual still
  rises to `0.000132651782216`. The anchor is therefore a useful regularizer,
  not a completed root. Iterating that phase-anchored reduced outer solve twice
  lowers the balanced residual a little further,
  `0.001086865442 -> 0.00106228203636 -> 0.00106079643014`, while keeping
  `phi_seed` near `0.6495`; it still does not converge and the coupled residual
  rises to `0.000228433114287`. The next solver must include the external
  parent lever rule directly in the activity/phase-state continuation unknowns.
  The first combined parent/activity/phase-state step now uses a
  `54 x 31` Jacobian over `[log activity, phase_state, phase_fraction_logit]`;
  its activity column is nonzero (`4.37793919296e-06`) and an
  interval-constrained line search accepts
  `activity = 3.66114358739 -> 2.26234945691`, lowering the max residual only
  from `0.00106079643014` to `0.00106070779625`. This proves the combined
  residual interface exists, but also shows the next missing ingredient:
  an interior phase-fraction equation or barrier inside that combined root.
  The first phase-anchored combined version adds
  `0.01(logit(phi)-logit(0.65))`, giving a `55 x 31` Jacobian and pulling the
  accepted phase fraction from `0` to `0.65` at fixed activity
  `3.66114358739`; the combined residual drops from the huge boundary-anchor
  value `5297.81255647` to `0.00108438776176`. This removes the boundary
  phase-fraction pathology, but it also raises the lever residual relative to
  the unanchored combined step. The scaled/block-balanced merit layer now
  reports the same `55 x 31` state with
  `coupled_scale = 0.000228433114287`,
  `lever_rule_scale = 0.00106079643014`, and `phase_anchor_scale = 1`,
  reducing the scaled merit from `5297.81255647` to `1.02223926378` while
  keeping `phi = 0.65`. Iterating the scaled phase-anchored combined root for
  two steps gives scaled history `5297.81255647 -> 1.02223926378 -> 1`, but the
  raw residual stays at `0.00108438776176`, the lever residual stays at
  `0.00108438776176`, the coupled residual stays at `0.000228433114287`, and
  the activity remains `3.66114358739`. This makes the remaining gap sharper:
  the next root must use a fixed reference scale across iterations or require
  acceptable movement in all three block ratios, not just re-accept the
  phase-anchor state under a locally rescaled merit. A fixed-reference
  diagnostic now keeps
  `coupled_scale = 0.000228433114287`,
  `lever_rule_scale = 0.00106079643014`, and `phase_anchor_scale = 1` from the
  first residual. It reports only
  `5297.81255647 -> 1.02223926378` with `iteration_count = 1`; the previous
  final value `1` was a local rescaling artifact, not a physical improvement.
  The fixed-scale candidate diagnostic then shows why a raw damped
  Gauss-Newton step is not enough: among seven in-interval damped candidates,
  the best one has damping `0.0009765625`, lowers the lever residual to
  `0.00106070326837` and the coupled residual to `0.000228247775411`, but its
  fixed-scale merit is still `5292.63932718` because it barely repairs the
  boundary phase-anchor block. The current line-search outcome is
  `zero_damping_anchor_preferred_to_damped_candidates`. The next missing piece
  is therefore a staged or constrained fixed-scale corrector: restore the
  interior phase fraction first, then restart the Gauss-Newton correction from
  that state while requiring non-worsening lever-rule and coupled blocks. The
  staged diagnostic now forbids a zero-damping restart and accepts the first
  best positive-damping candidate satisfying the non-worsening rule. It records
  `staged_scaled_residual_history = 5297.81255647 -> 1.02223926378 -> 0.999017839887`
  with restart damping `0.001953125`; the lever residual improves from the
  anchor value `0.00108438776176` to `0.00108332271935`, and the coupled
  residual improves from `0.000228433114287` to `0.000227989382729`. This is
  the first real post-anchor movement of the combined parent/activity/phase
  root. A second restart attempt is now tested explicitly:
  `interior_restart_iteration_count = 2`,
  `restart_line_search_outcome_history =
  positive_candidate_satisfies_physical_nonworsening,
  no_positive_restart_candidate_in_interval`, and
  `restart_positive_candidate_count_history = 8, 0`. The new interval audit
  shows the direction of the stall:
  `restart_interval_stall_side_history =
  below_activity_interval, below_activity_interval`,
  `restart_out_of_interval_candidate_count_history = 9, 17`,
  `restart_below_interval_candidate_count_history = 9, 17`,
  `restart_above_interval_candidate_count_history = 0, 0`, and the nearest
  second-attempt rejected candidate is only `0.00413066941108` in
  log-activity below the lower boundary. Thus the current bottleneck is no
  longer just zero damping; after one physical move, the selected activity
  interval excludes every further positive-damping continuation candidate on
  its lower side. The binodal is still not closed. The next corrector must
  either switch to the lower adjacent activity interval, enlarge the activity
  interval, or introduce a lower-boundary trust-region step while keeping the
  lever-rule and coupled blocks non-worsening. A first relaxed-boundary replay
  now confirms that this is a continuation-boundary obstruction rather than a
  physical descent obstruction: with `activity_interval_relaxation = 0.005`,
  the second restart admits one lower-side candidate and accepts damping
  `1.52587890625e-05`. The relaxed histories are
  `5297.81255647 -> 1.02223926378 -> 0.999017839887 -> 0.999992189658`
  for local scaled merit,
  `0.00106079643014 -> 0.00108438776176 -> 0.00108332271935 -> 0.00108331425823`
  for the lever-rule residual, and
  `0.000228433114287 -> 0.000228433114287 -> 0.000227989382729 -> 0.000227985891378`
  for the coupled residual. The local scaled merit is not globally monotone
  because the second restart rescales the blocks, but both physical residual
  blocks continue to decrease. The next solver target is therefore a principled
  lower-adjacent-interval or boundary trust-region continuation, not another
  blind in-interval Gauss-Newton retry. This has now been promoted from a
  manually chosen relaxation to an automatic diagnostic policy:
  `activity_interval_relaxation_policy = nearest_boundary_gap`,
  `max_activity_interval_relaxation = 0.005`, and
  `activity_interval_relaxation_used_history = 0, 0.00413066941108`.
  The automatic policy reproduces the relaxed final residuals exactly:
  `auto_final_lever_rule_residual = 0.00108331425823` and
  `auto_final_coupled_residual = 0.000227985891378`. It now also records
  `auto_restart_adjacent_interval_index_history = -1, 1` and
  `auto_restart_candidate_in_adjacent_interval_history = False, True`, proving
  that the accepted relaxed second-step candidate lies in the lower adjacent
  tangent interval `1` rather than being merely an arbitrary out-of-interval
  point. A stricter replay now re-evaluates the same state with the update
  built from interval `1`: the lever-rule residual remains
  `0.00108331425823`, but the adjacent-interval coupled residual jumps to
  `0.361984801245`, giving
  `auto_restart_adjacent_interval_residual_delta_history = nan,
  0.361756815354`. An actual interval-`1` scaled corrective step has now also
  been tested from that inherited state; it runs but accepts zero damping:
  `auto_restart_adjacent_interval_corrected_damping_history = nan, 0` and
  `auto_restart_adjacent_interval_corrected_coupled_residual_history = nan,
  0.361984801245`. Thus the candidate cannot simply be re-labeled or locally
  corrected as an interval-`1` solution. The lower-adjacent native-seed test
  has now been run: rebuilding the target-activity predictor-corrected state
  from interval `1` itself gives
  `auto_restart_adjacent_interval_seeded_lever_rule_residual_history = nan,
  0.000716374026601`,
  `auto_restart_adjacent_interval_seeded_coupled_residual_history = nan,
  1.08810627353e-06`, and
  `auto_restart_adjacent_interval_seeded_damping_history = nan, 0`. This
  strongly narrows the failure: the lower-adjacent route is viable for the
  coupled cloud-shadow/modal block, while the inherited interval-`2` state is
  the wrong seed. The interval-native seed has now been promoted into the
  accepted continuation state when it improves both physical residual blocks:
  `auto_restart_adjacent_interval_seeded_promoted_history = False, True`,
  `auto_final_lever_rule_residual = 0.000716374026601`, and
  `auto_final_coupled_residual = 1.08810627353e-06`. This replaces the prior
  automatic relaxed final residuals, `0.00108331425823` and
  `0.000227985891378`, with a lower-adjacent branch that has near-closed
  coupled cloud-shadow/modal equations. A phase-only lever-rule minimizer has
  also been applied to this promoted branch. It keeps the phase-state fixed and
  optimizes only the parent phase fraction:
  `auto_restart_adjacent_interval_phase_optimized_fraction_history = nan,
  0.999999999999`,
  `auto_restart_adjacent_interval_phase_optimized_lever_rule_residual_history =
  nan, 0.000713731586536`, and
  `auto_restart_adjacent_interval_phase_optimized_coupled_residual_history =
  nan, 1.08810627353e-06`. The optimum is essentially the shadow-phase
  endpoint and only marginally improves the lever-rule block, so the remaining
  mismatch is not a free phase-fraction problem. A three-point local activity
  probe on the same lower-adjacent branch also fails to improve it:
  `auto_restart_adjacent_interval_activity_probe_count_history = 0, 3`,
  `auto_restart_adjacent_interval_activity_probe_best_activity_history = nan,
  1.95857739115`,
  `auto_restart_adjacent_interval_activity_probe_best_lever_rule_residual_history =
  nan, 0.000713731586536`, and
  `auto_restart_adjacent_interval_activity_probe_best_coupled_residual_history =
  nan, 1.08810627353e-06`. The best local activity probe is the already
  promoted point. The next step is now to move the parent/activity
  continuation more globally, or re-target the parent on the lower-adjacent
  branch, while preserving the `1e-06` coupled closure. A broader five-point
  activity scan across the whole lower-adjacent interval now gives
  `auto_restart_adjacent_interval_activity_scan_count_history = 0, 5`,
  `auto_restart_adjacent_interval_activity_scan_best_activity_history = nan,
  1.29330070365`,
  `auto_restart_adjacent_interval_activity_scan_best_lever_rule_residual_history =
  nan, 0.000713718848032`,
  `auto_restart_adjacent_interval_activity_scan_best_coupled_residual_history =
  nan, 1.94128271147e-06`, and
  `auto_restart_adjacent_interval_activity_scan_best_phase_fraction_history =
  nan, 0.999999999999`. This only microscopically improves the lever-rule
  residual and slightly worsens the coupled residual, again at the endpoint
  phase fraction. The residual mismatch is therefore not an interval-wide
  scalar activity problem; the remaining route is a lower-adjacent parent
  retargeting or parent-family continuation. The first retarget projection
  now quantifies that route:
  `auto_restart_adjacent_interval_parent_retarget_best_activity_history = nan,
  1.29330070365`,
  `auto_restart_adjacent_interval_parent_retarget_phase_fraction_history = nan,
  0.999999999999`,
  `auto_restart_adjacent_interval_parent_retarget_required_shift_history =
  nan, 0.000713718848032`,
  `auto_restart_adjacent_interval_parent_retargeted_lever_rule_residual_history =
  nan, 0`, and
  `auto_restart_adjacent_interval_parent_retarget_coupled_residual_history =
  nan, 1.94128271147e-06`. In other words, the lower-adjacent branch can close
  the lever rule only by moving the external parent by about `7.14e-04` in
  maximum normalized length-fraction norm; the next continuation should try to
  solve this parent shift back to the original parent while keeping coupled
  closure at the `1e-06` scale. The fixed-state parent homotopy endpoint check
  makes the next target explicit:
  `auto_restart_adjacent_interval_parent_homotopy_count_history = 0, 5`,
  `auto_restart_adjacent_interval_parent_homotopy_retarget_lever_rule_residual_history =
  nan, 0`,
  `auto_restart_adjacent_interval_parent_homotopy_original_lever_rule_residual_history =
  nan, 0.000713718848032`, and
  `auto_restart_adjacent_interval_parent_homotopy_max_coupled_residual_history =
  nan, 1.94128271147e-06`. Since the fixed phase state simply carries the
  lever residual back from zero to the original-parent mismatch, the next
  nontrivial root must add a parent-homotopy parameter and solve activity,
  phase fraction, and phase-state variables along that path. A first replay of
  the existing scaled combined corrector along the same five parent-homotopy
  points reaches the original-parent endpoint but does not improve it:
  `auto_restart_adjacent_interval_parent_homotopy_continuation_count_history =
  0, 5`,
  `auto_restart_adjacent_interval_parent_homotopy_continuation_max_parameter_history =
  nan, 1`,
  `auto_restart_adjacent_interval_parent_homotopy_continuation_original_lever_rule_residual_history =
  nan, 0.000713718848032`, and
  `auto_restart_adjacent_interval_parent_homotopy_continuation_original_coupled_residual_history =
  nan, 1.94128271147e-06`. Thus the existing single-step corrector is only a
  replay at this seed. Reusing predictor state along the same homotopy path
  also leaves the original-parent endpoint unchanged:
  `auto_restart_adjacent_interval_parent_homotopy_reuse_count_history = 0, 5`,
  `auto_restart_adjacent_interval_parent_homotopy_reuse_max_parameter_history =
  nan, 1`,
  `auto_restart_adjacent_interval_parent_homotopy_reuse_original_lever_rule_residual_history =
  nan, 0.000713718848032`, and
  `auto_restart_adjacent_interval_parent_homotopy_reuse_original_coupled_residual_history =
  nan, 1.94128271147e-06`. The next solver task is therefore a
  parent-homotopy sensitivity/Jacobian-rank diagnostic, not another replay of
  the same corrector. That diagnostic now shows the lever block is linearly
  reachable:
  `auto_restart_adjacent_interval_parent_homotopy_parent_derivative_norm_history =
  nan, 0.000713718848032`,
  `auto_restart_adjacent_interval_parent_homotopy_lever_jacobian_rank_history =
  0, 9`,
  `auto_restart_adjacent_interval_parent_homotopy_lever_jacobian_column_norm_history =
  nan, 0.114407750212`, and
  `auto_restart_adjacent_interval_parent_homotopy_projected_residual_history =
  nan, 1.95156391047e-18`. Thus the obstruction is not a missing lever-rule
  direction; it is the coupled cloud-shadow/modal block, phase anchor, or
  block-scaled merit/line-search rejecting the lever-nullifying direction. The
  next Ch.5 solver should be a constrained or block-eliminated predictor that
  cancels the lever residual first and then projects back to the coupled
  manifold.
