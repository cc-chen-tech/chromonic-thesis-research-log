# Chapter 5 infinite-length finite-amplitude common-tangent reduction

## Question closed in this record

The isotropic spinodal is an exact local-instability condition, but it is not
the first-order coexistence condition.  This record gives an exact implicit
reduction of the finite-angular-mode, infinite-aggregate-length binodal.  It
does not claim an elementary closed-form formula for the two coexistence
densities.

## Variables and exact length closure

Fix an even Legendre basis through degree `L`.  Aggregate length is still
summed over every integer `n>=1` by the spectral geometric resolvent.  Write

```text
w=(w2,ws),  ws=(w4,w6,...,wL),
lambda=lambda_eff,
rho=total molecular density.
```

For a prescribed `rho` and `w2`, define the stable constraint map

```text
Gs(rho,w2,ws,lambda)
  =(R4,R6,...,RL,Rmass).
```

Here `R2,...,RL` are the exact-in-length field residuals and `Rmass` is the
relative molecular-mass residual.  If the spectral tail is normalizable and
the Jacobian `D_(ws,lambda) Gs` is invertible, the implicit-function theorem
gives locally unique smooth functions

```text
ws=ws(rho,w2),  lambda=lambda(rho,w2).
```

This is the precise nondegeneracy condition behind eliminating the mass
constraint and the higher, stable angular modes.

## Reduced free energy

Let `f_k` be the total segment ODF coefficients, `kappa_k` the Onsager
eigenvalues, and `S=f_2/sqrt(5)`.  The anisotropic interaction ledger is

```text
Vani=d rho^2 sum_(k>=2) kappa_k f_k^2 -(U/2)rho^2 S^2.
```

The phase evaluator stores the field-on-shell expression `Fphase`.  Away from
the leading field equation its correct variational continuation is

```text
Fbar(rho,w2)
 =Fphase + 2 Vani - rho sum_(k>=2) w_k f_k,          (1)
```

evaluated at `ws(rho,w2),lambda(rho,w2)`.  The last two terms are the Legendre
correction.  They vanish together at a complete field root because

```text
w_k=2 d rho kappa_k f_k,                  k>=4,
w_2=2 d rho kappa_2 f_2-U rho f_2/5.
```

Differentiating (1), using mass closure and `R_k=0` for every stable mode,
leaves

```text
d Fbar/d w2 = -rho (d f2/d w2)|constrained R2.       (2)
```

Thus, whenever the constrained response `(d f2/d w2)|constrained` is nonzero,

```text
partial_(w2) Fbar=0  if and only if  R2=0.           (3)
```

Equation (3) is the finite-amplitude statement missing from a spinodal-only
analysis.  It applies to the full nonlinear ordered root, not just a small
`P2` perturbation.

## Exact implicit binodal theorem

At a stationary phase, the density derivative and pressure obey

```text
mu=partial_rho Fbar=-lambda_phys,
Pi=rho mu-Fbar.
```

Let `F_I(rho_I)` be the analytic isotropic free energy and let
`Fbar_N(rho_N,w_N)` be (1).  Under the tail-normalizability and local
nondegeneracy conditions above, a finite-amplitude isotropic-nematic binodal
is exactly a root of

```text
partial_w Fbar_N(rho_N,w_N)=0,
mu_I(rho_I)=mu_N(rho_N,w_N),
Pi_I(rho_I)=Pi_N(rho_N,w_N).                         (4)
```

Equivalently, the same tangent of slope `mu` touches `F_I` and the stationary
nematic sheet.  Equations (2)-(4) prove equivalence with the existing complete
nonlinear residual system

```text
R2=R4=...=RL=Rmass=0,
lambda_phys,I=lambda_phys,N,
Pi_I=Pi_N.
```

This is an exact implicit theorem at fixed angular basis and with no aggregate
length cutoff.  It is not a proof that (4) has a root for arbitrary parameters,
that the root is globally unique, or that `rho_I,rho_N` can be expressed with
elementary functions.

## Reproduction

Run

```bash
PYTHONWARNINGS=error PYTHONPATH=src:. python3 \
  scripts/check_chapter5_wlc_infinite_common_tangent.py
```

The checker independently reevaluates the constrained nematic state at the
`beta=1,J=0,d=1,U=0,l_p=10` coexistence endpoint.  It requires closure of the
stable residuals, a positive minimum stable-Jacobian singular value, a bounded
condition number, nonzero constrained `P2` response, the leading field
residual, multiplier equality, pressure equality, the dependent common-tangent
identity, normalizable tails, and a centered finite-difference check that
`Fbar` is stationary.  At the checked endpoint the stable-Jacobian minimum
singular value is `0.50214`, its condition number is `16.4621`, and the
constrained `P2` mode response is `-1.10558`.

The high-persistence continuation uses an explicit seed provenance rather than
silently identifying the seed with the first requested endpoint.  The seed is
the finite-length (`1 <= n <= 40`), degree-18 coexistence solve at `l_p=10`;
its two phase densities, nematic field coefficients, and effective multiplier
are passed together with `initial_persistence_length=10`.  The continuation
trace records both that persistence length and the seed maximum degree before
any logarithmic-persistence subdivision or even-mode prolongation.

## Claim boundary

Established here:

- exact aggregate-length removal in the constrained finite-amplitude problem;
- local elimination of mass and stable angular modes under an explicit
  invertibility condition;
- equivalence of reduced-free-energy stationarity and the complete field root;
- equivalence of multiplier/pressure equality and the common-tangent
  construction;
- a reproducible finite-amplitude check at the baseline coexistence endpoint.

Not established here:

- an elementary closed-form binodal density formula;
- existence or uniqueness for all persistence lengths and parameters;
- exclusion of disconnected ordered branches;
- a continuum angular theorem or a global material phase diagram.
