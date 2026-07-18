# Chapter 5/6 stable Onsager spectrum design

## Objective

Repair the common Onsager Legendre spectrum before promoting the Chapter 6
shifted-occupation calculation to a continuum theorem.  The canonical
`onsager_legendre_eigenvalue` must remain accurate at every degree used by
the WLC source, transfer, and analytic-tail calculations.  All authoritative
L20/L40/L60 roots and contraction rows must then be regenerated.

This is a proof prerequisite.  It does not add a physical mechanism or change
the model.

## Root cause

The current implementation converts `P_l` from the Legendre basis to the
monomial basis and contracts its large alternating coefficients with exact
moments.  This is accurate at low degree but catastrophically ill-conditioned
at high degree.

Direct comparison with the already derived closed form gives:

| degree | current value | exact closed form |
|---:|---:|---:|
| 30 | `-3.5278383e-5` | `-3.5325951e-5` |
| 40 | `+6.4492226e-5` | `-1.5072941e-5` |
| 60 | `+9.8290625e2` | `-4.5184148e-6` |
| 80 | `-4.8289333e10` | `-1.9175858e-6` |

This explains why the old finite source-lift diagnostic produced residuals of
order `10^6` to `10^14` above lift degree 80 while the transfer occupation
itself remained stable.  The residual multiplies roundoff-sized high ODF modes
by the corrupted kernel eigenvalues.

The L40/L60 roots therefore cannot be treated as roots of the intended
projected Onsager equation until they are regenerated with the stable
spectrum.

## Alternatives

### A. Patch only the source-lift diagnostic

Use the Chapter 6 closed form only when evaluating lifted residuals.  This
would remove the visible explosion but leave `even_legendre_wlc_basis`,
full-sphere WLC bases, bifurcation code, and every future high-degree caller on
the unstable public function.  Rejected because it hides rather than removes
the common numerical defect.

### B. Import the Chapter 6 theorem helper into Chapter 5

Replace selected Chapter 5 calls with
`chapter6_onsager_even_eigenvalue_closed_form`.  This duplicates the
spectrum authority and creates the wrong dependency direction: the Chapter 6
theorem module already depends on the spherical WLC implementation.  Rejected.

### C. Make the stable formula canonical in `odf.py`

Implement the exact even-degree formula in the public ODF primitive and make
the Chapter 6 helper delegate to it after retaining its stricter positive-even
validation.  Selected because every existing caller receives the same stable
normalization without a circular dependency.

## Stable spectrum

The half-range apolar spectrum is

```text
kappa_0 = pi/4,
kappa_(2n+1) = 0,

kappa_(2n)
 = - pi (2n)! (2n-2)!
     / [2^(4n+1) (n!)^2 (n-1)! (n+1)!],   n >= 1.   (1)
```

The implementation evaluates the magnitude in log-gamma form:

```text
log(-kappa_(2n))
 = log(pi) + lgamma(2n+1) + lgamma(2n-1)
   - (4n+1) log(2)
   - 2 lgamma(n+1) - lgamma(n) - lgamma(n+2).        (2)
```

This avoids monomial coefficients entirely.  It also preserves the exact
recurrence

```text
kappa_(2n) / kappa_(2n-2)
 = (2n-3)(2n-1) / [4n(n+1)],   n >= 2.              (3)
```

and the asymptotic `-l^3 kappa_l -> 1`.

## Rebaseline requirements

After the primitive is fixed:

1. regenerate the fixed-density ordered source through
   `12,16,20,24,32,40,48,60`;
2. require every even eigenvalue through degree 120 to be negative and to
   match (1);
3. repeat source lifts above L60 and require the high residual norm to decay,
   not explode;
4. rerun the shifted-occupation checker at L20/L40/L60;
5. record corrected source coefficients, occupation caps, contraction ratios,
   and conditional radii;
6. explicitly state whether the previous L20-open/L40-L60-contractive crossing
   survives.

The checker must fail closed if it observes a positive high-degree eigenvalue,
formula disagreement, a growing source-lift residual, a nonconverged root, or
an unjustified continuum claim.

## Software boundaries

Modify:

- `src/chromonic/odf.py`: canonical stable spectrum.
- `src/chromonic/chapter6_terminal_theorem.py`: delegate the Chapter 6
  positive-even helper to the canonical primitive.

Add:

- `scripts/check_chapter6_wlc_spectrum_rebaseline.py`: authoritative spectrum,
  root, lift, and shifted-occupation gates.
- `tests/test_chapter6_wlc_spectrum_rebaseline.py`: formula, failure injection,
  and production smoke tests.
- `research_log/2026-07-18-chapter5-6-stable-onsager-spectrum.md`: corrected
  evidence and claim ledger.

Existing low-degree public behavior and validation remain unchanged.

## Claim boundary

This package may establish that the finite projected Chapter 5/6 source and
shifted-occupation calculations use the correct Onsager spectrum and that
their production crossing survives or fails after correction.

It must not set any of:

```text
low_projection_certified
reference_transfer_enclosed
source_specific_p2_certified
continuum_source_enclosed
continuum_coercivity
```

Those require the subsequent continuum transfer-tail and low-source
Newton-Kantorovich package.
