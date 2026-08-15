# Chapter 5 Parent-Binodal Fractionation Ledger

## Question

The affine-reservoir branch closes the full length-resolved binodal residual,
but P2 also requires the actual coexisting length distributions. This note
extracts the normalized isotropic and nematic aggregate-length probabilities
and checks whether longer aggregates are enriched in the nematic phase.

Use:

```text
p_I(l) = rho_l^I / sum_l rho_l^I
p_N(l) = rho_l^N / sum_l rho_l^N
E(l)   = p_N(l) / p_I(l)
```

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_parent_binodal_fractionation_ledger.py
```

## Output

```text
chapter5_parent_binodal_fractionation_ledger
min_fractionation_ratio=1.00270600864
max_fractionation_ratio=1.00899470273
fractionation_monotone_increasing=True
all_long_aggregate_enrichment_monotone=True
max_corrected_binodal_residual=2.06640260458e-14

d_rho          mean_I          mean_N          fractionation_ratio  enrichment_l1   enrichment_lmax  log_enrichment_slope
4.56936668591  1.06776816488   1.07065755476   1.00270600864       0.997448971195  3.80497587455    0.125790303782
4.95014724307  1.05398919744   1.05927781101   1.00501771136       0.995205862012  10.8227491912    0.224369079497
5.33092780022  1.04274543436   1.05027238381   1.00721839597       0.993042390451  33.004567879     0.328441760306
5.71170835738  1.03361902833   1.04291612423   1.00899470273       0.991278700771  105.178824534    0.435683669617
```

For the first and last branch points:

```text
length  enrichment_first_point  enrichment_last_point
1       0.997448971195          0.991278700771
2       1.03280480655           1.2426773027
3       1.10193718601           1.72920794592
4       1.204418369             2.5470619865
5       1.34183779894           3.8787437642
6       1.51758775816           6.03363345346
7       1.73680716508           9.52408853101
8       2.00645173275           15.1949769671
9       2.33547366588           24.4399663348
10      2.73510498677           39.5614256555
11      3.21924704429           64.3693393329
12      3.80497587455           105.178824534
```

## Interpretation

On this corrected branch:

- `<l>_N / <l>_I` increases monotonically from `1.0027` to `1.0090`;
- the shortest aggregate is depleted in the nematic phase, `E(1) < 1`;
- the longest aggregate is enriched, `E(12) > 1`;
- `E(l)` is strictly increasing with length at every tested branch point.

This is now a length-distribution statement, not only a mean-length statement.

## Consequence

The current Chapter 5 P2 status is:

```text
affine reservoir corrected residual
  -> full length-resolved mu_l and pressure closure
  -> explicit p_I(l), p_N(l)
  -> monotone nematic enrichment of longer aggregates.
```

This still is not a predictive binodal curve because `a_N`, `k_N`, and
`omega_N` are calibrated rather than derived. But the length-fractionation
ledger now gives a concrete target for the next physical reservoir model:
it must preserve the monotone enrichment pattern while predicting the
reservoir controls.
