Finite-cover production replay and provenance hardening are now pushed through
`b2f30c1`.

Key production results:

- C2 P2468 cover: 478/478 retained, 0 failed,
  `3.70747584505843 < 4440.11965684677`;
- C3 P2468 cover: 478/478 retained, 0 failed,
  `160.000417982774 < 10910.7345998844`;
- C4 P2468 cover: 478/478 retained, 0 failed,
  `206.730017626985 < 43782.2095960076`;
- projected P122+ C4 tail:
  `3082.84275716128 < 43782.2095960076`.

Two independent review rounds found and then verified fixes for:

1. substituted/duplicate depth-5 artifacts and stale checkpoint reuse;
2. missing source/hull/config binding in checkpoint fingerprints;
3. non-outward binary64 accumulation in the exterior source comparison;
4. display-precision collisions in Arb matrix fingerprints;
5. missing explicit `full_p16_plus_multihigh_sector_enclosed=0`.

The final implementation hashes exact Arb midpoint/radius `man_exp()` data,
evaluates the complete exterior expression in Arb, and requires schema-v2
task/config matches on replay. Final independent review: Ready, with no
remaining Critical, Important, or Minor findings.

Validation:

- `2199 passed, 1 skipped` under `PYTHONWARNINGS=error`;
- Chapter 5 suite: `1001 passed`;
- affected suite: `115 passed`;
- deterministic Chapter 5 paper build: passed.

Claim boundary remains explicit:
`full_p16_plus_multihigh_sector_enclosed=0`,
`full_fixed_mass_multiplier_matched=0`,
`continuum_source_enclosed=0`, and `continuum_coercivity=0`.
