# Chapter 5 `l_p=10` continuum-root evidence bundle

This directory is an immutable replay bundle for the local, axisymmetric
continuous-angle isotropic/nematic common-tangent certificate at the baseline
parameter `l_p=10`.

`manifest.json` binds every artifact by SHA-256, byte size, producer commit,
source/evaluator signature where applicable, and the pinned generation runtime:

```text
Python       3.9.6
NumPy        2.0.2
python-flint 0.6.0
```

Scientific checkers read these tracked files without modifying them.  The
resumable production runners continue to write user-selected paths or their
untracked `.chapter5-checkpoints` defaults; they must not append to this bundle.

The bundle certifies only the declared `l_p=10` local continuum common-tangent
root and its finite neighborhood.  It does **not** certify a nonzero
persistence-length interval, a continuum branch tube, global uniqueness, or
continuum/full-sphere coercivity.
