"""Model-independent EDP enumeration for specular reflectivity (the grid route).

Takes ONE reflectivity curve and returns the electron-density profiles (EDPs) on a
resolution-limited grid that are consistent with it, each one a curvature-certified
local minimum of a smooth Parratt objective. No box count is assumed.

How it works (``handoff/37-model-independent-edp.md`` has the argument and the
measured numbers):

1. Kinematic R/R_F on a K-cell grid of spacing dz is LINEAR in the autocorrelation
   ``a`` of the step vector, so at fixed (K, sigma, qoff) the data fix ``a`` by a
   positivity-constrained weighted least squares -- a convex problem, no search.
2. ``a`` is spectral-factored (exact zero-flip enumeration, the vendored
   ``spectral_members``): every member has the same kinematic |F|^2.
3. Each physical member is polished on the smooth Parratt objective and certified
   with the FULL finite-difference Hessian (MIN / MIN-BOUND / SADDLE / DEGENERATE).
4. Optionally a seeded Sobol multistart AUDITS the deterministic set for completeness.

Layout
------
``parratt``   numba Parratt (identical recursion to ``Functions/XRR/XLayers``), Fresnel.
``grid``      the fixed lattice, smooth fixed slicing, kinematic a-fit, Patterson span.
``family``    factorisation, physical filter, translation-aware identity.
``certify``   the profiled objective, polish, full-Hessian certification, saddle descent,
              Hessian bands.
``audit``     the Sobol completeness audit.
``data``      dataset preparation from a host ``Fit`` (window, mask, raw R -> R/R_F).
``scan``      the orchestration: :func:`scan.run_scan` returns a :class:`results.ScanResult`.
``results``   result records, ``.edpscan`` save/load, text export.
``adapters``  model EDP evaluation for XModFit functions (smooth where possible).
``edpfit``    z-space fit of a model's EDP to an enumerated EDP; layer-count proposal.
``hetero``    lateral-regime analysis (coherent / incoherent mixtures, subtraction).

Nothing here imports Qt at module level; the dialog lives in
``Tools/ModelIndependent/EDPEnumerator.py``.
"""
__all__ = ['parratt', 'grid', 'family', 'certify', 'audit', 'data', 'scan', 'results',
           'adapters', 'edpfit', 'hetero']
