"""
validate_xlayers_coverage.py -- the XLayers_Coverage model (Functions/XRR/XLayers_Coverage.py).

    python validate_xlayers_coverage.py

XLayers_Coverage is XLayers plus an incoherent bare phase,
    R = yscale * [ c * R_covered + (1 - c) * R_bare ] + bkg,
where the bare phase fills layers 1..bare_layers with the top medium. Checked against plain XLayers:
  C1  coverage = 1 and bare_layers = 0 both reduce exactly to XLayers
  C2  0 < c < 1 equals the mixture built from two XLayers evaluations (rrf False and True)
  C3  the bare phase never replaces the substrate (bare_layers larger than the stack is clipped)
  C4  coverage reaches the model through the scalar path the joint engine pushes (push_params)
  C5  .par / .jpar round trip (joint_fit_io dump_model -> build_model) keeps coverage, bare_layers
      and the curve
  C6  the model's own parameters are not changed by an evaluation (no state left behind)
"""
import os
import sys
import copy
import types

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
if 'xraydb' not in sys.modules:
    _xr = types.ModuleType('xraydb')
    _xr.XrayDB = object
    _xr.__path__ = []
    sys.modules['xraydb'] = _xr

import numpy as np
from tests.harness import check, finish

from Functions.XRR.XLayers import XLayers
from Functions.XRR.XLayers_Coverage import XLayers_Coverage

Q = np.linspace(0.02, 0.5, 120)
MPAR = {'Model': {'Layers': ['water', 'HGo', 'tail', 'HGi', 'subw', 'oxide', 'Si'],
                  'd': [0.0, 6.0, 22.0, 7.0, 5.0, 14.0, 1.0],
                  'rho': [0.334, 0.48, 0.25, 0.48, 0.334, 0.66, 0.70],
                  'mu': [0.0] * 7,
                  'sig': [0.0, 4.0, 4.0, 4.0, 4.0, 4.0, 5.0]}}
KW = dict(E=15.126, dz=0.5, fix_sig=False, qoff=0.0, yscale=0.97, bkg=2e-9)


def plain(mpar, rrf):
    f = XLayers(x=Q, mpar=copy.deepcopy(mpar), rrf=rrf, **KW)
    return np.asarray(f.y(), float)


def bare_mpar(n):
    m = copy.deepcopy(MPAR)
    for i in range(1, n + 1):
        m['Model']['rho'][i] = m['Model']['rho'][0]
        m['Model']['mu'][i] = m['Model']['mu'][0]
    return m


def cov(c, n, rrf=False):
    return XLayers_Coverage(x=Q, mpar=copy.deepcopy(MPAR), rrf=rrf, coverage=c, bare_layers=n, **KW)


def rel(a, b):
    return float(np.max(np.abs(a - b) / np.abs(b)))


def main():
    for rrf in (False, True):
        r_plain = plain(MPAR, rrf)
        check('C1 coverage=1 equals XLayers (rrf=%s)' % rrf,
              rel(np.asarray(cov(1.0, 4, rrf).y(), float), r_plain) == 0.0)
        check('C1 bare_layers=0 equals XLayers at c=0.6 (rrf=%s)' % rrf,
              rel(np.asarray(cov(0.6, 0, rrf).y(), float), r_plain) == 0.0)
        for c in (0.0, 0.37, 0.9):
            # the bare-phase curve, from plain XLayers with the lipid slabs filled with water
            rb = plain(bare_mpar(4), rrf)
            want = c * r_plain + (1 - c) * rb          # yscale, bkg already inside both
            got = np.asarray(cov(c, 4, rrf).y(), float)
            check('C2 c=%.2f equals the two-XLayers mixture (rrf=%s)' % (c, rrf),
                  rel(got, want) < 1e-12, rel(got, want))

    # C3: asking for more bare layers than exist stops above the substrate
    got = np.asarray(cov(0.5, 99, False).y(), float)
    want = 0.5 * plain(MPAR, False) + 0.5 * plain(bare_mpar(len(MPAR['Model']['d']) - 2), False)
    check('C3 bare_layers beyond the stack keeps the substrate', rel(got, want) < 1e-12, rel(got, want))

    # C4: the joint engine writes func.__dict__[key] and func.params[key]; the model must follow
    f = cov(1.0, 4, False)
    r1 = np.asarray(f.y(), float)
    f.__dict__['coverage'] = 0.5
    f.params['coverage'].value = 0.5
    f.__fit__ = True
    r_half = np.asarray(f.y(), float)
    f.__fit__ = False
    check('C4 a pushed coverage changes the curve', rel(r_half, r1) > 1e-3)
    check('C4 pushed coverage matches a model built at that coverage',
          rel(r_half, np.asarray(cov(0.5, 4, False).y(), float)) < 1e-12)
    check('C4 coverage is a bounded fit parameter',
          f.params['coverage'].min == 0 and f.params['coverage'].max == 1)

    # C5: round trip through the .par/.jpar section writer and the model builder
    import joint_fit_io as jio
    f = cov(0.73, 4, False)
    f.params['coverage'].set(vary=True)
    fixed, sfit, mfit = jio.dump_model(f)
    check('C5 bare_layers is written as a fixed parameter',
          any(l.split('\t')[0] == 'bare_layers' for l in fixed), fixed)
    check('C5 coverage is written as a fit parameter',
          any(l.split('\t')[0] == 'coverage' for l in sfit), sfit)
    g = jio.build_model({'func': 'XLayers_Coverage', 'category': 'XRR', 'fixed': fixed,
                         'sfit': sfit, 'mfit': mfit, 'xrange': 'np.linspace(0.02,0.5,120)'})
    check('C5 rebuilt model is XLayers_Coverage', type(g).__name__ == 'XLayers_Coverage')
    check('C5 coverage / bare_layers / vary survive',
          abs(g.coverage - 0.73) < 1e-15 and int(g.bare_layers) == 4 and g.params['coverage'].vary,
          (g.coverage, g.bare_layers, g.params['coverage'].vary))
    g.x = Q
    check('C5 rebuilt curve identical', rel(np.asarray(g.y(), float), np.asarray(f.y(), float)) < 1e-14)
    check('C5 category lookup finds the model', jio.category_of_func('XLayers_Coverage') == 'XRR')

    # C6: evaluation leaves the layer table alone
    f = cov(0.4, 4, False)
    before = {k: p.value for k, p in f.params.items()}
    f.y()
    check('C6 parameters unchanged by y()', before == {k: p.value for k, p in f.params.items()})
    check('C6 __mpar__ unchanged by y()', f.__mpar__ == MPAR)
    finish()


if __name__ == '__main__':
    main()
