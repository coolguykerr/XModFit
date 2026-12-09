"""
make_ws6_serial_ref.py -- freeze the covariance least-squares results of the joint
engine BEFORE WS6 (spec 34 section 5.2: the serial residual must not change when it
starts going through covariance_core.FrozenGaussian).

Fixture: validate_joint_stats.make_jf(2) with a covariance carrying one private
multiplicative 'stitch' term and one shared multiplicative 'beam' term. Fitted with
least_squares in 'model' and 'data' covariance modes, at Linear and Log. Written to
tests/fixtures/ws6_serial_ref.json; validate_ws6_sampling.py (L6) compares exactly.

Regenerate only deliberately (it was run at commit 56e0283, before Task 2):

    QT_QPA_PLATFORM=offscreen python tests/fixtures/make_ws6_serial_ref.py
"""
import json
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

OUT = os.path.join(ROOT, 'tests', 'fixtures', 'ws6_serial_ref.json')
CONFIGS = [(m, s) for m in ('model', 'data') for s in ('Linear', 'Log')]


def both_cov(y, k):
    import numpy as np
    import covariance_core as cc
    from validate_joint_stats import X, E, _onehot
    return cc.DatasetCovariance(
        X, E * np.ones_like(X),
        [cc.CovTerm('stitch', 'multiplicative', np.diag([0, 4e-4]),
                    weights=_onehot(X > 1.0), scope='dataset'),
         cc.CovTerm('beam', 'multiplicative', np.array([[9e-4]]),
                    weights=np.ones((len(X), 1)), labels=['beam'], scope='shared')], y)


def run_config(mode, scale):
    from validate_joint_stats import make_jf, X
    jf = make_jf(2, cov=both_cov)
    jf.covariance_mode = mode
    jf.perform_fit(X[0], X[-1], fit_scale=scale, fit_method='least_squares')
    r = jf.result
    return {'chisqr': float(r.chisqr),
            'params': {k: [float(p.value), None if p.stderr is None else float(p.stderr)]
                       for k, p in r.params.items()}}


def main():
    ref = {'%s/%s' % c: run_config(*c) for c in CONFIGS}
    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(ref, fh, indent=1, sort_keys=True)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
