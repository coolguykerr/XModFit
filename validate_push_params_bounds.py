"""
validate_push_params_bounds.py -- a master bound widened after build_master_params must reach the model.

JointFit.push_params writes each master value into the endpoint's own lmfit Parameter, and lmfit's value
setter clips to that Parameter's min/max. build_master_params copies bounds once, at build time; a master
bound changed afterwards (a script widening a bound, as fit_unbounded.py did for the bilayer fit on
2026-12-23) was silently ignored: the master reported a value the model never saw, and a fit could not
leave the old bound (chi2 flat beyond it). Fixed in push_params: a value outside the local bounds widens
them to the master's.

    QT_QPA_PLATFORM=offscreen python validate_push_params_bounds.py
"""
import os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'Functions'))

import numpy as np

from tests.harness import check, finish
from validate_joint_stats import Line, make_jf, X, A_TRUE


class Bounded(Line):
    """y = a*x + b with the slope bounded to [0, 2] in the model's own Parameters (A_TRUE = 3 lies outside),
    and y() reading the lmfit Parameter, as XLayers' multipar path does."""
    def init_params(self):
        super().init_params()
        self.params['a'].set(value=min(self.a, 2.0), min=0.0, max=2.0)

    def y(self):
        return self.params['a'].value * np.asarray(self.x, float) + self.params['b'].value


def test_b1_widened_master_reaches_every_endpoint():
    jf = make_jf(2, func=Bounded)
    jf.master_params['a'].set(min=-10.0, max=10.0)
    jf.master_params['a'].set(value=7.0)
    jf.push_params(jf.master_params)
    got = [o['func'].params['a'].value for o in jf.objectives]
    check('B1 a master value outside the build-time local bounds reaches every endpoint',
          all(abs(v - 7.0) < 1e-12 for v in got), 'local values %s' % got)


def test_b2_fit_leaves_the_old_bound():
    jf = make_jf(2, func=Bounded)
    jf.master_params['a'].set(min=0.0, max=10.0)
    jf.perform_fit(X[0], X[-1], fit_scale='Linear', fit_method='least_squares')
    a = jf.result.params['a'].value
    loc = [o['func'].params['a'].value for o in jf.objectives]
    check('B2 a fit with the master bound widened past the old local bound reaches the true slope',
          abs(a - A_TRUE) < 0.05 and all(abs(v - a) < 1e-9 for v in loc),
          'master a %.4f (true %.1f), local %s' % (a, A_TRUE, loc))


def test_b3_inside_bounds_leaves_local_bounds_alone():
    jf = make_jf(2, func=Bounded)
    jf.master_params['a'].set(min=-10.0, max=10.0)
    jf.master_params['a'].set(value=1.5)
    jf.push_params(jf.master_params)
    b = [(o['func'].params['a'].min, o['func'].params['a'].max) for o in jf.objectives]
    check('B3 a value inside the local bounds does not touch them', all(x == (0.0, 2.0) for x in b), str(b))


if __name__ == '__main__':
    test_b1_widened_master_reaches_every_endpoint()
    test_b2_fit_leaves_the_old_bound()
    test_b3_inside_bounds_leaves_local_bounds_alone()
    finish()
