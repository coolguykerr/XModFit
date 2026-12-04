"""#375 re-check against XModFit's spec-27 loader: does an applied optional term now reach the covariance?
usage (from the lss2 clone, PYTHONPATH=../pydeps;.): python check375b.py <XModJointFit repo> <tmpdir>"""
import json, os, sys
import numpy as np

XM, TMP = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(os.getcwd(), 'tests'))
import synth  # noqa: F401
from lss_core.experiment import Experiment
from synthetic import xrr, xrr_images as xi, xrr_scans as xs
sys.path.insert(0, XM)
import covariance_core as cc

os.makedirs(TMP, exist_ok=True)
d = xs.measure(xrr.bare_water(), xs.chain_plan([(0.015, 0.06, 0.0025), (0.05, 0.28, 0.005), (0.26, 0.4, 0.01)],
                                               overlap=3), seed=5)
spec = xi.render(d, TMP, 'xrr')
exp = Experiment(spec)
order = sorted(d.scans)


def rel(A, B):
    return np.abs(A - B).max() / np.abs(B).max()


for between in (False, True):
    res = exp.reflectivity(order, errors='budget', between_scans=(True if between else None), qoff=0.0003,
                           norm_factor=2.5)
    name = os.path.join(TMP, 'on' if between else 'off')
    res.save(name, covariance='sidecar')
    ref, _ = res.covariance()
    S = 0.5 * (ref.Sigma + ref.Sigma.T)
    path = name + '_ref.cov.json'
    doc = json.load(open(path, encoding='utf-8'))
    t = np.atleast_2d(np.loadtxt(name + '_ref.txt'))
    opt = doc.get('optional_terms') or []
    print('=== between_scans=%s   sidecar optional_terms: %s' % (
        between, [(o['name'], o.get('applied')) for o in opt]))
    stitch_file = np.asarray([tm for tm in doc['terms'] if tm['name'] == 'stitch'][0]['cov'], float) \
        if any(tm.get('name') == 'stitch' for tm in doc.get('terms', [])) else None
    if opt:
        print('  reader factor Sigma vs stitch(+between_scan if applied): %.2g' % rel(
            np.asarray(stitch_file) + (np.asarray(opt[0]['cov'], float) if opt[0].get('applied') else 0), S))
    Sd = np.diag(S); print('  reader Sigma: diag sum %.4g' % Sd.sum())
    for policy in ('applied', 'all', 'none', ('between_scan',)):
        try:
            c = cc.load_covariance(path, optional=policy)
        except Exception as e:  # noqa: BLE001
            print('  optional=%-16r  ERROR %s: %s' % (policy, type(e).__name__, e))
            continue
        names = [tm.name for tm in c.terms]
        prov = [bool((tm.provenance or {}).get('optional')) if hasattr(tm, 'provenance') else None
                for tm in c.terms]
        # each term's covariance in data space: W cov W^T (multiplicative terms scale by y)
        blk = cc.Block(cov=c, y=t[:, 1], yerr=t[:, 2], intensity=t[:, 1], name='ref')
        tot, w_ = cc.assemble([blk], 'Linear')
        line = '  optional=%-16r terms=%s optional-flag=%s policy=%r offered=%s' % (
            policy, names, prov, c.optional_policy, [o.get('name') for o in c.optional_offered])
        print(line)
        print('      match_problems=%s' % c.match_problems(t[:, 0], t[:, 1]))
        # independent expectation straight from the JSON: counting diag + each wanted term
        inc = {'applied': [o['name'] for o in opt if o.get('applied')], 'all': [o['name'] for o in opt],
               'none': []}.get(policy, list(policy) if isinstance(policy, tuple) else [])
        yv = np.asarray(doc['y'], float)
        exp_ = np.diag(np.asarray(doc['sigma_meas'], float) ** 2)
        for tm in list(doc['terms']) + [o for o in opt if o['name'] in inc]:
            G = np.asarray(tm['weights'], float)
            if tm['kind'] == 'multiplicative':
                G = yv[:, None] * G
            exp_ = exp_ + G @ np.asarray(tm['cov'], float) @ G.T
        print('      expected terms %s;  max|C_XModFit - C_expected|/max|C_expected| = %.2g'
              % (['stitch'] + inc, rel(tot, exp_)))
        if opt:
            G = yv[:, None] * np.asarray(opt[0]['weights'], float)
            Copt = G @ np.asarray(opt[0]['cov'], float) @ G.T
            print('      between_scan share of total variance: %.3g' % (np.trace(Copt) / np.trace(exp_)))
        print('      stitch block == reader factor Sigma: %.2g' % rel(
            [tm for tm in c.terms if tm.name == 'stitch'][0].cov, S))
        try:
            print('      excluded warnings: %s' % cc.optional_excluded_warnings(c, 'ref'))
            print('      reload notes: %s   included: %s' % (cc.optional_reload_notes(c), cc.optional_included(c)))
        except Exception:  # noqa: BLE001
            pass
