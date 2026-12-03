"""Do LSS_Reader2's #375/#378 sidecars load in XModFit's own covariance_core, and what covariance does XModFit see?
usage (from the lss2 clone, PYTHONPATH=../pydeps): python check375.py <XModJointFit repo> <tmpdir>"""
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
for between in (False, True):
    res = exp.reflectivity(order, errors='budget', between_scans=(True if between else None), qoff=0.0003, norm_factor=2.5)
    name = os.path.join(TMP, 'on' if between else 'off')
    res.save(name, covariance='sidecar')
    ref, _ = res.covariance()
    path = name + '_ref.cov.json'
    doc = json.load(open(path, encoding='utf-8'))
    c = cc.load_covariance(path)
    t = np.atleast_2d(np.loadtxt(name + '_ref.txt'))
    tot = sum(term.cov for term in c.terms)
    S = 0.5 * (ref.Sigma + ref.Sigma.T)
    opt = doc.get('optional_terms') or []
    print('between_scans=%s  keys=%s' % (between, sorted(k for k in doc if k in ('qoff', 'sqz', 'normalisation',
                                                                                  'optional_terms'))))
    print('  XModFit terms: %s   match_problems: %s' % ([t_.name for t_ in c.terms], c.match_problems(t[:, 0], t[:, 1])))
    for o in opt:
        oc = np.asarray(o['cov'], float)
        print('  optional %r applied=%s  trace(term)/trace(Sigma_reader)=%.3g' % (o['name'], o['applied'],
                                                                                   np.trace(oc) / np.trace(S)))
    # what XModFit sees vs what the reader's own result carries, on the stitch block only
    st = [t_ for t_ in c.terms if t_.name == 'stitch'][0].cov
    print('  max |stitch_XModFit - Sigma_reader| / max|Sigma_reader| = %.3g' % (np.abs(st - S).max() / np.abs(S).max()))
