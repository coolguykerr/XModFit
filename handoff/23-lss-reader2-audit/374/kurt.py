import sys, warnings, collections, numpy as np
sys.path.insert(0, 'lss2'); sys.path.insert(0, 't374'); warnings.filterwarnings('ignore')
from lss_core import patching as P, uncertainty as U
from scipy.stats import kurtosis
import remedies as R; R.init(P, U)
z = np.load('t374/real_perscan.npz'); order = sorted(z.files, key=int)
scans = [P.Scan(*np.asarray(z[k], float)[:, :3].T) for k in order]
B = 2000
print('join  real rung  same-rung %  top rungs                 kurtosis  B for 5%  B for 3%   sandwich/boot')
for m in range(1, 7):
    a, b = scans[m - 1], scans[m]
    j = P.joint_factor(a, b)
    gen = R._generator_guard(a, b, {})
    rng = np.random.default_rng(m)
    d, rung = [], []
    for aa, bb in R._draws(a, b, gen, rng, B, P.QC, 0.0):
        jj = P.joint_factor(aa, bb); d.append(jj.delta); rung.append((jj.order, jj.n_ext))
    d = np.array(d); k = kurtosis(d, fisher=False)
    c = collections.Counter(rung)
    same = 100 * c[(j.order, j.n_ext)] / B
    need = lambda eps: int(np.ceil((k - 1) / (4 * eps ** 2)))
    print('%d     (%d,%d)      %5.1f      %-25s %6.2f    %6d    %6d        %.2f' % (m, j.order, j.n_ext, same,
          ' '.join('%d,%d:%d' % (o, e, n) for (o, e), n in c.most_common(3)), k, need(0.05), need(0.03), j.err_counting / d.std(ddof=1)))
