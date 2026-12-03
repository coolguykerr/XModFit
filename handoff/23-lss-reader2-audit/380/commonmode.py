"""Scan 13: does one frame-level multiplicative fluctuation u (not seen by Monc) explain the box excess AND the
pixel-pair correlations? Prediction for pixels i, j: r_ij = u^2 sqrt(mu_i mu_j) / sqrt((1 + u^2 mu_i)(1 + u^2 mu_j)).
Also: the box's frame-to-frame series, its autocorrelation, and the box sum's centroid motion."""
import sys, glob, os, numpy as np
from PIL import Image
sys.argv += []
D = sys.argv[1]
fs = sorted(glob.glob(os.path.join(D, 'pilatus', '20251211_SCAN-13_*.tif')), key=lambda f: int(f.rsplit('_', 1)[1].split('.')[0]))
im = np.array([np.array(Image.open(f), float) for f in fs])
mean = im.mean(0); py, px = np.unravel_index(np.argmax(np.where((im >= 0).all(0), mean, 0)), mean.shape)
for hy, hx in ((5, 10), (10, 5)):
    c = im[:, py - hy:py + hy + 1, px - hx:px + hx + 1]
    print('box %dx%d sum %.0f' % (2 * hx + 1, 2 * hy + 1, c.mean(0).sum()))
cube = im[:, py - 10:py + 11, px - 5:px + 6] if im[:, py - 10:py + 11, px - 5:px + 6].mean(0).sum() > im[:, py - 5:py + 6, px - 10:px + 11].mean(0).sum() else im[:, py - 5:py + 6, px - 10:px + 11]
box = cube.sum((1, 2)); vd = lambda x: 0.5 * np.mean(np.diff(x, axis=0) ** 2, axis=0)
u2 = (vd(box) - box.mean()) / box.mean() ** 2
print('u (frame-level relative fluctuation) = %.3f %%' % (100 * np.sqrt(u2)))
m = cube.mean(0); dc = np.diff(cube, axis=0)
beam = m > 20; ys, xs = np.nonzero(beam)
pairs = [((y, x), (y + dy, x + dx)) for y, x in zip(ys, xs) for dy, dx in ((0, 1), (1, 0))
         if y + dy < m.shape[0] and x + dx < m.shape[1] and beam[y + dy, x + dx]]
obs = np.array([np.corrcoef(dc[:, a[0], a[1]], dc[:, b[0], b[1]])[0, 1] for a, b in pairs])
pred = np.array([u2 * np.sqrt(m[a] * m[b]) / np.sqrt((1 + u2 * m[a]) * (1 + u2 * m[b])) for a, b in pairs])
for lo, hi in ((20, 300), (300, 2000), (2000, 1e9)):
    s = np.array([lo <= np.sqrt(m[a] * m[b]) < hi for a, b in pairs])
    if s.sum():
        print('adjacent pairs, sqrt(mu_i mu_j) in [%g, %g): n %3d  observed r %+.3f +- %.3f   predicted %+.3f'
              % (lo, hi, s.sum(), obs[s].mean(), obs[s].std() / np.sqrt(s.sum()), pred[s].mean()))
r = box / box.mean() - 1
ac = [np.corrcoef(r[:-k], r[k:])[0, 1] for k in (1, 2, 3)]
yy, xx = np.mgrid[:cube.shape[1], :cube.shape[2]]
cy = (cube * yy).sum((1, 2)) / box; cx = (cube * xx).sum((1, 2)) / box
print('box relative sd %.3f %%, Poisson %.3f %%; lag-1..3 autocorrelation %s' % (100 * r.std(), 100 / np.sqrt(box.mean()), np.round(ac, 2)))
print('centroid sd: y %.3f px, x %.3f px; corr(box, cy) %+.2f, corr(box, cx) %+.2f' % (cy.std(), cx.std(), np.corrcoef(box, cy)[0, 1], np.corrcoef(box, cx)[0, 1]))
print('edge fraction of the box (outer ring) %.4f' % (1 - cube[:, 1:-1, 1:-1].sum() / cube.sum()))
