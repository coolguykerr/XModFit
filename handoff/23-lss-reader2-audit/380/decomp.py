"""var_d(box) = sum_i var_d(i) + 2 sum_{neighbours, incl. diagonal} cov_d + 2 sum_{others} cov_d, from the
successive-difference covariance of all box pixels; each part divided by the box mean (Poisson = 1, 0, 0)."""
import sys, glob, os, numpy as np
from PIL import Image
D = sys.argv[1]
print('scan  frames  box mean   own/mean  near/mean  far/mean   total=g_box   u from far   near minus u-part   adjacent-only minus u-part')
for n in (13, 23, 25, 27, 29, 31, 39, 43):
    fs = sorted(glob.glob(os.path.join(D, 'pilatus', '20251211_SCAN-%d_*.tif' % n)), key=lambda f: int(f.rsplit('_', 1)[1].split('.')[0]))
    im = np.array([np.array(Image.open(f), float) for f in fs])
    good = (im >= 0).all(0); mean = np.where(good, im.mean(0), 0)
    py, px = np.unravel_index(np.argmax(mean), mean.shape)
    best = None
    for hy, hx in ((5, 10), (10, 5)):
        sl = (slice(max(py - hy, 0), py + hy + 1), slice(max(px - hx, 0), px + hx + 1))
        if best is None or mean[sl].sum() > best[0]:
            best = (mean[sl].sum(), sl)
    sl = best[1]
    cube = im[:, sl[0], sl[1]] * good[sl]
    F, H, W = cube.shape
    d = np.diff(cube.reshape(F, -1), axis=0)
    C = d.T @ d / (2 * (F - 1))                       # successive-difference covariance
    yy, xx = np.divmod(np.arange(H * W), W)
    near = (np.abs(yy[:, None] - yy[None]) <= 1) & (np.abs(xx[:, None] - xx[None]) <= 1) & ~np.eye(H * W, dtype=bool)
    far = ~near & ~np.eye(H * W, dtype=bool)
    B = cube.sum((1, 2)).mean()
    own, nr, fr = np.trace(C) / B, C[near].sum() / B, C[far].sum() / B
    mu = cube.mean(0).ravel()
    # one common multiplicative u: cov_ij = u^2 mu_i mu_j; fit u^2 from the far pairs, report it
    u2 = C[far].sum() / (np.outer(mu, mu)[far].sum())
    P = np.outer(mu, mu)
    nres = (C[near].sum() - max(u2, 0) * P[near].sum()) / B
    adj = near & ((yy[:, None] == yy[None]) | (xx[:, None] == xx[None]))
    ares = (C[adj].sum() - max(u2, 0) * P[adj].sum()) / B
    print('%4d  %5d  %8.0f    %6.3f    %6.3f    %6.3f     %6.3f      %5.2f %%      %+6.3f             %+6.3f' % (n, F, B, own, nr, fr, own + nr + fr, 100 * np.sqrt(max(u2, 0)), nres, ares))
