"""Counting dispersion of the Pilatus on repeated fixed-position frames (LSS_Reader2 #380 / #393).
For each fixed-position series: successive-difference variance (removes slow drift) at three levels,
  pixel   : sum over beam pixels of var_d(pixel) / sum of mean(pixel)         -> detector dispersion g_pix
  box     : var_d(box sum) / mean(box sum), and the same after Monc normalisation
  sum-pix : var_d(box) / sum of var_d(pixels in box)  -> > 1 means pixels co-fluctuate within a frame
and the correlation of successive differences between adjacent pixels and between distant beam pixels.
usage: dispersion.py <2025dec folder>"""
import sys, glob, os, re
import numpy as np
from PIL import Image

D = sys.argv[1]
SPEC = open(os.path.join(D, '20251211')).read()


def scan_cols(n):
    blk = SPEC.split('\n#S %d ' % n)[1].split('\n#S ')[0]
    lines = blk.split('\n')
    L = [l for l in lines if l.startswith('#L')][0][3:]
    cols = re.split(r'\s{2,}', L.strip())
    rows = [l.split() for l in lines if l and not l.startswith('#') and re.match(r'^-?[\d.]', l)]
    rows = [r for r in rows if len(r) >= len(cols)]
    a = np.array(rows, float)
    # '#L' separates single-word names by two spaces except 'H  K  L' etc.; take the last columns by name
    names = L.split()
    return {nm: a[:, i] for i, nm in enumerate(names) if i < a.shape[1]}, [l for l in lines if l.startswith('#A')]


def frames(n):
    fs = sorted(glob.glob(os.path.join(D, 'pilatus', '20251211_SCAN-%d_*.tif' % n)),
                key=lambda f: int(f.rsplit('_', 1)[1].split('.')[0]))
    return np.array([np.array(Image.open(f), float) for f in fs])


def vd(x, axis=0):
    d = np.diff(x, axis=axis)
    return 0.5 * np.mean(d ** 2, axis=axis)


print('scan  absorber  frames  box mean   g_pix  g_box  g_box/Monc  box/sum-pix  r_adjacent  r_distant  Monc rel.sd(diff)')
for n in (13, 23, 25, 27, 29, 31, 39, 43):
    cols, A = scan_cols(n)
    im = frames(n)
    mon = cols['Monc'][:len(im)]
    im = im[:len(mon)]
    good = (im >= 0).all(0)                         # masked pixels are negative
    mean = np.where(good, im.mean(0), 0)
    py, px = np.unravel_index(np.argmax(mean), mean.shape)
    # box: LSS default slit 21 x 11 around the peak (both orientations tried; the larger-signal one kept)
    best = None
    for hy, hx in ((5, 10), (10, 5)):
        sl = (slice(max(py - hy, 0), py + hy + 1), slice(max(px - hx, 0), px + hx + 1))
        s = mean[sl].sum()
        if best is None or s > best[0]:
            best = (s, sl)
    sl = best[1]
    cube = im[:, sl[0], sl[1]]
    gmask = good[sl]
    box = (cube * gmask).sum((1, 2))
    beam = gmask & (cube.mean(0) > 20)              # rounding negligible above ~20 counts
    pv = vd(cube)[beam]
    pm = cube.mean(0)[beam]
    g_pix = pv.sum() / pm.sum()
    g_box = vd(box) / box.mean()
    boxm = box / mon * mon.mean()
    g_boxm = vd(boxm) / boxm.mean()
    ratio = vd(box) / vd(cube)[gmask].sum()
    # correlation of successive differences: adjacent pixels vs distant beam pixels
    dc = np.diff(cube, axis=0)
    ys, xs = np.nonzero(beam)
    adj, far = [], []
    for y, x in zip(ys, xs):
        for dy, dx in ((0, 1), (1, 0)):
            if y + dy < beam.shape[0] and x + dx < beam.shape[1] and beam[y + dy, x + dx]:
                adj.append(np.corrcoef(dc[:, y, x], dc[:, y + dy, x + dx])[0, 1])
    idx = list(zip(ys, xs))
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            (y1, x1), (y2, x2) = idx[i], idx[j]
            if abs(y1 - y2) + abs(x1 - x2) >= 3:
                far.append(np.corrcoef(dc[:, y1, x1], dc[:, y2, x2])[0, 1])
    mrel = np.sqrt(vd(mon)) / mon.mean()
    print('%4d  %-8s  %5d  %9.0f   %5.3f  %5.3f    %5.3f       %5.3f       %+.3f (%d)  %+.3f (%d)   %.2e'
          % (n, A[0].split()[-1] if A else '?', len(im), box.mean(), g_pix, g_box, g_boxm, ratio,
             np.mean(adj) if adj else np.nan, len(adj), np.mean(far) if far else np.nan, len(far), mrel))
print('\nPoisson: g = 1, box/sum-pix = 1, r = 0. A frame-level multiplicative fluctuation of relative size u adds'
      ' u^2*box to var(box)/box, so it grows with counts; charge sharing raises r_adjacent only.')
print('With F frames the successive-difference g has relative SE about sqrt(1.5/(F-1)) per independent unit.')
