####Please do not remove lines below####
from lmfit import Parameters
import numpy as np
import sys
import os
sys.path.append(os.path.abspath('.'))
sys.path.append(os.path.abspath('./Functions'))
sys.path.append(os.path.abspath('./Fortran_routines/'))
####Please do not remove lines above####

####Import your modules below if needed####
from Functions.XRR.XLayers import XLayers


class XLayers_Coverage(XLayers): #Please put the class name same as the function name
    def __init__(self, x=0.1, E=10.0, mpar={'Model': {'Layers': ['top', 'film', 'bottom'], 'd': [0.0, 20.0, 1.0],
                                                      'rho': [0.0, 0.3, 0.333], 'mu': [0.0, 0.0, 0.0],
                                                      'sig': [0.0, 3.0, 3.0]}},
                 dz=0.5, rrf=True, fix_sig=True, qoff=0.0, yscale=1, bkg=0.0, coverage=1.0, bare_layers=1):
        """
        X-ray reflectivity of a partly covered surface: an incoherent (area-weighted) mixture of a
        covered phase and a bare phase,

            R = yscale * [ coverage * R_covered + (1 - coverage) * R_bare ] + bkg

        R_covered is plain XLayers on the layer table. R_bare is the same table with the first
        ``bare_layers`` layers below the top medium filled with the top medium (their electron
        density and absorption set to those of layer 0); thicknesses, roughnesses and every deeper
        layer are shared. This is the large-patch limit (bare patches wider than the X-ray lateral
        coherence length, so intensities add); small patches average into the density profile
        instead, which plain XLayers with free densities already covers.

        x          : array of wave-vector transfer along z-direction
        E          : Energy of x-rays in keV
        dz         : The thickness (Angstrom) of each layer for applying Parratt formalism
        rrf        : True for Frensnel normalized refelctivity and False for just reflectivity
        qoff       : q-offset to correct the zero q of the instrument
        yscale     : a scale factor for R or R/Rf
        bkg        : In-coherrent background
        coverage   : area fraction of the covered phase, 0..1
        bare_layers: number of layers directly below the top medium that are absent in the bare
                     phase (e.g. 4 for outer headgroup, tails, inner headgroup, sub-membrane water)
        mpar       : as XLayers (Layers, d, rho, mu, sig)
        """
        self.coverage = coverage
        self.bare_layers = bare_layers
        XLayers.__init__(self, x=x, E=E, mpar=mpar, dz=dz, rrf=rrf, fix_sig=fix_sig, qoff=qoff,
                         yscale=yscale, bkg=bkg)

    def init_params(self):
        XLayers.init_params(self)
        self.params.add('coverage', self.coverage, vary=0, min=0, max=1, expr=None, brute_step=0.05)

    def _bare_tables(self, mkey):
        n = int(self.bare_layers)
        rho = list(self.__rho__[mkey])
        mu = list(self.__mu__[mkey])
        n = max(0, min(n, len(rho) - 2))           # never replace the substrate
        for i in range(1, n + 1):
            rho[i] = rho[0]
            mu[i] = mu[0]
        return tuple(rho), tuple(mu)

    def y(self):
        r_cov = np.asarray(XLayers.y(self), float)  # also refreshes __d__/__rho__/... and the EDP outputs
        c = float(self.coverage)                    # scalar path, as XLayers reads yscale/bkg
        if c >= 1.0 or int(self.bare_layers) <= 0:
            return r_cov
        mkey = self.__mkeys__[0]
        rho_b, mu_b = self._bare_tables(mkey)
        n, z, d, rho, mu = self.calcProfile(self.__d__[mkey], rho_b, mu_b, self.__sig__[mkey], mkey, self.dz)
        x = self.x + self.qoff
        lam = 6.62607004e-34 * 2.99792458e8 * 1e10 / self.E / 1e3 / 1.60217662e-19
        r_bare, _ = self.py_parratt(tuple(x), lam, tuple(d), tuple(rho), tuple(mu))
        if self.rrf:
            rhos = (self.params['__%s_rho_000' % mkey].value, self.params['__%s_rho_%03d' % (mkey, n - 1)].value)
            ref, _ = self.py_parratt(tuple(x - self.qoff), lam, (0.0, 1.0), rhos, (0, 0))
            r_bare = r_bare / ref
        if not self.__fit__:
            self.output_params['Bare_EDP'] = {'x': z, 'y': rho, 'names': ['z (Angs)', 'rho (el/Angs^3)'],
                                              'plotType': 'step'}
        # yscale and bkg enter both phases identically
        return c * r_cov + (1.0 - c) * (np.asarray(r_bare, float) * self.yscale + self.bkg)


if __name__ == '__main__':
    x = np.linspace(0.001, 1.0, 200)
    fun = XLayers_Coverage(x=x)
    print(fun.y())
