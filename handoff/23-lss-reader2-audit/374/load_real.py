import sys, os, warnings, numpy as np
sys.path.insert(0, sys.argv[1]); warnings.filterwarnings('ignore')
from lss_core.experiment import Experiment
d = sys.argv[2]
exp = Experiment(os.path.join(d, '20251211'), image_folder=os.path.join(d, 'pilatus'))
r = exp.reflectivity(list(range(15, 22)))
print(type(r), r.order)
for k in r.order:
    a = np.asarray(r.per_scan[k]); print(k, a.shape, a[0, :3], a[-1, :3], 'snr min', (a[:,1]/a[:,2]).min())
np.savez(os.path.join(os.path.dirname(__file__), 'real_perscan.npz'), **{str(k): np.asarray(r.per_scan[k]) for k in r.order})
for k in r.order:
    s = exp.scans[k]; print(k, {p: s.params.get(p) for p in ('Absorber','Sample_X','Sample_H','Tilt','S1T','S1B')} if hasattr(s,'params') else '')
