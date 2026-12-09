import sys, os, time, json
LSS = sys.argv[1]; OUT = sys.argv[2]
sys.path.insert(0, LSS)
if __name__ == '__main__':
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from lss_core.experiment import Experiment
    from lss_core import images
    NX = os.path.join(LSS, 'sample_data', 'NX_school', '2026sep', '20260923')
    exp = Experiment(NX)
    t = time.time()
    ff = images.FLAT_FIELD_EXACT
    images.FLAT_FIELD_EXACT = False          # old reader: frames as stored
    old = exp.reflectivity([6, 7, 8, 9], method='legacy', errors='legacy')
    old.save(os.path.join(OUT, 'old'))
    images.FLAT_FIELD_EXACT = ff
    print('old done %.0fs' % (time.time() - t)); t = time.time()
    new = exp.reflectivity([6, 7, 8, 9])
    new.save(os.path.join(OUT, 'new'), covariance='sidecar')
    print('new done %.0fs' % (time.time() - t))
    print('new method', new.method, 'settings keys', sorted(new.settings))
    for k in ('output', 'step_error', 'step_terms', 'join_moved', 'foil_prior'):
        print(k, '=', new.settings.get(k))
    print('notes old', old.notes); print('notes new', new.notes)
