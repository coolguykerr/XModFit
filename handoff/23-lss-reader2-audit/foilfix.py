import sys, math, numpy as np
sys.path.insert(0, sys.argv[1])
from lss_core import absorbers, patching, uncertainty as unc
F = absorbers.calibrated(10.0)
print('foils um', F.thickness_um, 'run sigma um', F.sigma_um, 'mu/um', F.mu_per_um)
def general(A, Cd):
    K = A.shape[0]; T = np.linalg.inv(np.eye(K) - A); Cfull = np.zeros((K, K)); Cfull[1:, 1:] = Cd
    return T @ Cfull @ T.T
rng = np.random.default_rng(0)
for settings in ([41, 31, 24, 18], [7, 5, 4, 0], [6, 3, 1, 0]):
    K = len(settings)
    mean, Cp = patching.known_steps(F, settings)
    A = np.zeros((K, K))
    for m in range(1, K): A[m, m - 1] = 1.0                   # one-hot a_m (known ratio: step from previous scan)
    S_diag = unc.chain_covariance([A[m] for m in range(1, K)], np.sqrt(np.diag(Cp)))   # what LSS2 does today
    S_gen_diag = general(A, np.diag(np.diag(Cp)))
    S_corr = general(A, Cp)                                    # the fix
    # Monte Carlo: draw foil thicknesses (run-to-run) + independent step scatter, recompute ln steps
    bits = [F._bits(s) for s in settings]
    D = np.array([np.array(bits[m], float) - np.array(bits[m + 1], float) for m in range(K - 1)])
    draws = []
    for _ in range(200000):
        dt = rng.standard_normal(len(F.sigma_um)) * np.asarray(F.sigma_um)
        step = -F.mu_per_um * (D @ dt) * -1 + absorbers.CAL_STEP_SCATTER * rng.standard_normal(K - 1)
        draws.append(np.concatenate([[0.0], np.cumsum(step)]))
    S_mc = np.cov(np.array(draws).T)
    print('settings', settings, 'bit diffs D=', D.astype(int).tolist())
    print('  max|chain_cov - general(diag)| =', float(np.max(np.abs(S_diag - S_gen_diag))))
    print('  sqrt diag Sigma: today', np.round(np.sqrt(np.diag(S_diag)), 4), ' fixed', np.round(np.sqrt(np.diag(S_corr)), 4),
          ' MC', np.round(np.sqrt(np.diag(S_mc)), 4))
