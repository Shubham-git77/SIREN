"""MicroBooNE WC statistic diagnostics at HKZ Table I points: joint CNP (default), Poisson-nuisance, and
the WC-style nu_mu-constrained nu_e FC+PC chi2 (Gaussian conditioning on the 7-channel covariance)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, hkz, ub_fit
from hkz import Params
ub = hkz.MicroBooNE(7)
pts = {'osc .18': Params('osc', 0.18, 0.031, 0.42), 'I g3 19': Params('I', 19, 0.020, 0.011, 3.0), 'I g2.5': Params('I', 29, 0.021, 0.0098, 2.5),
       'I g1': Params('I', 240, 0.013, 0.012, 1.0), 'II Ue0': Params('II', 2.7e6, 0, 0.012, 1e-3), 'II Ue.1': Params('II', 8.9e6, 0.1, 0.0045, 1e-3)}
e = np.arange(52); m = np.arange(52, 137)

def constrained(P, D):
    C = ub.F * np.outer(P, P) + np.diag(ub_fit.cnp_stat(D, P))
    Cmm = C[np.ix_(m, m)]; Cem = C[np.ix_(e, m)]
    Pe = P[e] + Cem @ np.linalg.solve(Cmm, D[m] - P[m])
    Ce = C[np.ix_(e, e)] - Cem @ np.linalg.solve(Cmm, Cem.T)
    r = D[e] - Pe
    return float(r @ np.linalg.solve(Ce, r))

p0 = Params('osc', 1, 0, 0); P0 = ub.predict(p0)
n_c = constrained(P0, ub.D)
ub_fit.LIK = 'poisson'; n_p = ub_fit.chi2_cov(ub.D, P0, ub.F); ub_fit.LIK = 'cnp'
n_j = ub.chi2(p0)
print(f"nulls: joint CNP {n_j:.1f}, Poisson {n_p:.1f}, constrained nue {n_c:.1f} (52 bins)")
for k, p in pts.items():
    P = ub.predict(p)
    ub_fit.LIK = 'poisson'; cp = ub_fit.chi2_cov(ub.D, P, ub.F) - n_p; ub_fit.LIK = 'cnp'
    print(f"{k:8s} joint {ub.chi2(p) - n_j:6.1f}  poisson {cp:6.1f}  constrained {constrained(P, ub.D) - n_c:6.1f}")
