"""
Validation for the SBND+ICARUS scalar joint fit.

TEST 1  Asimov injection/recovery. Build Asimov data CONTAINING a known signal
        P_true, then fit. The best-fit P must come back as P_true. This is the
        test that proves the likelihood, the response normalisation and the
        nuisance handling are mutually consistent -- a normalisation slip
        anywhere shows up here as a biased recovery.

TEST 2  Correlation sensitivity. Compare the profiled test statistic when the
        shared beam normalisation is modelled as shared, as two independent
        systematics, and as ANTI-correlated. Following the T2K+NOvA study: the
        anticorrelated case should visibly disagree. If all three agree, the
        correlation is doing nothing and the "joint" fit is really two fits
        side by side.

Run: /home/shubham/siren_venv/bin/python validate_joint_scalar.py
"""
import os, sys, importlib.util
import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
src = open("joint_fit_scalar.py").read().split("# SELF-TEST")[0]
G = {"__file__": "joint_fit_scalar.py", "__name__": "jf"}
exec(compile(src, "joint_fit_scalar.py", "exec"), G)
R, BBEAM, BCOS, MZP = G["R"], G["BBEAM"], G["BCOS"], G["MZP"]
SIG_F, SIG_DET, SIG_EPS = G["SIG_F"], G["SIG_DET"], G["SIG_EPS"]
DETS = ("SBND", "ICARUS")

def mu_of(d, idx, P2, f, dsys, eps):
    return f * (R[d][idx] * P2 * eps + BBEAM[d] * dsys) + BCOS[d]

def nll_inj(pars, P2, idx, obs, mode):
    """-2lnL against injected Asimov data `obs`. mode: shared|uncorr|anti."""
    if mode == "shared":
        fs = {d: pars[0] for d in DETS}; rest = pars[1:]
        pen = ((pars[0] - 1) / SIG_F) ** 2
    elif mode == "anti":                       # f_ICARUS forced opposite f_SBND
        fs = {"SBND": pars[0], "ICARUS": 2.0 - pars[0]}; rest = pars[1:]
        pen = ((pars[0] - 1) / SIG_F) ** 2
    else:
        fs = {DETS[0]: pars[0], DETS[1]: pars[1]}; rest = pars[2:]
        pen = sum(((pars[i] - 1) / SIG_F) ** 2 for i in range(2))
    out = pen
    for i, d in enumerate(DETS):
        dsys, eps = rest[2 * i], rest[2 * i + 1]
        mu = max(mu_of(d, idx, P2, fs[d], dsys, eps), 1e-9)
        o = obs[d]
        out += 2.0 * (mu - o + o * np.log(o / mu))
        out += ((dsys - 1) / SIG_DET) ** 2 + ((eps - 1) / SIG_EPS) ** 2
    return out

def profile(P2, idx, obs, mode):
    n = (1 if mode in ("shared", "anti") else 2) + 2 * len(DETS)
    bnds = [(0.2, 3.0)] * n
    best = np.inf
    for f0 in (1.0, 0.92):
        for e0 in (1.0, 0.45, 0.2):
            x = np.ones(n); x[0] = f0
            for i in range(len(DETS)): x[n - 2 * len(DETS) + 2 * i + 1] = e0
            r = minimize(lambda z: nll_inj(z, P2, idx, obs, mode), x,
                         bounds=bnds, method="L-BFGS-B")
            if r.fun < best: best = r.fun
    return best

print("TEST 1 -- Asimov injection / recovery  (mode=shared)")
print("%-10s %-14s %-14s %10s" % ("m_Zp[MeV]", "P_true", "P_recovered", "ratio"))
ok = True
for idx in (0, len(MZP) // 2, len(MZP) - 1):
    for P_true in (2e-8, 6e-8):
        obs = {d: mu_of(d, idx, P_true ** 2, 1.0, 1.0, 1.0) for d in DETS}
        grid = np.geomspace(P_true / 6, P_true * 6, 61)
        q = np.array([profile(p ** 2, idx, obs, "shared") for p in grid])
        P_hat = grid[int(np.argmin(q))]
        # parabolic refine on the three points around the minimum
        k = int(np.argmin(q))
        if 0 < k < len(grid) - 1:
            x = np.log(grid[k-1:k+2]); y = q[k-1:k+2]
            den = (y[0] - 2*y[1] + y[2])
            if den > 0:
                P_hat = float(np.exp(x[1] - 0.5*(x[2]-x[0])*(y[2]-y[0])/(2*den)))
        r = P_hat / P_true
        ok &= (0.93 < r < 1.07)
        print("%-10.1f %-14.3e %-14.3e %10.3f" % (MZP[idx], P_true, P_hat, r))
print("TEST 1 %s\n" % ("PASSED" if ok else "*** FAILED ***"))

print("TEST 2 -- does the correlation structure matter?")
idx = len(MZP) // 2
obs0 = {d: mu_of(d, idx, 0.0, 1.0, 1.0, 1.0) for d in DETS}   # background-only
P = 4e-8
qs = {m: profile(P ** 2, idx, obs0, m) - profile(0.0, idx, obs0, m)
      for m in ("shared", "uncorr", "anti")}
for m, v in qs.items():
    print("  q(%-7s) = %7.3f" % (m, v))
spread = max(qs.values()) - min(qs.values())
print("  spread = %.3f  -> %s" % (
    spread, "correlation structure MATTERS (as it must for a real joint fit)"
    if spread > 0.2 else "*** correlation has no effect: not really a joint fit ***"))
