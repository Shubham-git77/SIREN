"""
Correlation study at FIXED mediator mass -- the meaningful analogue of Extended
Data Fig. 1a of the T2K+NOvA joint analysis for our setup.

WHY FIXED MASS. Our joint fit is RATE-ONLY: one number per detector. Both rates
scale as R_d(m) * P^2, and the near/far ratio R_SBND/R_ICARUS is mass-independent
to 0.000%, so the second detector adds no mass information. Mass and coupling are
exactly degenerate and a free-mass "recovered parameter" plot is meaningless (see
plot_correlation_study.py, panels b and c). Fixing the mass removes the
degeneracy and leaves a genuine one-parameter measurement of the coupling, which
is what the limits already quote per mass.

Breaking the degeneracy for real needs the ENERGY SPECTRUM: m_Zp changes the
cross-section's energy dependence and hence the E_vis shape. That needs binned
SBN backgrounds (Proposal Figs 21/22 digitised), which we do not have.

Run: PORTAL=scalar python plot_correlation_fixedmass.py
Out: output/joint/correlation_fixedmass_<portal>.png
"""
import os, sys
import numpy as np
from scipy.optimize import minimize
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
src = open("joint_fit.py").read().split("# SELF-TEST")[0]
G = {"__file__": "joint_fit.py", "__name__": "jf"}
exec(compile(src, "joint_fit.py", "exec"), G)
R, BBEAM, BCOS, MZP = G["R"], G["BBEAM"], G["BCOS"], G["MZP"]
SIG_F, SIG_DET, SIG_EPS = G["SIG_F"], G["SIG_DET"], G["SIG_EPS"]
PORTAL = G["PORTAL"]; DETS = ("SBND", "ICARUS")

I_TRUE = int(os.environ.get("I_TRUE", len(MZP) // 3))
P_TRUE = float(os.environ.get("P_TRUE", "4e-8"))

def mu_of(d, P2, f, dsys, eps):
    return f * (R[d][I_TRUE] * P2 * eps + BBEAM[d] * dsys) + BCOS[d]
OBS = {d: mu_of(d, P_TRUE ** 2, 1.0, 1.0, 1.0) for d in DETS}

def nll(pars, P2, mode):
    if mode == "corr":   fs = {d: pars[0] for d in DETS}; rest = pars[1:]; pen = ((pars[0]-1)/SIG_F)**2
    elif mode == "anti": fs = {"SBND": pars[0], "ICARUS": 2.0-pars[0]}; rest = pars[1:]; pen = ((pars[0]-1)/SIG_F)**2
    else: fs = {DETS[0]: pars[0], DETS[1]: pars[1]}; rest = pars[2:]; pen = sum(((pars[i]-1)/SIG_F)**2 for i in range(2))
    out = pen
    for i, d in enumerate(DETS):
        dsys, eps = rest[2*i], rest[2*i+1]
        mu = max(mu_of(d, P2, fs[d], dsys, eps), 1e-9); o = OBS[d]
        out += 2.0*(mu - o + o*np.log(o/mu)) + ((dsys-1)/SIG_DET)**2 + ((eps-1)/SIG_EPS)**2
    return out

def prof(P2, mode):
    n = (1 if mode in ("corr","anti") else 2) + 2*len(DETS)
    bnds = [(0.2,3.0)]*n; best = np.inf
    for f0 in (1.0, 0.92):
        for e0 in (1.0, 0.5, 0.25):
            x = np.ones(n); x[0] = f0
            for i in range(len(DETS)): x[n-2*len(DETS)+2*i+1] = e0
            r = minimize(lambda z: nll(z,P2,mode), x, bounds=bnds, method="L-BFGS-B")
            if r.fun < best: best = r.fun
    return best

PG = np.geomspace(P_TRUE/3.5, P_TRUE*3.5, 70)
MODES = [("corr","#444444","Fully Correlated"),("uncorr","#00B3A4","Uncorrelated"),
         ("anti","#E040A0","Anticorrelated")]
print("injected at m=%.1f MeV, P=%.3e (S_SBND=%.0f, S_ICARUS=%.0f)"
      % (MZP[I_TRUE], P_TRUE, R["SBND"][I_TRUE]*P_TRUE**2, R["ICARUS"][I_TRUE]*P_TRUE**2))
fig, ax = plt.subplots(figsize=(8.2, 5.6))
for mode, col, lab in MODES:
    d = np.array([prof(P**2, mode) for P in PG]); d -= d.min()
    P_hat = PG[int(np.argmin(d))]
    ok1 = PG[d <= 1.0]; ok2 = PG[d <= 4.0]
    print("  %-17s P_hat=%.3e (%.3f x true)  1sig [%.2e, %.2e]  width %.2f"
          % (lab, P_hat, P_hat/P_TRUE, ok1.min(), ok1.max(), ok1.max()/ok1.min()))
    ax.plot(PG, np.exp(-d/2), color=col, lw=2.2, label=lab)
    ax.axvspan(ok1.min(), ok1.max(), color=col, alpha=0.10)
ax.axvline(P_TRUE, color="k", lw=1.4, label="Sim. Value")
ax.set_xscale("log"); ax.set_xlabel("coupling product $P$")
ax.set_ylabel(r"profile likelihood $e^{-\Delta\chi^2/2}$")
ax.set_title("Beam-normalisation correlation study at fixed $m=%.0f$ MeV (%s portal)\n"
             "shaded = 1$\\sigma$ ($\\Delta\\chi^2<1$)" % (MZP[I_TRUE], PORTAL), fontsize=11)
ax.grid(alpha=0.3); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig("output/joint/correlation_fixedmass_%s.png" % PORTAL, dpi=130)
print("wrote output/joint/correlation_fixedmass_%s.png" % PORTAL)
