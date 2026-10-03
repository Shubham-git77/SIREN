"""
Correlation study for the SBND+ICARUS joint fit -- our analogue of Extended Data
Fig. 1 of the T2K+NOvA joint analysis (arXiv:2510.19888).

THE QUESTION IT ANSWERS: does the assumed correlation of the shared beam
normalisation bias the RECOVERED parameters, or only inflate/deflate the errors?

METHOD, following theirs: build pseudo-data containing a KNOWN injected signal
(the "Sim. Value"), then fit it three ways --
    fully correlated  : one shared f for both detectors            (the truth)
    uncorrelated      : independent f_SBND, f_ICARUS
    anticorrelated    : f_ICARUS forced to 2 - f_SBND              (deliberately wrong)
-- and overlay the resulting 1-D profiles in the coupling and the mediator mass,
plus the 2-D 1-sigma contours.

DIFFERENCE FROM THEIRS, stated plainly: T2K+NOvA show Bayesian POSTERIORS from
MCMC. Ours is a frequentist PROFILE likelihood, displayed as exp(-dchi2/2) so the
curves are visually comparable. The shaded bands are dchi2 < 1 and < 4 (1 and 2
sigma, 1 d.o.f.) of the profile, not credible intervals.

Run: PORTAL=scalar python plot_correlation_study.py
Out: output/joint/correlation_study_<portal>.png
"""
import os, sys, importlib.util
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

# injected truth: a signal comfortably above the limit so the fit has something to find
I_TRUE = int(os.environ.get("I_TRUE", len(MZP) // 3))
P_TRUE = float(os.environ.get("P_TRUE", "4e-8"))
NP_SCAN = int(os.environ.get("NP_SCAN", "28"))

def mu_of(d, idx, P2, f, dsys, eps):
    return f * (R[d][idx] * P2 * eps + BBEAM[d] * dsys) + BCOS[d]

OBS = {d: mu_of(d, I_TRUE, P_TRUE ** 2, 1.0, 1.0, 1.0) for d in DETS}
print("injected: m=%.1f MeV  P=%.3e  ->  S_SBND=%.0f  S_ICARUS=%.0f"
      % (MZP[I_TRUE], P_TRUE, R["SBND"][I_TRUE] * P_TRUE ** 2,
         R["ICARUS"][I_TRUE] * P_TRUE ** 2))

def nll(pars, P2, idx, mode):
    if mode == "corr":
        fs = {d: pars[0] for d in DETS}; rest = pars[1:]
        pen = ((pars[0] - 1) / SIG_F) ** 2
    elif mode == "anti":
        fs = {"SBND": pars[0], "ICARUS": 2.0 - pars[0]}; rest = pars[1:]
        pen = ((pars[0] - 1) / SIG_F) ** 2
    else:
        fs = {DETS[0]: pars[0], DETS[1]: pars[1]}; rest = pars[2:]
        pen = sum(((pars[i] - 1) / SIG_F) ** 2 for i in range(2))
    out = pen
    for i, d in enumerate(DETS):
        dsys, eps = rest[2 * i], rest[2 * i + 1]
        mu = max(mu_of(d, idx, P2, fs[d], dsys, eps), 1e-9); o = OBS[d]
        out += 2.0 * (mu - o + o * np.log(o / mu))
        out += ((dsys - 1) / SIG_DET) ** 2 + ((eps - 1) / SIG_EPS) ** 2
    return out

def prof(P2, idx, mode):
    n = (1 if mode in ("corr", "anti") else 2) + 2 * len(DETS)
    bnds = [(0.2, 3.0)] * n; best = np.inf
    for f0 in (1.0, 0.92):
        for e0 in (1.0, 0.5, 0.25):
            x = np.ones(n); x[0] = f0
            for i in range(len(DETS)): x[n - 2 * len(DETS) + 2 * i + 1] = e0
            r = minimize(lambda z: nll(z, P2, idx, mode), x, bounds=bnds, method="L-BFGS-B")
            if r.fun < best: best = r.fun
    return best

PGRID = np.geomspace(P_TRUE / 4, P_TRUE * 4, NP_SCAN)
MODES = [("corr", "#444444", "Fully Correlated"),
         ("uncorr", "#00B3A4", "Uncorrelated"),
         ("anti", "#E040A0", "Anticorrelated")]
CHI = {}
for mode, _, lab in MODES:
    C = np.empty((len(MZP), len(PGRID)))
    for i in range(len(MZP)):
        for j, P in enumerate(PGRID):
            C[i, j] = prof(P ** 2, i, mode)
    CHI[mode] = C - C.min()
    k = np.unravel_index(np.argmin(C), C.shape)
    print("  %-16s best fit: m=%.1f MeV  P=%.3e" % (lab, MZP[k[0]], PGRID[k[1]]))

fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
# (a) profile in the coupling
for mode, col, lab in MODES:
    d = CHI[mode].min(axis=0); d -= d.min()
    ax[0].plot(PGRID, np.exp(-d / 2), color=col, lw=2, label=lab)
ax[0].axvline(P_TRUE, color="k", lw=1.2, label="Sim. Value")
ax[0].set_xscale("log"); ax[0].set_xlabel("coupling product $P$")
ax[0].set_ylabel(r"profile likelihood $e^{-\Delta\chi^2/2}$")
ax[0].set_title("(a) coupling", fontsize=10)
# (b) profile in the mass
for mode, col, lab in MODES:
    d = CHI[mode].min(axis=1); d -= d.min()
    ax[1].plot(MZP, np.exp(-d / 2), color=col, lw=2, label=lab)
ax[1].axvline(MZP[I_TRUE], color="k", lw=1.2, label="Sim. Value")
ax[1].set_xscale("log"); ax[1].set_xlabel(r"$m_{Z'}$ [MeV]" if PORTAL != "vector" else r"$m_{V_2}$ [MeV]")
ax[1].set_title("(b) mediator mass", fontsize=10)
# (c) 2-D 1-sigma contours (2 d.o.f.)
for mode, col, lab in MODES:
    ax[2].contour(MZP, PGRID, CHI[mode].T, levels=[2.30], colors=[col], linewidths=2)
    ax[2].plot([], [], color=col, lw=2, label=lab)
ax[2].plot(MZP[I_TRUE], P_TRUE, "k.", ms=11, label="Sim. Point")
ax[2].set_xscale("log"); ax[2].set_yscale("log")
ax[2].set_xlabel(r"$m_{Z'}$ [MeV]" if PORTAL != "vector" else r"$m_{V_2}$ [MeV]")
ax[2].set_ylabel("coupling product $P$")
ax[2].set_title(r"(c) 1$\sigma$ contours (2 d.o.f.)", fontsize=10)
for a in ax: a.grid(alpha=0.3); a.legend(fontsize=8)
fig.suptitle("Beam-normalisation correlation study, SBND+ICARUS joint fit (%s portal)"
             % PORTAL, fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig("output/joint/correlation_study_%s.png" % PORTAL, dpi=130)
print("wrote output/joint/correlation_study_%s.png" % PORTAL)
