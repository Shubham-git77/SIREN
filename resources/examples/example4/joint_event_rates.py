"""
Event-rate breakdown behind the SBND+ICARUS joint limits.

Shows, at the joint 90% CL coupling for each portal and mass:
  - the SIGNAL each detector expects, against its background
  - the near/far signal ratio (pure geometry: coupling-independent)
  - the PROFILED NUISANCES at that point, i.e. what the fit actually does to the
    rates in order to make a signal that size still compatible with background

That last column is the interesting one. The fit does not simply compare S to B:
it is allowed to pull the shared beam normalisation f and the per-detector
efficiency eps, which RESHAPE the predicted rates. Seeing how far they move shows
which knob is absorbing the signal, and therefore what limits the measurement.

Run: PORTAL=scalar python joint_event_rates.py     (or pseudo / vector)
"""
import os, sys, importlib.util
import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
src = open("joint_fit.py").read().split("# SELF-TEST")[0]
G = {"__file__": "joint_fit.py", "__name__": "jf"}
exec(compile(src, "joint_fit.py", "exec"), G)
R, BBEAM, BCOS, MZP = G["R"], G["BBEAM"], G["BCOS"], G["MZP"]
SIG_F, SIG_DET, SIG_EPS = G["SIG_F"], G["SIG_DET"], G["SIG_EPS"]
nll, limit = G["nll"], G["limit"]
PORTAL = G["PORTAL"]; DETS = ("SBND", "ICARUS")

L = np.load("output/joint/joint_%s_limits.npz" % PORTAL)
JL = L["joint_shared_f"]

def profiled_pars(P2, idx):
    n = 1 + 2 * len(DETS); bnds = [(0.2, 3.0)] * n
    best, bx = np.inf, None
    for f0 in (1.0, 0.92):
        for e0 in (1.0, 0.45, 0.2):
            x = np.ones(n); x[0] = f0
            for i in range(len(DETS)): x[1 + 2 * i + 1] = e0
            r = minimize(lambda z: nll(z, P2, idx, DETS, True), x,
                         bounds=bnds, method="L-BFGS-B")
            if r.fun < best: best, bx = r.fun, r.x
    return bx

print("EVENT RATES AT THE JOINT 90%% CL LIMIT -- %s portal, BNB 6.6e20 POT" % PORTAL.upper())
print("background: SBND %.0f, ICARUS %.0f (beam+cosmic)\n"
      % (BBEAM["SBND"] + BCOS["SBND"], BBEAM["ICARUS"] + BCOS["ICARUS"]))
hdr = ("%-10s %11s | %9s %9s %7s | %9s %9s %7s | %6s %6s %6s %6s"
       % ("mass[MeV]", "P_90%CL", "S_SBND", "S/sqrtB", "S/B%", "S_ICAR", "S/sqrtB",
          "S/B%", "f_hat", "eSBND", "eICAR", "near/far"))
print(hdr); print("-" * len(hdr))
idxs = [i for i in range(0, len(MZP), max(1, len(MZP) // 6)) if np.isfinite(JL[i])]
for i in idxs:
    P = JL[i]; S = {d: R[d][i] * P ** 2 for d in DETS}
    x = profiled_pars(P ** 2, i)
    f, eS, eI = x[0], x[2], x[4]
    row = "%-10.1f %11.3e |" % (MZP[i], P)
    for d in DETS:
        B = BBEAM[d] + BCOS[d]
        row += " %9.1f %9.2f %7.2f |" % (S[d], S[d] / np.sqrt(B), 100 * S[d] / B)
    row += " %6.3f %6.3f %6.3f %6.2f" % (f, eS, eI, S["SBND"] / S["ICARUS"])
    print(row)
print("\nf_hat = fitted shared beam normalisation (1.0 = unshifted)")
print("eSBND/eICAR = fitted per-detector signal efficiency multipliers")
print("near/far = S_SBND / S_ICARUS, set by geometry alone (coupling cancels)")
