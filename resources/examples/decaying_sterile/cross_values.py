"""REAL data: put the best-fit values (dm2, |Ue4|^2, |Umu4|^2) of one model into every other model; chi2 with MiniBooNE and MicroBooNE data.
Best fits = best MiniBooNE points inside the outside limits (truths "MB|..." of swap_test.py). Model I uses g = 2.5, Model II g_e = 1e-3.
usage: NPROC=50 python cross_values.py    output out_swap/cross.npz"""
import os, json, itertools
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
os.environ.setdefault("MB_OSC_MISID", "0"); os.environ.setdefault("HKZ_LOWE", "clip")
import numpy as np, multiprocessing as mp, hkz
M = ["osc", "I", "II"]; G = {"osc": 0., "I": 2.5, "II": 1e-3}; TR = json.load(open("out_swap/swap.json"))["truths"]; V = {m: [TR[f"MB|{m}"][k] for k in ("dm2", "Ue2", "Um2")] for m in M}
UM = np.unique(np.r_[np.logspace(-4, np.log10(.25), 60), [V[m][2] for m in M]]); P = lambda m, d, e, u: hkz.Params("I" if m == "osc" else m, d, e, u, G[m])


def job(a): return [W[0].chi2(P(*a)), W[1].chi2(P(*a))]


if __name__ == "__main__":
    W = (hkz.MiniBooNE(), hkz.MicroBooNE()); p0 = P("osc", 1., 0., 0.); null = [w.chi2(p0) for w in W]; O = dict(null=null, um=UM)
    J = [(m, V[b][0], V[b][1], u) for m in M for b in M for u in UM]
    with mp.get_context("fork").Pool(int(os.environ.get("NPROC", 50))) as p: O["curve"] = np.array(p.map(job, J, chunksize=2)).reshape(3, 3, len(UM), 2) - null
    O["point"] = np.array([[job((m, *V[b])) for b in M] for m in M]) - null; O["values"] = np.array([V[m] for m in M])
    for m, b in itertools.product(M, M):
        q = [md.pieces(P(m, *V[b]), split=True) for md in W[0].modes]; O[f"mb|{m}|{b}"] = np.array([sum(x[k] for k in ("app_osc", "app_dec", "intrinsic", "misid")) for x in q])
        O[f"num|{m}|{b}"] = np.array([x["numu"] for x in q]); print(f"model {m:3s} with values of {b:3s}: chi2 - no sterile  MiniBooNE %+.1f  MicroBooNE %+.1f" % tuple(O["point"][M.index(m), M.index(b)]), " nu-mode excess events %.0f" % (O[f"mb|{m}|{b}"][0] - q[0]["bkg0"]).sum())
    O["bkg"] = np.array([x["bkg0"] for x in q]); O["data"] = np.array([x["data_e"] for x in q]); print("null", null, "data excess nu mode", (O["data"][0] - O["bkg"][0]).sum()); np.savez_compressed("out_swap/cross.npz", **O); print("CROSS_DONE")
