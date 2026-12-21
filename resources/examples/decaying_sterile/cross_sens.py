"""SBN sensitivity (expected data = no sterile) in (|Umu4|^2, dm2) for each model, with |Ue4|^2 set to the best-fit value of each model in turn.
usage: NPROC=55 python cross_sens.py      output out_swap/cross_sens.npz: chi2[model, y, x, Ue2 of model, key], star[model, values of, key]"""
import json, os, numpy as np, scan_profile as S, multiprocessing as mp
M = ["osc", "I", "II"]; G = {"osc": 0., "I": 2.5, "II": 1e-3}; TR = json.load(open("out_swap/swap.json"))["truths"]; V = np.array([[TR[f"MB|{m}"][k] for k in ("dm2", "Ue2", "Um2")] for m in M])
X = np.logspace(-4, np.log10(.25), 52); Y = np.logspace(-1.5, 9, 106); P = lambda m, d, e, u: S.P("I" if m == "osc" else m, d, e, u, G[m])


def chi(ps):
    a, b, c = (np.array(v) for v in zip(*[S.spectra(p) for p in ps])); r = c - S.W["s"].N0
    return np.array([S.chi_mb(a), S.chi_ub(b)] + [np.einsum("ij,jk,ik->i", r[:, i], Ci, r[:, i]) for i, Ci in S.W["sbn"].values()]).T


def job(a): return chi([P(a[0], a[1], e, a[2]) for e in V[:, 1]])


if __name__ == "__main__":
    S.init(); p0 = S.P("osc", 1., 0., 0.); null = [S.W["mb"].chi2(p0), S.W["ub"].chi2(p0), 0, 0, 0, 0]
    with mp.get_context("fork").Pool(int(os.environ.get("NPROC", 55))) as p: Q = np.array(p.map(job, [(m, y, x) for m in M for y in Y for x in X], chunksize=4)).reshape(3, len(Y), len(X), 3, 6)
    st = np.array([chi([P(m, *v) for v in V]) for m in M]) - null
    for i, m in enumerate(M):
        for j, b in enumerate(M): print(f"model {m:3s} values of {b:3s}: MB {st[i, j, 0]:+.1f} uB {st[i, j, 1]:+.1f} | expected sigma", {k: round(float(st[i, j, n]) ** .5, 1) for n, k in list(enumerate(S.KEYS))[2:]})
    np.savez_compressed("out_swap/cross_sens.npz", x=X, y=Y, chi2=Q - null, star=st, values=V, keys=S.KEYS); print("CROSS_SENS_DONE")
