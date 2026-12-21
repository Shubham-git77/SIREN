"""Swap test as allowed regions: chi2 of each model over (|Umu4|^2, dm2) against the fake SBN data of swap_test.py, |Ue4|^2 fitted below the solar limit.
Model I at g = 2.5 (as in figures 3, 6, 7).  usage: NPROC=55 python swap_regions.py     output out_swap/regions.npz"""
import os, json, time
import numpy as np, swap_test as S
C = S.C; NN = 13; T = .5 * (1 - np.cos(np.pi * np.arange(NN) / (NN - 1))); NODE = S.SOL * T ** 2; U = S.SOL * np.linspace(0, 1, 90) ** 2
w = (-1.) ** np.arange(NN); w[[0, -1]] *= .5; d = np.sqrt(U / S.SOL)[:, None] - T; hit = np.abs(d) < 1e-13; B = w / np.where(hit, 1, d); B /= B.sum(1, keepdims=True); B[hit.any(1)] = hit[hit.any(1)]
X = np.logspace(np.log10(2e-4), np.log10(.25), 51); G = {"osc": 0., "I": 2.5, "II": 1e-3}; M = list(G); TR = json.load(open("out_swap/swap.json"))["truths"]


def job(a):
    m, y, x = a; mm = "I" if m == "osc" else m; N = B @ np.array([C.spec(C.P(mm, y, u, x, G[m]), C.DETS[:3]) for u in NODE]); ix = C.W["sel"]["SBN3"]; o = []
    for t in M:
        N0, H = C.W["wh"][f"MB|{t}"]
        for u in S.UNC: c = (((N[:, ix] - N0[ix]) @ H[u, "SBN3"].T) ** 2).sum(1); i = c.argmin(); o += [(c[i], U[i])]
    return o


if __name__ == "__main__":
    t0 = time.time(); C.init(); C.W["wh"] = {n: C.whiten(C.P(**k)) for n, k in TR.items()}; O = {}
    for m, x, y in (("I", .0125, 14.6), ("osc", .02, 60.), ("II", .0144, 1.6e6)):         # interpolation in Ue2 against direct evaluation
        N = B @ np.array([C.spec(C.P("I" if m == "osc" else m, y, u, x, G[m]), C.DETS[:3]) for u in NODE]); print(m, "interpolation error %.1e" % max(np.abs(N[i] - (q := C.spec(C.P("I" if m == "osc" else m, y, U[i], x, G[m]), C.DETS[:3])))[q > 0].max() / q.max() for i in (7, 40, 77)))
    with S.ctx.Pool(int(os.environ.get("NPROC", 55))) as p:
        for m in M:
            Y = np.logspace(*np.log10(S.RNG[m]), 61); r = np.array(p.map(job, [(m, y, x) for y in Y for x in X], chunksize=4)).reshape(61, 51, 3, 2, 2)
            O[f"y|{m}"] = Y; O[f"D|{m}"] = r[..., 0]; O[f"U|{m}"] = r[..., 1]; O[f"lim|{m}"] = np.array([S.limit(m, y, G[m]) for y in Y])
            print(f"{time.time() - t0:.0f} s", m, "min chi2 per truth (2%)", r[..., 0, 0].min((0, 1)), flush=True)
    np.savez_compressed("out_swap/regions.npz", x=X, truths=M, unc=S.UNC, **O); print("REGIONS_DONE")
