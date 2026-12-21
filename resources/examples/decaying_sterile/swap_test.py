"""Swap test: fake SBN data from the best allowed MiniBooNE point of one model, every other model fitted to it (all parameters free).
Asimov, covariance at the true spectrum (compare_sbn.py). Fits are made (a) inside the outside limits of external_limits/ and (b) free.
usage: NPROC=55 python swap_test.py [test]      output out_swap/swap.json, swap_spectra.npz"""
import os, sys, json, time, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, multiprocessing as mp
from scipy.optimize import least_squares
import compare_sbn as C
P = C.P; NPROC = int(os.environ.get("NPROC", 55)); W = C.W; SOL, SK, UMC = .0446, .054, .054; GMAX = 3.5449; SETS, UNC = list(C.SETS), C.UNC
RNG = {"osc": (.05, 2e4), "I": (.05, 2e4), "II": (1e4, 1e9)}; ctx = mp.get_context("fork")
rd = lambda n: np.loadtxt(f"{HERE}/external_limits/{n}.csv", delimiter=",")


def curve(a, y, hold):                                        # as plot_external.lim: weakest reading where the curve folds
    o = np.full(len(y), 1.); l = np.log(a)
    for i, d in enumerate(np.log(y)):
        k = np.flatnonzero((l[:-1, 1] - d) * (l[1:, 1] - d) <= 0); k = k[l[k, 1] != l[k + 1, 1]]
        if len(k): o[i] = min(1., np.exp(max(l[j, 0] + (d - l[j, 1]) / (l[j + 1, 1] - l[j, 1]) * (l[j + 1, 0] - l[j, 0]) for j in k)))
        elif hold: o[i] = a[(np.argmax if d > l[:, 1].max() else np.argmin)(a[:, 1]), 0]
    return o


def fast_AB(p, E_lo, E_hi, L_lo, L_hi, n_sub=4):
    """decay.cell_AB with the exponentials evaluated once per L edge (the L cells are contiguous). Same numbers."""
    Le = np.r_[L_lo[0], L_hi[0, -1]][None, :]; dL = L_hi - L_lo; A = B = 0.
    for kk in range(n_sub):
        E = E_lo + (kk + .5) / n_sub * (E_hi - E_lo); Ld = p.Ldec(E); a = np.where(np.isfinite(Ld), 1 / Ld, 0.) * np.ones_like(E); k = 2 * DK.K_OSC * p.dm2 / (E * 1e3)
        for z, half in ((-.5 * a + 1j * k, True), (-a, False)):
            sm = np.abs(z * dL) < 1e-6
            if sm.all(): v = np.exp(z * .5 * (L_lo + L_hi)).real
            else:
                e = np.exp(z * Le); v = (np.diff(e, axis=1) / (np.where(z == 0, 1, z) * dL)).real
                if sm.any(): v = np.where(sm, np.exp(z * .5 * (L_lo + L_hi)).real, v)
            if half: A = A + v
            else: B = B + v
    return A / n_sub, B / n_sub


DK = C.hkz.DK; SLOW_AB = DK.cell_AB; DK.cell_AB = fast_AB
YL = np.logspace(np.log10(.04), np.log10(2.1e4), 500); G2 = np.arange(9) * np.pi / 2
LM = np.log([curve(rd("minos_99_3p1" if s == 0 else f"minos_99_modelI_slice{s}"), YL, True) for s in range(9)])
LI = np.log([curve(rd("icecube_99_3p1" if s == 0 else f"icecube_99_modelI_slice{s}"), YL, False) for s in range(9)])
Y2 = np.logspace(4, 9, 200); L2 = np.log(curve(rd("minos_90_modelII"), Y2, True))


def limit(m, dm2, g):
    """Largest allowed |Umu4|^2: MINOS+, IceCube (log-interpolated in g^2; 3+1 results at g=0) and Super-K."""
    x = np.log(dm2)
    if m == "II": return min(SK, float(np.exp(np.interp(x, np.log(Y2), L2))))
    t = min(g * g, G2[-1]) / G2[1]; i = min(int(t), 7); t -= i
    v = [(1 - t) * np.interp(x, np.log(YL), q[i]) + t * np.interp(x, np.log(YL), q[i + 1]) for q in (LM, LI)]
    return min(float(np.exp(min(v))), SK if dm2 > .1 else 1.)


# ------------------------------------------------------------------ libraries (independent of the truth)
NDM = {"osc": 160, "I": 60, "II": 60}; GG = {"osc": [0.], "I": [.15, .3, .5, .8, 1.2, 1.6, 2, 2.5, 3, 3.5], "II": [1e-3]}
UE = SOL * np.r_[0, .004, .02, .06, .14, .28, .5, .75, 1]; UM = np.r_[0, np.logspace(-4, np.log10(UMC), 21)]
UF = np.r_[0, np.logspace(-3.5, -.01, 11)]


def lib_job(a):
    m, g, dm, kind = a; mm = "I" if m == "osc" else m
    if kind == "lim": pts = [(e, u) for u in UM[UM <= limit(m, dm, g)] for e in UE]
    else: pts = [(e, u) for e in UF for u in UF if e + u <= 1]
    return np.array([(dm, e, u, g) for e, u in pts]), np.array([C.spec(P(mm, dm, e, u, g), C.DETS[:3]) for e, u in pts], np.float32)


def dist(t, u, k, N):
    k = "SBN3" if k == "ALL" else k                          # libraries hold the three BNB detectors; NuMI enters in the final fits
    N0, H = W["wh"][t]; ix = W["sel"][k]; return (((N[:, ix] - N0[ix]) @ H[u, k].T) ** 2).sum(1)


def fit_job(a):
    """Least squares from each start. fixed: {index: value} of (log10 dm2, Ue2, Um2, g)."""
    t, u, k, m, kind, starts, fixed = a; N0, H = W["wh"][t]; h = H[u, k]; ix = W["sel"][k]; mm = "I" if m == "osc" else m; ds = C.SETS[k]
    lo = np.array([np.log10(RNG[m][0]), 0, 0, 0.]); hi = np.array([np.log10(RNG[m][1]), SOL if kind == "lim" else 1., UMC if kind == "lim" else 1., GMAX])
    fx = dict(fixed); fr = [i for i in range(4) if i not in fx and not (i == 3 and m != "I")]; best = (np.inf,)

    def model(x): return h @ (C.spec(P(mm, 10 ** x[0], x[1], x[2], x[3]), ds) - N0)[ix]

    def res(v):
        x = x0.copy(); x[fr] = v; pen = max(0., np.log(max(x[2], 1e-12) / limit(m, 10 ** x[0], x[3]))) if kind == "lim" else max(0., x[1] + x[2] - 1)
        if x[1] + x[2] > 1: x[1:3] /= x[1] + x[2]
        return np.r_[model(x), 100 * pen]
    for s in starts:
        x0 = np.array([np.log10(s[0]), s[1], s[2], s[3]], float)
        for i, v in fx.items(): x0[i] = v
        v0 = np.clip(x0[fr], lo[fr] + 1e-7, hi[fr] - 1e-7); sc = np.array([.1, max(x0[1], .003), max(x0[2], .002), .3])[fr]
        r = least_squares(res, v0, bounds=(lo[fr], hi[fr]), x_scale=sc, diff_step=1e-4 if m == "osc" else 1e-3, xtol=1e-6, ftol=1e-6, max_nfev=40)
        x = x0.copy(); x[fr] = r.x
        if kind == "lim" and 2 not in fx: x[2] = min(x[2], limit(m, 10 ** x[0], x[3]))
        if kind == "lim" and x[2] > 1.02 * limit(m, 10 ** x[0], x[3]): continue
        if x[1] + x[2] > 1: x[1:3] /= x[1] + x[2]
        c = float((model(x) ** 2).sum())
        if c < best[0]: best = (c, float(10 ** x[0]), *map(float, x[1:]))
    return best


def pick(par, c, n):                                         # best n starts, separated in (dm2, g)
    out = []
    for i in np.argsort(c)[:4000]:
        if all(abs(np.log10(par[i, 0] / q[0])) > .12 or abs(par[i, 3] - q[3]) > .3 for q in out): out.append(par[i])
        if len(out) == n: break
    return out


def truths():
    """Best MiniBooNE (MB) and MiniBooNE + MicroBooNE data (joint) points inside the outside limits, from the fitted-Ue4 cubes."""
    T = {}
    for m, g in (("osc", 0.), ("I", 2.5), ("II", 1e-3)):
        z = np.load(f"out_profile/cube_{m}.npz"); q = z["chi2"].astype(float); ok = np.array([[x < limit(m, y, 2.507 if m == "I" else g) for x in z["x"]] for y in z["y"]])
        for n, c in (("MB", q[:, :, 0]), ("joint", q[:, :, 0] + q[:, :, 1])):
            c = np.where(ok[..., None] & (z["u"] <= SOL), c, np.inf); i = np.unravel_index(c.argmin(), c.shape); nl = z["nulls"]
            T[f"{n}|{m}"] = dict(model="I" if m == "osc" else m, dm2=float(z["y"][i[0]]), Ue2=float(z["u"][i[2]]), Um2=float(z["x"][i[1]]), g=g)
            print(n, m, {k: v if isinstance(v, str) else float("%.3g" % v) for k, v in T[f"{n}|{m}"].items()}, "dchi2 to null: MB %.1f uB %.1f" % (q[i[0], i[1], 0, i[2]] - nl[0], q[i[0], i[1], 1, i[2]] - nl[1]), flush=True)
    return T


if __name__ == "__main__":
    t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:.0f} s]", *a, flush=True); C.init(); T = truths(); say("setup, bins", {k: len(v) for k, v in W["sel"].items()})
    if sys.argv[1:] == ["test"]:
        for m in RNG:
            t = time.time(); [C.spec(P(**dict(T[f"MB|{m}"], Um2=.01 + .001 * i))) for i in range(10)]; print(m, "ms per spectrum", 100 * (time.time() - t))
        for p in (P("I", 15, .02, .01, 2.5), P("I", 900, .3, .4, .15), P("I", .06, 0, 1e-4, 3.5), P("I", 540, .01, .045, 0.), P("II", 1.6e6, 0, .014, 1e-3), P("II", 1e9, .04, .05, 1e-3), P("II", 1e4, 0, 0, 1e-3)):
            DK.cell_AB = SLOW_AB; [setattr(e, "_ab", (None,)) for e in W["s"].eng.values()]; x = C.spec(p); DK.cell_AB = fast_AB; [setattr(e, "_ab", (None,)) for e in W["s"].eng.values()]
            print("fast vs original, max relative difference %.1e" % np.abs(C.spec(p) / x - 1).max())
        for g in (0, .5, 1.25, 2.507, 3.5): print("limit g", g, [round(limit("I", d, g), 4) for d in (.3, 1, 3, 10, 30, 100, 1e3)])
        sys.exit()
    W["wh"] = {n: C.whiten(P(**kw)) for n, kw in T.items()}
    par, N = {}, {}
    with ctx.Pool(NPROC) as pool:
        for m in RNG:
            for kind in ("lim", "free"):
                dm = np.logspace(*np.log10(RNG[m]), NDM[m]); r = pool.map(lib_job, [(m, g, d, kind) for g in GG[m] for d in dm], chunksize=1)
                par[m, kind] = np.concatenate([a for a, _ in r]); N[m, kind] = np.concatenate([b for _, b in r]); say("library", m, kind, len(par[m, kind]))
    for kind in ("lim", "free"):                             # Model I contains 3+1 (g = 0)
        par["I", kind] = np.concatenate([par["osc", kind], par["I", kind]]); N["I", kind] = np.concatenate([N["osc", kind], N["I", kind]])
    jobs, key = [], []
    add = lambda k, *j: (key.append(k), jobs.append(j))
    for t, u, k, m, kind in itertools.product(T, UNC, SETS, RNG, ("lim", "free")):
        c = dist(t, u, k, N[m, kind]); p = par[m, kind]
        for s in pick(p, c, 14 if m == "I" else 10): add(f"min|{t}|{u}|{k}|{m}|{kind}", t, u, k, m, kind, [s], ())
        if kind == "free" or k != "SBN3": continue
        for v in UM[1:]:                                     # profile in |Umu4|^2
            z = np.isclose(p[:, 2], v)
            for s in pick(p[z], c[z], 6): add(f"um|{t}|{u}|{k}|{m}|{v:.6g}", t, u, k, m, kind, [s], ((2, v),))
        if m == "I":                                         # profile in g
            for g in np.r_[0, .15, .3, .5, .8, 1.2, 1.6, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5]:
                z = np.isclose(p[:, 3], min(GG["I"] + [0], key=lambda q: abs(q - g)))
                for s in pick(p[z], c[z], 8): add(f"g|{t}|{u}|{k}|{m}|{g:g}", t, u, k, m, kind, [s], ((3, g),))
    say("fits", len(jobs))
    with ctx.Pool(NPROC) as pool: r = pool.map(fit_job, jobs, chunksize=4)
    R = {}
    for a, x in zip(key, r):
        if a not in R or x[0] < R[a][0]: R[a] = x
    for a in [a for a in R if a.startswith("min")]:          # profiles and minima must agree; Model I >= as good as 3+1
        _, t, u, k, m, kind = a.split("|") if a.count("|") == 5 else (lambda q: (q[0], q[1] + "|" + q[2], *q[3:]))(a.split("|"))
        for b, x in list(R.items()):
            if kind == "lim" and b.startswith((f"um|{t}|{u}|{k}|{m}|", f"g|{t}|{u}|{k}|{m}|")) and x[0] < R[a][0]:
                if R[a][0] - x[0] > .1: say("profile lower than minimum", a, R[a][0], x[0])
                R[a] = x
    null = {f"{t}|{u}|{k}": float(((W["wh"][t][1][u, k] @ (W["wh"][t][0] - W["s"].N0)[W["sel"][k]]) ** 2).sum()) for t in T for u in UNC for k in SETS}
    os.makedirs("out_swap", exist_ok=True); json.dump(dict(truths=T, fits=R, null=null), open("out_swap/swap.json", "w"), indent=1)
    s = W["s"]; F = {}
    for t in T:
        F[f"true|{t}"] = W["wh"][t][0]; F[f"err|{t}"] = np.sqrt(np.diag(np.linalg.inv(W["wh"][t][1][.02, "ALL"].T @ W["wh"][t][1][.02, "ALL"])))
        for m in RNG:
            x = R[f"min|{t}|0.02|SBN3|{m}|lim"]; F[f"fit|{t}|{m}"] = C.spec(P("I" if m == "osc" else m, *x[1:]))
    np.savez_compressed("out_swap/swap_spectra.npz", N0=s.N0, ebins=s.dets["SBND"].ebins, **F)
    for n in ("MB", "joint"):
        for u in UNC:
            for kind in ("lim", "free"):
                print(f"\n{n} truths, {u}, {kind}: SBN3 sqrt(D)   fit: osc I II | none")
                for t in RNG: print(f"  true {t:4s}", *("%.2f" % R[f"min|{n}|{t}|{u}|SBN3|{m}|{kind}"][0] ** .5 for m in RNG), "| %.1f" % null[f"{n}|{t}|{u}|SBN3"] ** .5)
    say("SWAP_DONE")
