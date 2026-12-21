"""Can SBND / ICARUS tell a decaying sterile from a 3+1 oscillation?  (Asimov model separation)

Fake data = the exact prediction of a 'true' model; the other model is fitted to it over all its parameters
(Ue2 + Um2 <= 1).  D = min chi2 of the wrong model; sqrt(D) ~ separation in sigma.  The covariance (sensitivity.
total_cov) is built from the TRUE spectrum.  Detector sets are sub-blocks of one 4-detector covariance.
  truth decay -> fit 3+1:   exact quadratic form in (Ue2, Um2) at each of 600 dm2 values, then a local polish.
  truth any   -> fit Model I at fixed g (profile in g): grid library + Nelder-Mead.
  truth 3+1   -> fit Model I in the decay regime / Model II (dm2 >= 1e4 eV^2).
  map: truth = Model I g=2.5, Ue2=0.05 over (Um2, dm2) (HKZ Fig. 3 left plane) -> fit 3+1.
Env: OUT, NPROC, DATA (compare_data.json for data-driven truths)
"""
import os, sys, json, time, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("MB_OSC_MISID", "0")
import numpy as np, multiprocessing as mp
from scipy.optimize import minimize
import hkz, sensitivity as SE, predict as PR
P = hkz.Params; NPROC = int(os.environ.get("NPROC", 55)); L = np.logspace
OUT = os.environ.get("OUT", "out_compare_sbn"); os.makedirs(OUT, exist_ok=True)
DETS = ["SBND", "MicroBooNE", "ICARUS_BNB", "ICARUS"]
SETS = {"SBND": ["SBND"], "ICARUS_BNB": ["ICARUS_BNB"], "SBN3": DETS[:3], "ALL": DETS}
UNC = (0.02, 0.05); DM_OSC = L(-2, 3, 600)
UU = np.r_[0, L(-4, -0.01, 60)]; UG = np.array([(a, b) for a in UU for b in UU if a + b <= 1])
mono = lambda a, b: np.stack([np.ones_like(a), a, b, a * a, b * b, a * b], -1)
FIT = np.array([(0, 0), (.4, 0), (0, .4), (.8, 0), (0, .8), (.4, .4)]); FINV = np.linalg.inv(mono(FIT[:, 0], FIT[:, 1]))
G = np.array([.5, 1, 1.5, 2, 2.5, 3, 3.5]); LDM = L(-1.5, 4, 34); LUE = np.r_[1e-5, L(-3, -.3, 10)]; LUM = L(-3.5, -.2, 13)
W = {}


def init():
    s = hkz.SBN(DETS); W["s"] = s; i = 0; W["ix"] = {}
    for d in DETS:
        n = 2 * (len(s.dets[d].ebins) - 1); W["ix"][d] = np.arange(i, i + n); i += n
    W["sel"] = {k: np.concatenate([W["ix"][d] for d in v]) for k, v in SETS.items()}


def spec(p, dets=DETS):
    s = W["s"]; o = np.zeros(len(s.N0))
    for d in dets:
        o[W["ix"][d]] = SE.samples(s.pred(d, p))
    return o


def coef(dm):                                            # (6, nbins): N(Ue, Um) = mono @ coef, exact
    s = W["s"]; T = {d: s.dets[d].templates(dm) for d in DETS}
    N = [np.concatenate([SE.samples(PR.Detector.combine(s.nulls[d], T[d], a, b)) for d in DETS]) for a, b in FIT]
    return FINV @ np.array(N)


def whiten(p):
    """Per (uncorr, set): matrix H with chi2 = |H r|^2, covariance at the true spectrum."""
    s = W["s"]; parts = {d: s.pred(d, p) for d in DETS}; H = {}
    for u in UNC:
        SE.SYS["uncorr"] = u; C = SE.total_cov(s.dets, parts)
        for k, ix in W["sel"].items():
            H[u, k] = np.linalg.inv(np.linalg.cholesky(C[np.ix_(ix, ix)]))
    return np.concatenate([SE.samples(parts[d]) for d in DETS]), H


def fit_osc(N, H, ix, um_max=1.0):
    """Global minimum of 3+1 against N."""
    m = mono(UG[:, 0], UG[:, 1])[UG[:, 1] <= um_max]; uu = UG[UG[:, 1] <= um_max]; c = np.empty(len(DM_OSC)); at = np.empty((len(DM_OSC), 2))
    HN = H @ N[ix]
    HC = [q[:, ix] @ H.T for q in W["coef"]]
    for i, q in enumerate(HC):                           # |m q - HN|^2 through the 6x6 Gram matrix
        x = np.einsum("ij,jk,ik->i", m, q @ q.T, m) - 2 * m @ (q @ HN) + HN @ HN
        j = np.argmin(x); c[i] = x[j]; at[i] = uu[j]
    best = (np.inf,)
    for i in np.unique(np.r_[np.argsort(c)[:12], [k + np.argmin(c[k:k + 60]) for k in range(0, 600, 60)]]):
        q = HC[i]
        f = lambda v: 1e9 if (min(v) < 0 or sum(v) > 1 or v[1] > um_max) else float(((mono(np.array(v[0]), np.array(v[1])) @ q - HN) ** 2).sum())
        a, b = at[i]
        r = minimize(f, [a, b], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-4, maxiter=400,
                     initial_simplex=[[a, b], [a * 1.15 + 1e-5, b], [a, b * 1.15 * (b * 1.15 < um_max) + (b * .87 if b * 1.15 >= um_max else 0) + 1e-6]]))
        if r.fun < best[0]:
            best = (float(r.fun), float(DM_OSC[i]), *map(float, r.x))
    return best


def truth_job(a):
    name, kw = a; p = P(**kw); N, H = whiten(p); r = {}
    for (u, k), h in H.items():
        ix = W["sel"][k]
        r[f"{u}|{k}"] = dict(free=fit_osc(N, h, ix), cap=fit_osc(N, h, ix, .1), null=float(((h @ (N - W["s"].N0)[ix]) ** 2).sum()))
    return name, r, N


def map_job(a):
    um, dm = a; N, H = whiten(P("I", dm, .05, um, 2.5))
    return [[fit_osc(N, H[u, k], W["sel"][k])[0] for k in SETS] for u in UNC]


def lib_job(a):
    g, dm = a
    return [(g, dm, ue, um, spec(P("I", dm, ue, um, g))) for ue in LUE for um in LUM if ue + um <= 1]


def prof_job(a):
    """Model I at fixed g (or Model II) fitted to truth `t`; starts from the library."""
    t, model, g, u, k, lo, starts = a
    N, H = W["wh"][t]; h = H[u, k]; ix = W["sel"][k]; best = (np.inf,)
    hi = 1e9 if model == "II" else 1e4

    def f(x):
        dm, ue, um = 10 ** x
        if not lo <= dm <= hi or ue + um > 1 or ue < 1e-7:
            return 1e6
        return float(((h @ (spec(P(model, dm, ue, um, g), SETS[k]) - N)[ix]) ** 2).sum())
    for x0 in starts:
        x0 = np.log10(np.maximum(x0, 2e-6))
        r = minimize(f, x0, method="Nelder-Mead", options=dict(xatol=2e-3, fatol=5e-3, maxiter=160,
                     initial_simplex=np.vstack([x0, x0 + [.06, 0, 0], x0 + [0, -.15, 0], x0 + [0, 0, -.1]])))
        if r.fun < best[0]:
            best = (float(r.fun), *(10 ** r.x).tolist())
    return best


if __name__ == "__main__":
    t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:.0f} s]", *a, flush=True); init()
    I = lambda dm2, Ue2, Um2, g: dict(model="I", dm2=dm2, Ue2=Ue2, Um2=Um2, g=g)
    tr = {"I g=3": I(19, .02, .011, 3.), "I g=2.5": I(29, .021, .0098, 2.5), "I g=1": I(240, .013, .012, 1.),
          "II Ue2=0": dict(model="II", dm2=2.7e6, Ue2=0., Um2=.012, g=1e-3), "II Ue2=0.1": dict(model="II", dm2=8.9e6, Ue2=.1, Um2=.0045, g=1e-3),
          "3+1 HKZ": dict(model="osc", dm2=.18, Ue2=.031, Um2=.42)}
    if os.environ.get("DATA"):
        B = json.load(open(os.environ["DATA"]))["best"]; pick = lambda e, m: dict(model=m, **{q: e[q] for q in ("dm2", "Ue2", "Um2", "g")})
        tr["I joint fit"] = pick(B["joint|cap"]["I decay"], "I"); tr["3+1 joint fit"] = pick(B["joint|cap"]["3+1"], "osc")
    ctx = mp.get_context("fork")
    with ctx.Pool(NPROC) as pool:
        W["coef"] = pool.map(coef, DM_OSC, chunksize=4)
    x = mono(np.array([.03]), np.array([.2])) @ W["coef"][300]; y = spec(P("osc", DM_OSC[300], .03, .2)); say("quadratic form check", np.abs(x[0] / y - 1).max())
    with ctx.Pool(NPROC) as pool:
        out = pool.map(truth_job, list(tr.items()), chunksize=1); say("truths")
        R = dict(truths=tr, osc_fit={n: r for n, r, _ in out}); spec_t = {n: N for n, _, N in out}
        for n, r, _ in out:
            say(f"{n:13s}", {k: f"D={v['free'][0]:.1f} (cap {v['cap'][0]:.1f}, null {v['null']:.0f})" for k, v in r.items()})
        json.dump(R, open(os.path.join(OUT, "compare_sbn.json"), "w"), indent=1)
        lib = [x for j in pool.imap(lib_job, list(itertools.product(G, LDM)), chunksize=1) for x in j]; say("library", len(lib))
    par = np.array([x[:4] for x in lib]); LN = np.array([x[4] for x in lib]); W["wh"] = {n: whiten(P(**kw)) for n, kw in tr.items()}
    jobs, key = [], []
    for n in tr:
        for u, k in itertools.product(UNC, ("SBN3", "ALL")):
            N, H = W["wh"][n]; ix = W["sel"][k]; c = (((LN[:, ix] - N[ix]) @ H[u, k].T) ** 2).sum(1)
            for g in G:
                for reg, lo, hi in (("osc", 10 ** -1.5, 3.), ("dec", 3., 1e4)):
                    z = np.flatnonzero((par[:, 0] == g) & (par[:, 1] >= lo) & (par[:, 1] <= hi)); q = z[np.argsort(c[z])]
                    jobs.append((n, "I", g, u, k, lo, [par[q[0], 1:]])); key.append(f"{n}|{u}|{k}|{g:g}|{reg}")
            if n.startswith("3+1"):
                jobs.append((n, "II", 1e-3, u, k, 1e4, [(2.7e6, 1e-3, .012), (1e5, .02, .05)])); key.append(f"{n}|{u}|{k}|0.001|II")
    with ctx.Pool(NPROC) as pool:
        order = sorted(range(len(jobs)), key=lambda i: jobs[i][4] != "ALL"); fr = pool.map(prof_job, [jobs[i] for i in order], chunksize=1)
        R["profile"] = {key[i]: v for i, v in zip(order, fr)}; say("profiles", len(jobs))
        json.dump(R, open(os.path.join(OUT, "compare_sbn.json"), "w"), indent=1)
        X, Y = L(-4, np.log10(.3), 31), L(np.log10(.05), np.log10(2e4), 41)
        m = np.array(pool.map(map_job, [(a, b) for b in Y for a in X], chunksize=1)).reshape(len(Y), len(X), len(UNC), len(SETS)); say("map")
    np.savez_compressed(os.path.join(OUT, "compare_sbn.npz"), x=X, y=Y, D=m, sets=list(SETS), unc=UNC, names=list(spec_t), spec=np.array(list(spec_t.values())),
                        N0=W["s"].N0, ebins_bnb=W["s"].dets["SBND"].ebins, ebins_numi=W["s"].dets["ICARUS"].ebins,
                        sig={n: 1 for n in tr}, fits=np.array([spec(P("osc", *R["osc_fit"][n]["0.02|ALL"]["free"][1:])) for n in spec_t]),
                        err=np.array([np.sqrt(np.diag(np.linalg.inv(W["wh"][n][1][.02, "ALL"].T @ W["wh"][n][1][.02, "ALL"]))) for n in spec_t]))
    say("COMPARE_SBN_DONE")
