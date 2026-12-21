"""3+1 vs decaying-sterile likelihood comparison on current data: MiniBooNE (nu + nubar) + MicroBooNE Wire-Cell.

All models use one setup (same flux, responses, covariances, misID treatment). 3+1 is Model I at g = 0, so the
nested test statistic is T = chi2(3+1 best) - chi2(Model I best) >= 0. Model II (g_e = 1e-3, dm2 >= 1e4 eV^2, as HKZ)
is not nested in that range. Two parameter domains: 'free' (Ue2 + Um2 <= 1) and 'cap' (|Umu4|^2 <= 0.1, as HKZ's
decay rows; roughly motivated by nu_mu disappearance limits).
Steps:  grid library -> Nelder-Mead polish per g (profile) -> toy MC of T (row 0 of the toy array is the real data).
Env: HKZ_LOWE (clip|0), OUT, NPROC, NTOY.  Output OUT/compare_data.json, OUT/compare_toys.npz
"""
import os, sys, json, time, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("MB_OSC_MISID", "0")
import numpy as np, multiprocessing as mp
from scipy.optimize import minimize
import hkz, mb_fit, ub_fit
P = hkz.Params
OUT = os.environ["OUT"]; os.makedirs(OUT, exist_ok=True)
NPROC = int(os.environ.get("NPROC", 55)); NTOY = int(os.environ.get("NTOY", 250))
G = np.array([0, .25, .5, .75, 1, 1.5, 2, 2.5, 3, 3.5]); L = np.logspace
DM = L(-1.5, 4, 45); UE = np.r_[0, L(-3, -0.3, 12)]; UM = np.r_[L(-3.5, -0.31, 14), 0.5, 0.7]
CAPS = {"free": 1.0, "cap": 0.1}; SETS = ("MB", "uB", "joint")
W = {}


def init():
    W["mb"], W["ub"] = hkz.MiniBooNE(), hkz.MicroBooNE()


def chis(p):
    return np.array([W["mb"].chi2(p), W["ub"].chi2(p)])


def grid_job(a):
    g, dm = a; out = []
    for ue, um in itertools.product(UE, UM):
        if ue + um <= 1:
            out.append((g, dm, ue, um, *chis(P("I", dm, ue, um, g))))
    return out


def val(c, s):
    return {"MB": c[0], "uB": c[1], "joint": c[0] + c[1]}[s]


def polish(a):
    """Minimise over (dm2, Ue2, Um2) at fixed model and g from one start; bounds by penalty."""
    model, g, s, cap, lo, hi, x0 = a
    um_max = CAPS[cap]

    def f(x):
        dm, ue, um = 10 ** x[0], 10 ** x[1], 10 ** x[2]
        if not (lo <= dm <= hi) or um > um_max or ue + um > 1 or ue < 1e-6:
            return 1e6
        return val(chis(P(model, dm, ue, um, g)), s)
    x0 = np.array([np.log10(np.clip(x0[0], lo * 1.0001, hi / 1.0001)), np.log10(max(x0[1], 2e-5)), np.log10(min(x0[2], um_max * .9999))])
    r = minimize(f, x0, method="Nelder-Mead", options=dict(xatol=2e-3, fatol=2e-3, maxiter=260,
                 initial_simplex=np.vstack([x0, x0 + [.08, 0, 0], x0 + [0, -.15, 0], x0 + [0, 0, -.12]])))
    return (model, g, s, cap, float(r.fun), *[float(v) for v in 10 ** r.x])


def toy_job(a):
    """min chi2 over (Ue2, Um2) at one (g, dm2) for every toy, per cap and data set."""
    g, dm = a; T = W["toys"]; n = len(T["mb"]); best = np.full((len(CAPS), 3, n), np.inf)
    mb, ub = W["mb"], W["ub"]; b = mb.base
    for ue, um in itertools.product(UE, UM):
        if ue + um > 1:
            continue
        p = P("I", dm, ue, um, g)
        Pc, Mc = mb_pred(p); r = T["mb"] - Pc
        cm = np.einsum("ij,ij->i", r, np.linalg.solve(Mc, r.T).T) + np.linalg.slogdet(Mc)[1]
        q = ub.predict(p); S = ub.F * np.outer(q, q); D = T["ub"]
        C = np.repeat(S[None], n, 0); i = np.arange(len(q)); C[:, i, i] += ub_fit.cnp_stat(D, q[None])
        ru = D - q; cu = np.einsum("ij,ij->i", ru, np.linalg.solve(C, ru[..., None])[..., 0])
        for k, cap in enumerate(CAPS.values()):
            if um <= cap:
                best[k] = np.minimum(best[k], [cm, cu, cm + cu])
    return best


def mb_pred(p):
    mb = W["mb"]; b = mb.base; parts = [md.pieces(p) for md in mb.modes]
    pr = np.concatenate([np.concatenate(x[:3]) for x in parts]); M = b.F * np.outer(pr, pr)
    for k, x in enumerate(parts):
        o = k * (2 * hkz.NE + hkz.NM); d = o + np.arange(hkz.NE); M[d, d] += x[0] + (x[3] if mb_fit.MCSTAT else 0.0)
    return b.K @ pr, b.K @ M @ b.K.T


def psd(C):
    w, v = np.linalg.eigh((C + C.T) / 2); return v * np.sqrt(np.clip(w, 0, None))


def make_toys(p, n, rng):
    Pc, Mc = mb_pred(p); A = psd(Mc)
    t = Pc + rng.normal(size=(n, len(Pc))) @ A.T
    ub = W["ub"]; q = ub.predict(p); B = psd(ub.F)
    mu = np.maximum(q * (1 + rng.normal(size=(n, len(q))) @ B.T), 0)
    return t, rng.poisson(mu).astype(float)


if __name__ == "__main__":
    t0 = time.time(); init(); null = chis(P("osc", 1, 0, 0)); say = lambda *a: print(f"[{time.time() - t0:.0f} s]", *a, flush=True)
    # consistency of the toy chi2 with the fit chi2
    p = P("I", 29, .02, .01, 2.5); Pc, Mc = mb_pred(p); r = W["mb"].base.D - Pc
    assert abs(r @ np.linalg.solve(Mc, r) + np.linalg.slogdet(Mc)[1] - W["mb"].chi2(p)) < 1e-8
    ctx = mp.get_context("fork")
    with ctx.Pool(NPROC) as pool:
        lib = np.array([x for j in pool.imap(grid_job, list(itertools.product(G, DM)), chunksize=1) for x in j]); say("grid", lib.shape)
        jobs = []
        for g, s, cap in itertools.product(G, SETS, CAPS):
            m = (lib[:, 0] == g) & (lib[:, 3] <= CAPS[cap]); q = lib[m]; c = val(q[:, 4:].T, s)
            for lo, hi in ((10 ** -1.5, 3.0), (3.0, 1e4)):                # oscillation-like and decay-like minima
                z = (q[:, 1] >= lo) & (q[:, 1] <= hi); k = np.argsort(c[z])
                for i in (k[0], k[min(12, len(k) - 1)]):
                    jobs.append(("I", g, s, cap, lo, hi, q[z][i, 1:4]))
        for s, cap in itertools.product(SETS, CAPS):                       # Model II
            for x0 in ((2.7e6, 1e-3, 1.2e-2), (8.9e6, .05, 4.5e-3), (1e5, .02, .03), (3e8, 1e-3, 3e-3)):
                jobs.append(("II", 1e-3, s, cap, 1e4, 1e9, x0))
        fits = pool.map(polish, jobs, chunksize=1); say("polish", len(fits))
    prof = {}
    for (model, g, s, cap, f, dm, ue, um), job in zip(fits, jobs):
        reg = "II" if model == "II" else ("osc" if job[5] <= 3 else "dec")
        k = f"{s}|{cap}|{model}|{g:g}|{reg}"
        if k not in prof or f < prof[k]["chi2"]:
            prof[k] = dict(chi2=f, dm2=dm, Ue2=ue, Um2=um, g=float(g), model=model)
    for e in prof.values():
        c = chis(P(e["model"], e["dm2"], e["Ue2"], e["Um2"], e["g"])); e["MB"], e["uB"] = c.tolist()
    best = {}
    for s, cap in itertools.product(SETS, CAPS):
        cand = {k: v for k, v in prof.items() if k.startswith(f"{s}|{cap}|")}
        pick = lambda t: min((v for k, v in cand.items() if t(k.split("|"))), key=lambda v: v["chi2"])
        best[f"{s}|{cap}"] = {"3+1": pick(lambda k: k[2] == "I" and float(k[3]) == 0),
                              "I": pick(lambda k: k[2] == "I"), "I decay": pick(lambda k: k[2] == "I" and float(k[3]) > 0 and k[4] == "dec"),
                              "II": pick(lambda k: k[2] == "II")}
        n0 = float(val(null, s)); b = best[f"{s}|{cap}"]
        say(s, cap, {k: (round(v["chi2"] - n0, 2), {q: float("%.3g" % v[q]) for q in ("g", "dm2", "Ue2", "Um2")}) for k, v in b.items()})
    res = dict(null=dict(MB=null[0], uB=null[1], joint=null.sum()), profile=prof, best=best, mode=hkz.LOWE_MODE, ndata=dict(MB=len(W["mb"].base.D), uB=len(W["ub"].D)))
    for cap in CAPS:                                                       # parameter goodness of fit, MB vs uB
        res[f"PGOF|{cap}"] = {m: best[f"joint|{cap}"][m]["chi2"] - best[f"MB|{cap}"][m]["chi2"] - best[f"uB|{cap}"][m]["chi2"] for m in ("3+1", "I", "II")}
    json.dump(res, open(os.path.join(OUT, "compare_data.json"), "w"), indent=1); say("PGOF", {k: v for k, v in res.items() if k.startswith("PGOF")})
    # toys: truth = 3+1 joint best (free), 3+1 joint best (cap), Model I joint best in the decay regime (cap)
    rng = np.random.default_rng(11); tr = [best["joint|free"]["3+1"], best["joint|cap"]["3+1"], best["joint|cap"]["I decay"]]
    t = [make_toys(P(e["model"], e["dm2"], e["Ue2"], e["Um2"], e["g"]), NTOY, rng) for e in tr]
    W["toys"] = dict(mb=np.vstack([W["mb"].base.D[None]] + [x[0] for x in t]), ub=np.vstack([W["ub"].D[None]] + [x[1] for x in t]))
    gd = list(itertools.product(G, DM))
    with ctx.Pool(NPROC) as pool:
        r = np.full((len(G),) + (len(CAPS), 3, len(W["toys"]["mb"])), np.inf)
        for i, x in enumerate(pool.imap(toy_job, gd, chunksize=1)):
            j = i // len(DM); r[j] = np.minimum(r[j], x)
            if i % 45 == 44: say(f"toys {i + 1}/{len(gd)}")
    np.savez_compressed(os.path.join(OUT, "compare_toys.npz"), chi2=r, G=G, caps=list(CAPS), sets=SETS, ntoy=NTOY)
    for k, cap in enumerate(CAPS):
        for s in range(3):
            T = r[0, k, s] - r[:, k, s].min(0); h0 = T[1 + k * NTOY:1 + (k + 1) * NTOY]
            say(cap, SETS[s], f"T_obs {T[0]:.2f}  toys(3+1): mean {h0.mean():.2f}, p = {(h0 >= T[0]).mean():.3f}")
    say("COMPARE_DATA_DONE")
