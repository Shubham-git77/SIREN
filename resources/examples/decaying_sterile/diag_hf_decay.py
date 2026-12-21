"""Why is our helicity-flipping decay layer larger than the paper's?  Replace only the parent->daughter energy matrix and compare the blue layer with the v1 figure.
exact : analytic bin integral (hc 2x, hf 2(1-x)), daughters below the first bin added to it ('clip')     drop : the same, those daughters lost
eq    : the discretised matrices left as comments in the arXiv source (main.tex), grid origin E0:  hc (E_{j+1}^2-E_j^2)/((E_i+E0)(E_{i+1}-E0)),
        hf (E_i+E_{i+1}-E_j-E_{j+1})(E_{j+1}-E_j)/((E_{i+1}-E0)(E_i-E0)) -> zero for i = j"""
import os, sys, numpy as np
os.environ["HKZ_LOWE"] = "clip"; os.environ["MB_OSC_MISID"] = "0"
import hkz, mb_fit
np.set_printoptions(linewidth=230, suppress=True, precision=3)
Z = np.load("out_paper/fig2_check.npz"); md = hkz.MiniBooNE().modes[0]; ub = hkz.MicroBooNE(); wM = np.diff(mb_fit.E_EDGES)[:10] * 1e3; c = "nu_eCCFC"; S = ub.wc.S[list(ub.wc.chans).index(c)]
Ef = md.eng.E; Ec = .5 * (Ef[1:] + Ef[:-1]); mu_u = ub.eng.Phi0[14] + ub.eng.Phi0[-14]


def matrix(e, ker, kind, nsub=40):
    lo, hi = e[:-1], e[1:]; n = len(lo)
    if kind == "eq":
        E0 = e[0]; i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij"); up = j <= i
        if ker == "hc": return np.where(up, (hi[j] ** 2 - lo[j] ** 2) / ((lo[i] + E0) * (hi[i] - E0) + 1e-300), 0)
        d = (hi[i] - E0) * (lo[i] - E0); return np.where(up & (d > 0), (lo[i] + hi[i] - lo[j] - hi[j]) * (hi[j] - lo[j]) / np.where(d > 0, d, 1), 0)
    F = (lambda x: x * x) if ker == "hc" else (lambda x: 2 * x - x * x); K = 0
    for s in range(nsub):
        E4 = lo + (s + .5) / nsub * (hi - lo); K = K + (F(np.clip(hi[None] / E4[:, None], 0, 1)) - F(np.clip(lo[None] / E4[:, None], 0, 1))) / nsub
    if kind == "exact": K[:, 0] += 1 - K.sum(1)
    return K


def blue(ker, kind, E0, dE):
    e = np.arange(E0, 5.0001 + dE, dE); k = np.digitize(Ec, e) - 1; ok = (k >= 0) & (k < len(e) - 1); reb = lambda v: np.bincount(k[ok], v[ok], len(e) - 1); K = matrix(e, ker, kind); out = []
    phi = reb(md.phimu0); FO = np.zeros((len(e) - 1, md.FO.shape[1])); np.add.at(FO, k[ok], md.FO[ok])
    for q, U in (("MB", .05), ("uB", .10)):
        p = hkz.Params("I", 1e6, U, .003, 1., ker); r = p.U["mu"] * p.f["e"] * np.where(phi > 0, (phi @ K) / np.maximum(phi, 1e-300), 0)
        if q == "MB": out.append((r @ FO)[:10] / wM)
        else:
            rf = np.zeros(len(Ec)); rf[ok] = r[k[ok]]; a = ub._reb(rf * mu_u); out.append(S[:25] * ((np.where(ub.e0 > 0, a / np.maximum(ub.e0, 1e-300), 0) @ ub.wc.M[c])[:25]) / 100)
    return out


if __name__ == "__main__":
    P = {(k, q): Z[f"paper|{k}|{q}"][3] for k in ("hc", "hf") for q in ("MB", "uB")}; res = []
    dist = lambda a, b: np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()) * 100
    for kind in ("exact", "drop", "eq"):
        for E0 in (0., .05, .1, .15, .2):
            for dE in (.025, .05, .075, .1, .125, .15, .2, .25, .3):
                b = {k: blue(k, kind, E0, dE) for k in ("hc", "hf")}; res.append((*[dist(b[k][i], P[k, q]) for k in ("hc", "hf") for i, q in enumerate(("MB", "uB"))], kind, E0, dE))
    print("rms difference from the paper's blue layer [%]: hc MB, hc uB, hf MB, hf uB")
    for lab, key in (("best hf MB", lambda r: r[2]), ("best MB hc+hf", lambda r: r[0] + r[2]), ("best all four", lambda r: sum(r[:4]))):
        print(lab); [print("   %5.1f %5.1f %5.1f %5.1f  %-5s E0=%.2f dE=%.3f" % r) for r in sorted(res, key=key)[:6]]
    print("reference"); [print("   %5.1f %5.1f %5.1f %5.1f  %-5s E0=%.2f dE=%.3f" % r) for r in res if (r[4], r[5], r[6]) in (("exact", .2, .1), ("drop", .2, .1), ("eq", .2, .1), ("eq", 0., .1), ("eq", .2, .05))]
    def show(kind, E0, dE):
        for k in ("hc", "hf"):
            for i, q in enumerate(("MB", "uB")): b = blue(k, kind, E0, dE)[i]; print(f"{kind} E0={E0} dE={dE} {k} {q}\n   ours ", b, "\n   paper", P[k, q])
    show("exact", .2, .1); b = sorted(res, key=lambda r: r[0] + r[2])[0]; show(*b[4:])
