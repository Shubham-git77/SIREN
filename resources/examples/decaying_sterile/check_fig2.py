"""Bin-by-bin check of fig2_spectra.py against the vector figures of arXiv:2406.04401v1 (Fig. 2 = hc, helicity-flip appendix figure = hf).
usage: python check_fig2.py dump <out.npz>   (env KERNEL, HKZ_LOWE, UB_APP_FROM)  |  python check_fig2.py compare <dir of v1 source> <dir of npz>"""
import os, sys, numpy as np
KEYS = ["background (grey)", "nu_e disapp. (salmon)", "osc. app. (green)", "decay app. (blue)", "total", "no-sterile (dashed)", "data"]


def dump(fn):
    import hkz, mb_fit; K = os.environ.get("KERNEL", "hc"); P = lambda u: hkz.Params("I", 1e6, u, .003, 1., K)
    md = hkz.MiniBooNE().modes[0]; x = md.pieces(P(.05), split=True); w = np.diff(mb_fit.E_EDGES) * 1e3; ub = hkz.MicroBooNE(); p = ub.predict(P(.10), split=True)["nu_eCCFC"]
    a = np.array([x["misid"], x["intrinsic"], x["app_osc"], x["app_dec"], x["misid"] + x["intrinsic"] + x["app_osc"] + x["app_dec"], x["bkg0"], x["data_e"]]) / w
    b = np.array([p["bkg"], p["intrinsic"], p["app_osc"], p["app_dec"], p["bkg"] + p["intrinsic"] + p["app_osc"] + p["app_dec"], p["bkg"] + p["intrinsic0"], ub.D[:26]]) / 100
    fl = md.eng.fluxes(P(.05), parts=True); rg = md.m.intr * sum(fl[f]["dec_regen"] @ md.m.siren.Re[f] for f in (12, -12)) / np.where(md.den_e > 0, md.den_e, 1)      # nu_e -> nu_4 -> nu_e, part of x["intrinsic"]
    q, _ = ub.ratios(P(.10)); c = "nu_eCCFC"; ru = ub.wc.S[list(ub.wc.chans).index(c)] * (q["dec_regen"] @ ub.wc.M[c])
    np.savez(fn, rMB=(rg / w)[:10], ruB=(ru / 100)[:25], MB=a[:, :10], uB=b[:, :25])


def paper(fn, e, y0, y1, v1):
    """Heights read from the vector paths. Stack order in the paper: grey, salmon, green, blue (cumulative polygons)."""
    import fitz
    p = fitz.open(fn)[0]; x0, x1 = 51.32, 276.57; X = x0 + (.5 * (e[1:] + e[:-1]) - e[0]) / (e[-1] - e[0]) * (x1 - x0); val = lambda y: (y0 - y) / (y0 - y1) * v1
    col = {(.83, .83, .83): 0, (1., .85, .73): 1, (.56, .93, .56): 2, (.53, .81, .98): 3}; C = np.full((4, len(X)), np.nan); D = np.full(len(X), np.nan); N = np.full(len(X), np.nan)
    def top(d): 
        o = np.full(len(X), np.nan)
        for it in d["items"]:
            if it[0] == "l" and abs(it[1].y - it[2].y) < .01:
                l, r = sorted((it[1].x, it[2].x)); k = (X > l) & (X < r) & (r - l > .95 * (e[1:] - e[:-1]) / (e[-1] - e[0]) * (x1 - x0)) & (r - l < 1.6 * (e[1:] - e[:-1]) / (e[-1] - e[0]) * (x1 - x0)); o[k] = np.fmin(o[k], it[1].y)
        return o
    for d in p.get_drawings():
        f = d.get("fill"); n = len(d["items"])
        if f and n > 20: C[col[tuple(round(v, 2) for v in f)]] = top(d)
        elif not f and n > 15: N = top(d)
        elif not f and n == 1 and d["items"][0][0] == "l" and abs(d["rect"].y0 - d["rect"].y1) < .01 and d["rect"].width < 60: D = np.fmin(D, top(d))
    C = np.where(np.isnan(C), 0, val(C)); part = np.diff(np.r_[np.zeros((1, len(X))), C], axis=0); return np.vstack([part, C[3], val(N), val(D)])


if __name__ == "__main__":
    if sys.argv[1] == "dump": dump(sys.argv[2]); sys.exit()
    src, d = sys.argv[2:]; EM = np.array([.2, .3, .375, .475, .55, .675, .8, .95, 1.1, 1.25, 1.5]); EU = np.linspace(0, 2.5, 26); np.set_printoptions(linewidth=220, suppress=True); O = {}
    for ker, fm, fu in (("hc", "Mini_app_decay_vs_osc", "Micro_app_dec_vs_osc_FC"), ("hf", "Mini_app_decay_vs_osc_flipping", "Micro_app_dec_vs_osc_HF_FC")):
        R = {"MB": paper(f"{src}/{fm}.pdf", EM, 166.92, 15.9, 8.), "uB": paper(f"{src}/{fu}.pdf", EU, 166.92, 15.9, .5)}; w = {"MB": np.diff(EM) * 1e3, "uB": np.full(25, 100.)}
        for q in ("MB", "uB"):
            O[f"paper|{ker}|{q}"] = R[q]; print(f"\n######## {ker} {q}"); fmt = "%.2f" if q == "MB" else "%.3f"
            for i, k in enumerate(KEYS):
                print(f"{k:22s} paper  ", " ".join(fmt % v for v in R[q][i]), "| events %.1f" % (R[q][i] * w[q]).sum())
                for m in ("strict", "clip", "paperlike"):
                    a = np.load(f"{d}/{m}_{ker}.npz")[q]; O[f"{m}|{ker}|{q}"] = a
                    if m == "strict" or np.abs(a[i] - np.load(f"{d}/strict_{ker}.npz")[q][i]).max() > 1e-6: print(f"{'':12s}ours {m:10s}", " ".join(fmt % v for v in a[i]), "| events %.1f" % (a[i] * w[q]).sum())
    print("\nREGENERATION TEST: salmon without regeneration, green with it (and with twice the oscillation term)")
    for ker in ("hc", "hf"):
        for q in ("MB", "uB"):
            z = np.load(f"{d}/strict_{ker}.npz"); a, g, R = z[q], z["r" + q], O[f"paper|{ker}|{q}"]; fmt = "%.2f" if q == "MB" else "%.3f"; i0p, i0o = R[5] - R[0], a[5] - a[0]; k = i0o > .1 * i0o.max()
            for lab, v in (("salmon/unosc paper", R[1] / i0p), ("  ours, all", a[1] / i0o), ("  ours, no regen.", (a[1] - g) / i0o)): print(ker, q, f"{lab:22s}", " ".join("%.3f" % t for t in v[k]))
            for lab, v in (("green paper", R[2]), ("  ours osc", a[2]), ("  ours osc+regen", a[2] + g), ("  ours 2 osc+regen", 2 * a[2] + g)): print(ker, q, f"{lab:22s}", " ".join(fmt % t for t in v))
    for ker in ("hc", "hf"):
        for q in ("MB", "uB"):
            for m in ("strict", "clip"): t = O[f"{m}|{ker}|{q}"][4] / O[f"paper|{ker}|{q}"][4] - 1; t = t[np.isfinite(t) & (O[f"paper|{ker}|{q}"][4] > .01)]; print("total ours/paper-1 [%]", ker, q, m, np.round(100 * t, 1), "rms %.1f" % (100 * np.sqrt((t ** 2).mean())))
    np.savez(f"{d}/all.npz", **O)
