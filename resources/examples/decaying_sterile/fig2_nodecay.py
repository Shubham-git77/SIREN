"""Fig. 2 of arXiv:2406.04401 with the decay factors removed from the OSCILLATION formula only (averaged oscillation, A = 0, B = 1); decays are kept.
nu_e -> nu_4 -> nu_e is drawn in green, as the paper appears to do.  Comparison only: decay.py is not changed.
usage: python fig2_nodecay.py dump <hc|hf> | plot      output out_paper/fig2_nodecay_<ker>.npz, out_figures/17_no_decay_in_oscillation_<ker>.png"""
import os, sys, numpy as np
os.environ["HKZ_LOWE"] = "clip"; os.environ.setdefault("MB_OSC_MISID", "0")


def dump(K):
    import hkz, mb_fit; DK = hkz.DK; P = lambda u: hkz.Params("I", 1e6, u, .003, 1., K); w = np.diff(mb_fit.E_EDGES) * 1e3; ub = hkz.MicroBooNE(); md = hkz.MiniBooNE().modes[0]; full = DK.p_osc
    def run():
        x = md.pieces(P(.05), split=True); fl = md.eng.fluxes(P(.05), parts=True); rg = md.m.intr * sum(fl[f]["dec_regen"] @ md.m.siren.Re[f] for f in (12, -12)) / np.where(md.den_e > 0, md.den_e, 1)
        p = ub.predict(P(.10), split=True)["nu_eCCFC"]; q, _ = ub.ratios(P(.10)); c = "nu_eCCFC"; ru = ub.wc.S[list(ub.wc.chans).index(c)] * (q["dec_regen"] @ ub.wc.M[c])
        return np.array([x["misid"], x["intrinsic"] - rg, x["app_osc"] + rg, x["app_dec"], x["bkg0"], x["data_e"]])[:, :10] / w[:10], np.array([p["bkg"], p["intrinsic"] - ru, p["app_osc"] + ru, p["app_dec"], p["bkg"] + p["intrinsic0"], ub.D[:26]])[:, :25] / 100
    a = run(); DK.p_osc = lambda p, s, d, A, B: full(p, s, d, 0. * A, 0. * B + 1.); b = run(); np.savez(f"out_paper/fig2_nodecay_{K}.npz", MB0=a[0], uB0=a[1], MB=b[0], uB=b[1])


def plot():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 12.5, "legend.fontsize": 10.5, "xtick.direction": "in", "ytick.direction": "in"}); np.set_printoptions(linewidth=230, suppress=True)
    Z = np.load("out_paper/fig2_check.npz"); E = {"MB": np.array([.2, .3, .375, .475, .55, .675, .8, .95, 1.1, 1.25, 1.5]), "uB": np.linspace(0, 2.5, 26)}; LAB = ["background", r"remaining $\nu_e$", "oscillation", "decay"]; COL = ["#cfcfcf", "#fa9284", "#4cae4c", "#4189bf"]
    for K in ("hc", "hf"):
        z = np.load(f"out_paper/fig2_nodecay_{K}.npz"); f, ax = plt.subplots(2, 2, figsize=(16, 9), sharex="col", gridspec_kw=dict(height_ratios=[3.2, 1], hspace=.06, wspace=.16))
        for c, q in enumerate(("MB", "uB")):
            a, b = ax[:, c]; e = E[q]; v, v0, p = z[q], z[q + "0"], Z[f"paper|{K}|{q}"]; w = np.diff(e) * 1e3; m = .5 * (e[1:] + e[:-1]); s = np.zeros(len(m)); r = np.zeros(len(m))
            for i in range(4):
                a.stairs(s + v[i], e, baseline=s, fill=True, color=COL[i], label="ours: " + LAB[i]); s = s + v[i]
            for i in range(4): r = r + p[i]; a.stairs(r, e, color="k", lw=1.7, baseline=None, label="paper: the same four layers" if i == 0 else None)
            a.stairs(v[4], e, color="k", ls="--", lw=1.4, baseline=None, label="no sterile"); a.errorbar(m, v[5], np.sqrt(np.maximum(v[5], 0) * w) / w, fmt="ko", ms=5, label="data")
            a.set_xlim(e[0], e[-1]); a.set_ylim(0, 8.6 if q == "MB" else .44); a.set_ylabel("events / MeV"); a.legend(ncol=1, framealpha=.9, edgecolor="none"); a.set_title({"MB": "MiniBooNE, $|U_{e4}|^2=0.05$", "uB": "MicroBooNE, $|U_{e4}|^2=0.10$"}[q])
            k = p[4] > .01; t = lambda h: np.where(k, 100 * (h[:4].sum(0) / np.where(k, p[4], 1) - 1), np.nan); b.axhspan(-5, 5, color="#e6efe0", zorder=0); b.axhline(0, color="#555555", lw=1)
            b.stairs(t(v0), e, color="#999999", lw=2.2, ls="--", baseline=None, label="with decay in oscillation (before)"); b.stairs(t(v), e, color="#c0392b", lw=2.6, baseline=None, label="without (this plot)"); b.set_ylim(-32, 14); b.set_ylabel("total: ours vs\npaper [%]"); b.legend(loc="lower right", ncol=2, frameon=False); b.set_xlabel("reconstructed energy [GeV]")
            print(f"\n{K} {q}: events  paper | before | without decay in osc."); [print(f"  {LAB[i]:20s} {(p[i] * w).sum():7.1f} {(v0[i] * w).sum():7.1f} {(v[i] * w).sum():7.1f}") for i in range(4)]; print("  total                %7.1f %7.1f %7.1f" % tuple((h[:4].sum(0) * w).sum() for h in (p, v0, v)))
            print("  green paper", np.round(p[2], 3), "\n  green ours ", np.round(v[2], 3), "\n  salmon ours/paper", np.round((v[1] / np.where(p[1] > 0, p[1], np.nan))[k], 3), "\n  total % before", np.round(t(v0)[k], 1), "\n  total % now   ", np.round(t(v)[k], 1))
        f.suptitle({"hc": "Fig. 2", "hf": "Helicity-flipping figure"}[K] + r" with no decay factor in the oscillation ($g=1$, $m_4=1$ keV, $|U_{\mu4}|^2=0.003$)", weight="bold", fontsize=15, y=.95); f.savefig(f"out_figures/17_no_decay_in_oscillation_{K}.png", dpi=125, bbox_inches="tight"); plt.close(f)


dump(sys.argv[2]) if sys.argv[1] == "dump" else plot()
