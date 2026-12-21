"""3+1 vs decaying sterile (Models I, II) side by side, in the usual form: event spectra and allowed regions.
Every model is taken at ITS OWN MiniBooNE best fit (|Umu4|^2 <= 0.1) and that same point is carried to MicroBooNE and SBN.
Model I: its overall best fit is oscillation-like and looks like 3+1, so the best fit with dm2 > 20 eV^2 is drawn (decay-dominated).
usage: python plot_models.py [mb ub regions sbn mimic]     output: out_figures/
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("MB_OSC_MISID", "0"); os.environ["HKZ_LOWE"] = "clip"
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import hkz, mb_fit, sensitivity as SE
P = hkz.Params; OUT = "out_figures"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "legend.fontsize": 9, "legend.frameon": False, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
B = json.load(open("out_compare_clip/compare_data.json")); J = dict(B["best"]["MB|cap"])
J["I decay"] = min((v for k, v in B["profile"].items() if k.startswith("MB|cap|I|") and k.endswith("|dec") and v["g"] > 0 and v["dm2"] > 20), key=lambda v: v["chi2"])
MOD = [("3+1", "3+1 oscillation", "#257de0"), ("I decay", "Model I (visible decay)", "#f47230"), ("II", "Model II (visible decay)", "#00a07f")]
PT = {k: P(J[k]["model"], J[k]["dm2"], J[k]["Ue2"], J[k]["Um2"], J[k]["g"]) for k, _, _ in MOD}
GREY, SALMON, DEC, OSC = "#cfcfcf", "#f6a99b", "#4c8fd0", "#5cb85c"


def sci(v):
    if v < 1e-5: return "0"
    if 1e-3 <= v < 1e4: return f"{v:.2g}" if v < 100 else f"{v:.0f}"
    e = int(np.floor(np.log10(v))); return rf"{v / 10 ** e:.1f}\times10^{{{e}}}"


def par(k):
    j = J[k]; s = rf"$\Delta m^2={sci(j['dm2'])}$ eV$^2$, $|U_{{e4}}|^2={sci(j['Ue2'])}$, $|U_{{\mu4}}|^2={sci(j['Um2'])}$"
    return s + (rf", $g={j['g']:.1f}$" if k == "I decay" else "")


def stack(a, e, w, parts, tot0, D, err, unit):
    b = np.zeros(len(w))
    for lab, v, c in parts:
        a.bar(e[:-1], v / w, width=np.diff(e), bottom=b, align="edge", color=c, label=lab); b = b + v / w
    st = lambda y: np.r_[y, y[-1]]
    a.fill_between(e, st(b - err / w), st(b + err / w), step="post", facecolor="none", edgecolor="#555555", hatch="////", lw=0, label="uncertainty on prediction")
    a.step(e, st(tot0 / w), where="post", color="k", ls="--", lw=1.4, label="no sterile neutrino")
    a.errorbar(.5 * (e[1:] + e[:-1]), D / w, np.sqrt(np.maximum(D, 1)) / w, fmt="ko", ms=4.5, label="data", zorder=5); a.set_ylabel(unit); a.set_xlim(e[0], e[-1])


def save(f, n):
    f.savefig(f"{OUT}/{n}", dpi=150, bbox_inches="tight"); plt.close(f); print(f"{OUT}/{n}")


def fig_mb():
    mb = hkz.MiniBooNE(); b = mb.base; f, ax = plt.subplots(2, 3, figsize=(15, 8.6), sharex=True, sharey="row"); e = np.array(mb_fit.E_EDGES)[:-1]; n = len(e) - 1; w = np.diff(e) * 1e3
    for c, (k, name, _) in enumerate(MOD):
        parts = [md.pieces(PT[k]) for md in mb.modes]; p = np.concatenate([np.concatenate(x[:3]) for x in parts]); er = np.sqrt(np.diag(b.K @ (b.F * np.outer(p, p)) @ b.K.T)); half = len(er) // 2
        for r, md in enumerate(mb.modes):
            x = md.pieces(PT[k], split=True); a = ax[r, c]
            stack(a, e, w, [("mis-ID background", x["misid"][:n], GREY), (r"intrinsic $\nu_e$", x["intrinsic"][:n], SALMON), (r"$\nu_\mu\to\nu_4\to\nu_e$ (decay)", x["app_dec"][:n], DEC), (r"$\nu_\mu\to\nu_e$ (oscillation)", x["app_osc"][:n], OSC)],
                  x["bkg0"][:n], x["data_e"][:n], er[r * half:r * half + n], "events / MeV")
            a.text(.97, .95, ("neutrino mode" if r == 0 else "antineutrino mode"), transform=a.transAxes, ha="right", va="top", weight="bold"); ex = x["data_e"][:n].sum() - x["bkg0"][:n].sum()
            a.text(.97, .87, f"excess: data {ex:.0f}, model {(x['app_dec'] + x['app_osc'] + x['intrinsic'] + x['misid'] - x['bkg0'])[:n].sum():.0f}", transform=a.transAxes, ha="right", va="top", fontsize=9.5)
        ax[0, c].set_title(f"{name}\n{par(k)}\n" + rf"$\Delta\chi^2={J[k]['chi2'] - B['null']['MB']:.1f}$ vs no sterile", fontsize=10.5); ax[1, c].set_xlabel(r"reconstructed $E_\nu^{QE}$ [GeV]")
    ax[0, 0].set_ylim(0, 8.3); ax[1, 0].set_ylim(0, 1.5)
    for r in (0, 1):
        for c in (1, 2): ax[r, c].set_ylabel("")
    ax[0, 0].legend(loc="center right", bbox_to_anchor=(1, .58)); f.suptitle("MiniBooNE: best fit of each model to the electron-like excess", weight="bold"); f.tight_layout(); save(f, "1_miniboone_spectra.png")


def fig_ub():
    ub = hkz.MicroBooNE(); f, ax = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True); e = np.arange(0, 2.5001, .1); n = 25; w = np.diff(e) * 1e3; n0 = ub.chi2_null()
    for a, (k, name, _) in zip(ax, MOD):
        x = ub.predict(PT[k], split=True)["nu_eCCFC"]; t = ub.predict(PT[k])
        stack(a, e, w, [(r"non-$\nu_e$ background", x["bkg"][:n], GREY), (r"intrinsic $\nu_e$", x["intrinsic"][:n], SALMON), (r"$\nu_\mu\to\nu_4\to\nu_e$ (decay)", x["app_dec"][:n], DEC), (r"$\nu_\mu\to\nu_e$ (oscillation)", x["app_osc"][:n], OSC)],
              (x["bkg"] + x["intrinsic0"])[:n], ub.D[:n], (np.sqrt(np.diag(ub.F)) * t)[:n], "events / MeV")
        a.set_title(f"{name}\n{par(k)}\n" + rf"$\Delta\chi^2=+{ub.chi2(PT[k]) - n0:.1f}$ vs no sterile (disfavoured)", fontsize=10.5); a.set_xlabel(r"reconstructed $E_\nu$ [GeV]")
        a.text(.97, .95, f"events: data {ub.D[:n].sum():.0f}, model {t[:n].sum():.0f}", transform=a.transAxes, ha="right", va="top", fontsize=9.5)
    for a in ax[1:]: a.set_ylabel("")
    ax[0].set_ylim(0, .72); ax[0].legend(loc="upper left", ncol=2, fontsize=8, bbox_to_anchor=(0, .91)); f.suptitle(r"MicroBooNE $\nu_e$ CC (fully contained): the same three MiniBooNE best fits", weight="bold"); f.tight_layout(); save(f, "2_microboone_spectra.png")


def fig_regions():
    S = [("fig5_0", r"3+1 oscillation ($g=0$), $|U_{e4}|^2=0.05$"), ("fig3a", r"Model I, $g=2.5$, $|U_{e4}|^2=0.05$"), ("fig4", r"Model II, $g_e=10^{-3}$, $|U_{e4}|^2=0$")]
    f, ax = plt.subplots(2, 3, figsize=(16, 11), sharex=True); L2, L3 = 6.18, 11.83; l = plt.Line2D; r = plt.Rectangle
    for c, (n, t) in enumerate(S):
        z = np.load(f"out_clip_v2/scan_{n}.npz"); x, y = z["x"], z["y"]; m = z["MB"] - np.nanmin(z["MB"]); u = z["uB"] - np.nanmin(z["uB"])
        for q in (0, 1):
            a = ax[q, c]; F, lim, col = (u, L3, "#8c8c8c") if q == 0 else (z["SBN3"], L3, "#e6209b")
            a.contourf(x, y, F, [lim, np.inf], colors=[col], alpha=.16); a.contourf(x, y, m, [0, L2, L3], colors=["#2f78c4", "#9cc5ee"], alpha=.85); a.contour(x, y, F, [lim], colors="k" if q == 0 else col, linewidths=2.2)
            if q:
                for k, cc, ls in (("SBND", "#d62728", "--"), ("ICARUS_BNB", "#7b3fb5", ":")): a.contour(x, y, z[k], [L3], colors=cc, linewidths=2, linestyles=ls)
            a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(2e-4, .25); a.set_ylim(.05 if c < 2 else 1e4, 2e4 if c < 2 else 1e9)
        ax[0, c].set_title(t); ax[1, c].set_xlabel(r"$|U_{\mu4}|^2$")
    mbh = [r((0, 0), 1, 1, fc="#2f78c4"), r((0, 0), 1, 1, fc="#9cc5ee")]; mbl = ["MiniBooNE allowed, 2σ", "MiniBooNE allowed, 3σ"]
    ax[0, 0].legend(mbh + [r((0, 0), 1, 1, fc="#e6e6e6", ec="k", lw=2)], mbl + ["excluded by MicroBooNE data, 3σ"], loc="lower left")
    ax[1, 0].legend([r((0, 0), 1, 1, fc="#fbd9ee", ec="#e6209b", lw=2), l([], [], color="#d62728", lw=2, ls="--"), l([], [], color="#7b3fb5", lw=2, ls=":")], ["3σ reach, all three detectors combined", "3σ reach, SBND alone", "3σ reach, ICARUS alone"], loc="lower left")
    ax[0, 0].set_ylabel(r"$\Delta m^2_{41}$ [eV$^2$]"); ax[1, 0].set_ylabel(r"$\Delta m^2_{41}$ [eV$^2$]")
    f.suptitle("Where each model explains MiniBooNE", weight="bold", fontsize=15); f.tight_layout(h_pad=4.5, rect=(0, 0, 1, .975))
    for q, t in ((0, "Existing data: what MicroBooNE has already excluded"), (1, "Forecast: what SBND, MicroBooNE and ICARUS could exclude, fitted together")):
        f.text(.5, ax[q, 0].get_position().y1 + (.028 if q == 0 else .012), t, ha="center", weight="bold", fontsize=12.5); save(f, "3_allowed_regions.png")


def fig_sbn():
    D = ["SBND", "MicroBooNE", "ICARUS_BNB"]; s = hkz.SBN(D); f, ax = plt.subplots(2, 3, figsize=(15, 7.6), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1], hspace=.06)); st = lambda y: np.r_[y, y[-1]]
    for c, d in enumerate(D):
        det = s.dets[d]; e = det.ebins; w = np.diff(e) * 1e3; n0 = s.nulls[d]; ext = SE.external(d, det); a, q = ax[:, c]; b = np.zeros(len(w))
        for lab, v, col in ((r"dirt + cosmics", ext, "#9a9a9a"), (r"$\nu_\mu$ mis-ID", n0["numu_gamma"], "#b9b9b9"), (r"NC $\gamma$ mis-ID", n0["nc_gamma"], "#dcdcdc"), (r"intrinsic $\nu_e$", n0["nue_cc"], SALMON)):
            a.bar(e[:-1], v / w, width=np.diff(e), bottom=b, align="edge", color=col, label=lab); b = b + v / w
        T0 = b * w; er = np.sqrt(T0 + (.02 * T0) ** 2); q.fill_between(e, st(1 - er / T0), st(1 + er / T0), step="post", color="#d9d9d9", label="stat. + 2% per bin")
        for k, name, col in MOD:
            x = s.pred(d, PT[k]); T = x["nue_cc"] + x["nc_gamma"] + x["numu_gamma"] + ext; a.step(e, st(T / w), where="post", color=col, lw=2.2, label=name); q.step(e, st(T / T0), where="post", color=col, lw=2.2)
            print(d, k, f"nue-like {T0.sum():.0f} -> {T.sum():.0f}, numu {n0['numu_cc'].sum():.0f} -> {x['numu_cc'].sum():.0f}")
        q.axhline(1, color="k", lw=1, ls="--"); q.set_ylim(.85, 1.42); a.set_xlim(e[0], e[-1]); a.set_ylim(0, 1.32 * b.max()); q.set_xlabel("reconstructed energy [GeV]")
        nm = {"SBND": "SBND, 110 m", "MicroBooNE": "MicroBooNE, 470 m", "ICARUS_BNB": "ICARUS, 600 m"}[d]; a.set_title(rf"{nm}, {det.cfg['pot'] / 1e20:.2f}$\times10^{{20}}$ POT")
    ax[0, 0].set_ylabel(r"$\nu_e$-like events / MeV"); ax[1, 0].set_ylabel("ratio to\nno sterile"); ax[0, 2].legend(loc="upper right", fontsize=8.5); ax[1, 0].legend(loc="upper right")
    f.suptitle("SBN prediction (BNB): what each model would look like at its MiniBooNE best fit", weight="bold"); save(f, "4_sbn_spectra.png")


def fig_mimic():
    z = np.load("out_compare_sbn/compare_sbn.npz"); S = json.load(open("out_compare_sbn/compare_sbn.json")); i = list(z["names"]).index("I g=2.5"); e = z["ebins_bnb"]; nb = len(e) - 1; w = np.diff(e) * 1e3; o = S["osc_fit"]["I g=2.5"]
    s = hkz.SBN(["SBND", "MicroBooNE", "ICARUS_BNB"]); st = lambda y: np.r_[y, y[-1]]; f, ax = plt.subplots(2, 3, figsize=(15, 7.6), sharex=True); xc = .5 * (e[1:] + e[:-1])
    b3 = o["0.02|SBN3"]["free"]; q3 = P("osc", *b3[1:]); q1 = {d: P("osc", *o[f"0.02|{d}"]["free"][1:]) for d in ("SBND", "ICARUS_BNB")}
    for c, (d, nm) in enumerate((("SBND", "SBND"), ("MicroBooNE", "MicroBooNE"), ("ICARUS_BNB", "ICARUS (BNB)"))):
        N0 = SE.samples(s.nulls[d]); T = z["spec"][i][c * 2 * nb:(c + 1) * 2 * nb]; F3 = SE.samples(s.pred(d, q3)); F1 = SE.samples(s.pred(d, q1[d])) if d in q1 else None; ext = np.r_[SE.external(d, s.dets[d]), np.zeros(nb)]
        for r in (0, 1):
            m = slice(r * nb, (r + 1) * nb); a = ax[r, c]; er = np.sqrt(T + ext + (.02 * (T + ext)) ** 2)[m]
            a.axhline(0, color="k", lw=.8, ls="--"); a.errorbar(xc, (T - N0)[m] / w, er / w, fmt="ko", ms=4.5, label="simulated truth: Model I, $g=2.5$")
            if F1 is not None: a.step(e, st((F1 - N0)[m] / w), where="post", color="#8ab8ee", lw=2, ls="--", label="best 3+1, this detector alone")
            a.step(e, st((F3 - N0)[m] / w), where="post", color="#1b64be", lw=2.2, label="best 3+1, all three together")
        ax[0, c].set_title(nm); ax[1, c].set_xlabel("reconstructed energy [GeV]"); ax[1, c].set_xlim(e[0], e[-1])
    ax[0, 0].set_ylabel(r"$\nu_e$-like: change in events / MeV"); ax[1, 0].set_ylabel(r"$\nu_\mu$ CC: change in events / MeV"); ax[0, 0].legend(loc="upper right")
    f.suptitle(rf"Can a 3+1 imitate the decay signal? One detector: yes.  All three together: disfavoured at about {b3[0] ** .5:.1f}σ (2% per-bin error)", weight="bold"); f.tight_layout(); save(f, "5_decay_vs_3plus1_sbn.png")


if __name__ == "__main__":
    for n in sys.argv[1:] or ["mb", "ub", "regions", "sbn", "mimic"]: globals()["fig_" + n]()
