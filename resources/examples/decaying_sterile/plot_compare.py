"""Figures for the 3+1 vs decaying-sterile comparison (compare_data.py, compare_sbn.py). usage: python plot_compare.py"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("MB_OSC_MISID", "0"); os.environ["HKZ_LOWE"] = "clip"
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10.5,
                     "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 130, "axes.axisbelow": True})
OUT = "out_compare_plots"; os.makedirs(OUT, exist_ok=True)
J = {m: json.load(open(f"out_compare_{m}/compare_data.json")) for m in ("clip", "0")}
LAB = {"clip": "paper-style low energy (clip)", "0": "strict detector response"}
save = lambda f, n: (f.savefig(os.path.join(OUT, n), dpi=150, bbox_inches="tight"), plt.close(f), print(os.path.join(OUT, n)))


def sig_axis(a):
    a.grid(axis="y", color=GRID, lw=.8)


def fig_models():
    f, ax = plt.subplots(2, 3, figsize=(12, 6.4), sharey="row")
    for r, m in enumerate(J):
        for c, s in enumerate(("MB", "uB", "joint")):
            a = ax[r, c]; b = J[m]["best"][f"{s}|cap"]; n = J[m]["null"][s]; x = np.arange(3)
            v = [n - b[k]["chi2"] for k in ("3+1", "I", "II")]
            a.bar(x, v, width=.55, color=[BLUE, ORANGE, AQUA]); sig_axis(a)
            for i, y in enumerate(v):
                a.text(i, y + .5, f"{y:.1f}", ha="center", color=INK)
            a.set_xticks(x, ["3+1", "Model I\n(+g)", "Model II"]); a.set_ylim(0, 41)
            a.set_title({"MB": "MiniBooNE", "uB": "MicroBooNE", "joint": "Joint"}[s] + f" · {LAB[m]}", fontsize=9)
        ax[r, 0].set_ylabel(r"improvement over no sterile, $\Delta\chi^2$")
    f.suptitle(r"Best-fit improvement over no sterile neutrino ($|U_{\mu4}|^2\leq0.1$)", x=.01, ha="left"); f.tight_layout(); save(f, "data_1_model_comparison.png")


def fig_profile():
    f, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for a, cap, t in zip(ax, ("free", "cap"), (r"$|U_{\mu4}|^2$ free", r"$|U_{\mu4}|^2\leq0.1$")):
        for s, col, lab in (("MB", BLUE, "MiniBooNE"), ("uB", ORANGE, "MicroBooNE"), ("joint", AQUA, "Joint")):
            for m, ls in (("clip", "-"), ("0", "--")):
                p = J[m]["profile"]; d = {}
                for k, v in p.items():
                    q = k.split("|")
                    if q[0] == s and q[1] == cap and q[2] == "I":
                        d[float(q[3])] = min(d.get(float(q[3]), 1e9), v["chi2"])
                g = np.array(sorted(d)); y = np.array([d[i] for i in g]); a.plot(g, y - y.min(), ls, color=col, lw=2, label=lab if m == "clip" else None)
        for l, t2 in ((1, "1σ"), (3.84, "95%")):
            a.axhline(l, color="#c2c2c2", lw=1); a.text(3.52, l, t2, va="center", color=INK2, fontsize=9)
        sig_axis(a); a.set_xlabel(r"decay coupling $g_\phi$  (0 = plain 3+1)"); a.set_title(t); a.set_xlim(0, 3.5)
    ax[0].set_ylabel(r"$\Delta\chi^2$ from best $g_\phi$"); h, l = ax[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color=INK2, lw=2, ls=q) for q in ("-", "--")]; f.legend(h, l + ["clip", "strict"], fontsize=9, ncol=5, loc="upper left", bbox_to_anchor=(.04, .93))
    f.suptitle("How strongly do the data want a decay coupling? (Model I, other parameters profiled)", x=.01, ha="left"); f.tight_layout(rect=(0, 0, 1, .95)); save(f, "data_2_profile_g.png")


def toys(m):
    z = np.load(f"out_compare_{m}/compare_toys.npz"); r = z["chi2"]; n = int(z["ntoy"])
    return r[0] - r.min(0), n                          # (cap, set, 1 + 3n)


def fig_toys():
    f, ax = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for c, m in enumerate(("clip", "0")):
        T, n = toys(m)
        for r, (cap, t) in enumerate((("free", r"$|U_{\mu4}|^2$ free"), ("cap", r"$|U_{\mu4}|^2\leq0.1$"))):
            a = ax[r, c]; h0 = T[r, 2, 1 + r * n:1 + (r + 1) * n]; h1 = T[r, 2, 1 + 2 * n:]; b = np.arange(0, 9.1, .5)
            a.hist(np.clip(h0, 0, 8.9), b, color=BLUE, alpha=.55, label="toys, truth 3+1"); a.hist(np.clip(h1, 0, 8.9), b, histtype="step", lw=2, color=ORANGE, label="toys, truth Model I (decay)")
            o = T[r, 2, 0]; a.axvline(o, color=INK, lw=2); p = (np.sum(h0 >= o) + 1) / (n + 1)
            a.text(max(o + .2, .8), a.get_ylim()[1] * .8, f"data (line): T = {o:.1f}\np(3+1) = {p:.2f}", color=INK); a.set_title(f"{t} · {m if m == 'clip' else 'strict'}"); sig_axis(a)
    for a in ax[1]: a.set_xlabel(r"T = $\chi^2$(3+1) $-$ $\chi^2$(Model I), joint fit (last bin = overflow)")
    for a in ax[:, 0]: a.set_ylabel("simulated experiments")
    ax[0, 0].legend(loc="center right"); f.suptitle("Is the preference for decay significant? (simulated experiments, joint MiniBooNE + MicroBooNE)", x=.01, ha="left"); f.tight_layout(); save(f, "data_3_toys.png")


def fig_spectra():
    import hkz, mb_fit
    P = hkz.Params; mb, ub = hkz.MiniBooNE(), hkz.MicroBooNE(); f, ax = plt.subplots(1, 3, figsize=(15, 4.4)); B = J["clip"]["best"]["joint|cap"]
    ms = [("3+1", BLUE, "-"), ("I decay", ORANGE, "-"), ("II", AQUA, "-")]; e = np.array(mb_fit.E_EDGES); e2 = e.copy(); e2[-1] = 2.0; w = np.diff(e) * 1e3; x = .5 * (e2[1:] + e2[:-1])
    st = lambda a, ed, y, **k: a.step(ed, np.r_[y, y[-1]], where="post", lw=2, **k)
    for a, md, t in zip(ax, mb.modes, ("MiniBooNE, neutrino mode", "MiniBooNE, antineutrino mode")):
        m = md.m
        a.errorbar(x, m.data_e / w - m.bkg / w, np.sqrt(m.data_e) / w, fmt="o", color=INK, ms=5, label="data − background (stat. error)")
        for k, c, ls in ms:
            q = B[k]; pc = md.pieces(P(q["model"], q["dm2"], q["Ue2"], q["Um2"], q["g"])); st(a, e2, (pc[0] + pc[1] - m.bkg) / w, color=c, label=dict(zip(("3+1", "I decay", "II"), ("3+1", "Model I (decay regime)", "Model II")))[k])
        a.axhline(0, color="#c2c2c2", lw=1); a.set_title(t); a.set_xlabel(r"$E_\nu^{QE}$ [GeV] (last bin 1.5–3 drawn to 2)"); a.set_ylabel("excess events / MeV"); sig_axis(a)
    a = ax[2]; ed = np.arange(0, 2.7, .1); wc = ub.wc; nb = 26; D = wc.D[:nb]; p0 = wc.P0[:nb]; xc = .5 * (ed[1:] + ed[:-1])
    a.errorbar(xc, D - p0, np.sqrt(np.maximum(D, 1)), fmt="o", color=INK, ms=4)
    for k, c, ls in ms:
        q = B[k]; st(a, ed, ub.predict(P(q["model"], q["dm2"], q["Ue2"], q["Um2"], q["g"]))[:nb] - p0, color=c)
    a.axhline(0, color="#c2c2c2", lw=1); a.set_title(r"MicroBooNE $\nu_e$ CC, fully contained"); a.set_xlabel(r"reconstructed $E_\nu$ [GeV] (last bin = overflow)"); a.set_ylabel("excess events / bin"); sig_axis(a); ax[0].legend(fontsize=8.5)
    f.suptitle(r"Joint best fits against the data ($|U_{\mu4}|^2\leq0.1$, clip)", x=.01, ha="left"); f.tight_layout(); save(f, "data_4_spectra.png")


S = json.load(open("out_compare_sbn/compare_sbn.json")) if os.path.exists("out_compare_sbn/compare_sbn.json") else None
SETN = {"SBND": "SBND", "ICARUS_BNB": "ICARUS (BNB)", "SBN3": "SBND+µB+ICARUS (BNB)", "ALL": "All + ICARUS (NuMI)"}


def fig_sep():
    t = [n for n in S["truths"] if not n.startswith("3+1")]; f, ax = plt.subplots(1, 4, figsize=(14, 4.6), sharey=True, sharex=True); y = np.arange(len(t))[::-1]
    for a, (k, l) in zip(ax, SETN.items()):
        for u, col, dy, lb in (("0.02", "#1b64be", .19, "2% per-bin error"), ("0.05", "#84b9f3", -.19, "5% per-bin error")):
            v = [np.sqrt(S["osc_fit"][n][f"{u}|{k}"]["free"][0]) for n in t]; a.barh(y + dy, v, height=.34, color=col, label=lb)
            for i, z in zip(y, v): a.text(z + .1, i + dy, f"{z:.1f}", va="center", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=.6), zorder=4)
        a.axvline(3, color=INK2, lw=1, ls="--"); a.set_title(l); a.grid(axis="x", color=GRID, lw=.8); a.set_xlabel(r"separation, $\sqrt{\Delta\chi^2}$")
    ax[0].set_yticks(y, [n.replace("Ue2", "|Ue4|²") for n in t]); ax[0].set_xlim(0, None); ax[0].legend(fontsize=8.5, loc="lower right")
    f.suptitle("If a decaying sterile were true, how well could each detector set reject every 3+1? (dashed: 3σ)", x=.01, ha="left"); f.tight_layout(); save(f, "sbn_1_separation.png")


def fig_sbn_spec():
    z = np.load("out_compare_sbn/compare_sbn.npz"); names = list(z["names"]); n = "I g=2.5"; i = names.index(n); eb, en = z["ebins_bnb"], z["ebins_numi"]; nb, nn = len(eb) - 1, len(en) - 1
    off = {"SBND": 0, "MicroBooNE": 2 * nb, "ICARUS (BNB)": 4 * nb, "ICARUS (NuMI)": 6 * nb}; f, ax = plt.subplots(2, 4, figsize=(15, 6.2), sharey="row")
    for c, (d, o) in enumerate(off.items()):
        ed, k = (en, nn) if "NuMI" in d else (eb, nb)
        for r in (0, 1):
            s = slice(o + r * k, o + (r + 1) * k); N0 = z["N0"][s]; a = ax[r, c]; T, F = z["spec"][i][s] / N0, z["fits"][i][s] / N0; er = np.sqrt(z["spec"][i][s] + (.02 * z["spec"][i][s]) ** 2) / N0; st = lambda y: np.r_[y, y[-1]]
            a.fill_between(ed, st(T - er), st(T + er), step="post", color=ORANGE, alpha=.2, lw=0); a.step(ed, st(T), where="post", color=ORANGE, lw=2, label="truth: Model I, g=2.5"); a.step(ed, st(F), where="post", color=BLUE, lw=2, label="best 3+1 fit (all detectors)")
            a.axhline(1, color="#c2c2c2", lw=1); sig_axis(a); a.set_title(f"{d} · " + (r"$\nu_e$-like" if r == 0 else r"$\nu_\mu$ CC"))
            if r: a.set_xlabel("reconstructed energy [GeV]")
    for r in (0, 1): ax[r, 0].set_ylabel("ratio to no sterile")
    ax[0, 0].legend(fontsize=8.5); f.suptitle("Decay truth and the 3+1 that imitates it best (band: statistical + 2% per bin)", x=.01, ha="left"); f.tight_layout(); save(f, "sbn_2_spectra.png")


def fig_sbn_prof():
    f, ax = plt.subplots(1, 2, figsize=(11, 4.4)); cols = {"3+1 HKZ": BLUE, "I g=2.5": ORANGE, "I g=1": AQUA}
    for a, u in zip(ax, ("0.02", "0.05")):
        for n, c in cols.items():
            d = {0.: S["osc_fit"][n][f"{u}|ALL"]["free"][0]}
            for k, v in S["profile"].items():
                q = k.split("|")
                if q[0] == n and q[1] == u and q[2] == "ALL" and q[4] != "II": d[float(q[3])] = min(d.get(float(q[3]), 1e9), v[0])
            g = np.array(sorted(d)); y = np.array([d[i] for i in g]); a.plot(g, y, "-o", ms=5, color=c, lw=2, label="truth: " + n.replace("3+1 HKZ", "3+1 (0.18 eV²)").replace("I g", "Model I, g"))
        a.axhline(9, color=INK2, lw=1, ls="--"); a.text(3.5, 9.3, "3σ", ha="right", color=INK2); sig_axis(a); a.set_ylim(-.3, 18); a.set_xlabel(r"fitted decay coupling $g_\phi$"); a.set_title(f"{float(u):.0%} per-bin error"); a.set_xlim(0, 3.55)
    ax[0].set_ylabel(r"expected $\Delta\chi^2$"); ax[0].legend(fontsize=8.5); f.suptitle("Expected SBN measurement of the decay coupling (all four detectors, other parameters profiled)", x=.01, ha="left"); f.tight_layout(); save(f, "sbn_3_profile_g.png")


def fig_map():
    from matplotlib.colors import ListedColormap, BoundaryNorm
    z = np.load("out_compare_sbn/compare_sbn.npz"); X, Y = z["x"], z["y"]; f, ax = plt.subplots(2, 2, figsize=(11, 8.6), sharex=True, sharey=True, layout="constrained"); lv = [0, 1, 2, 3, 5, 7, 100]
    cm = ListedColormap(["#f4f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#257de0", "#0f4a96"]); q = np.load("out_clip/scan_fig3a.npz", allow_pickle=True); mb = q["MB"] - np.nanmin(q["MB"])
    for r, k in enumerate(("SBN3", "ALL")):
        for c, u in enumerate((.02, .05)):
            a = ax[r, c]; D = np.sqrt(np.maximum(z["D"][:, :, c, list(z["sets"]).index(k)], 0)); h = a.contourf(X, Y, np.clip(D, 0, 99), levels=lv, cmap=cm, norm=BoundaryNorm(lv, 6))
            a.contour(X, Y, D, [3], colors=[INK], linewidths=1.5); a.contour(q["x"], q["y"], mb, [6.18, 11.83], colors=[ORANGE], linewidths=2, linestyles=["-", "--"])
            a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(X[0], X[-1]); a.set_ylim(Y[0], Y[-1]); a.set_title(f"{SETN[k]} · {u:.0%} per-bin error")
            if r: a.set_xlabel(r"true $|U_{\mu4}|^2$")
            if not c: a.set_ylabel(r"true $\Delta m^2_{41}$ [eV²]")
    cb = f.colorbar(h, ax=ax, ticks=[0, 1, 2, 3, 5, 7]); cb.set_label(r"separation from the best 3+1, $\sqrt{\Delta\chi^2}$", color=INK2)
    ax[0, 0].legend([plt.Line2D([], [], color=INK, lw=1.5)] + [plt.Line2D([], [], color=ORANGE, lw=2, ls=s) for s in ("-", "--")], ["3σ separation", "MiniBooNE 2σ region", "MiniBooNE 3σ region"], fontsize=8.5, loc="lower left")
    f.suptitle(r"Where could SBN tell Model I ($g_\phi=2.5$, $|U_{e4}|^2=0.05$) from any 3+1?", x=.01, ha="left"); save(f, "sbn_4_map.png")


if __name__ == "__main__":
    for n in sys.argv[1:] or ["models", "profile", "toys", "spectra", "sep", "sbn_spec", "sbn_prof", "map"]:
        globals()["fig_" + n]()
