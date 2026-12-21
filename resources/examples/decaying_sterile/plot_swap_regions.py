"""-> out_figures/11_swap_regions.png, 12_swap_events.png (swap_regions.py, swap_test.py)"""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 12.5, "legend.fontsize": 11, "legend.frameon": False, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
BLUE, LIGHT = "#2f78c4", "#b5d3f2"; COL = {"osc": "#d95f02", "I": "#2f78c4", "II": "#1b8a3a"}; STY = {"osc": "-", "I": "--", "II": "-."}
M = ["osc", "I", "II"]; NAME = {"osc": "3+1", "I": "Model I", "II": "Model II"}; z = np.load("out_swap/regions.npz"); R = json.load(open("out_swap/swap.json")); x = z["x"]
f, ax = plt.subplots(3, 3, figsize=(15.5, 15))
for i, t in enumerate(M):
    for j, m in enumerate(M):
        a = ax[i, j]; y = z[f"y|{m}"]; D = z[f"D|{m}"][:, :, i, 0]; l = np.minimum(z[f"lim|{m}"], x[-1]); ok = x[None] < z[f"lim|{m}"][:, None]
        a.contourf(x, y, D, [-1, 6.18, 11.83], colors=[BLUE, LIGHT]); a.fill_betweenx(y, l, x[-1], color="w", alpha=.65, lw=0, zorder=3); a.fill_betweenx(y, l, x[-1], facecolor="none", edgecolor="#888888", hatch="///", lw=0, alpha=.4, zorder=3); a.plot(l, y, color="#555555", lw=1.8, zorder=4)
        q = np.where(ok, D, np.inf); k = np.unravel_index(q.argmin(), q.shape); n = [(q < c).sum() for c in (6.18, 11.83)]; print(f"true {t} fit {m}: allowed min {q.min():.2f} at dm2 {y[k[0]]:.3g} Um2 {x[k[1]]:.3g}; points in 2s, 3s {n}")
        if t == m: b = R["truths"][f"MB|{t}"]; a.plot(b["Um2"], b["dm2"], "*", ms=21, color="#ffd400", mec="k", zorder=6)
        elif n[1] == 0: a.text(.05, .06, "only in the excluded area", transform=a.transAxes, fontsize=13, weight="bold", color="#b30000", zorder=7)
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(x[0], x[-1]); a.set_ylim(y[0], y[-1])
        if i == 0: a.set_title({"osc": "Fit with 3+1", "I": "Fit with Model I ($g=2.5$)", "II": "Fit with Model II"}[m], fontsize=15)
        if i == 2: a.set_xlabel(r"$|U_{\mu4}|^2$")
    ax[i, 0].set_ylabel(f"Fake data from {NAME[t]}\n\n" + r"$\Delta m^2_{41}$ [eV$^2$]", fontsize=14)
p = lambda **k: plt.Rectangle((0, 0), 1, 1, **k)
f.legend([p(fc=BLUE), p(fc=LIGHT), p(fc="w", ec="#888888", hatch="///"), plt.Line2D([], [], marker="*", ls="", ms=17, color="#ffd400", mec="k")], ["reproduces the fake data within 2σ", "within 3σ", "excluded by other experiments", "point used to make the fake data"], loc="lower center", ncol=4, fontsize=12.5)
f.suptitle("Which model can reproduce the fake SBND + MicroBooNE + ICARUS data?", weight="bold", fontsize=17); f.tight_layout(rect=(0, .03, 1, 1)); f.savefig("out_figures/11_swap_regions.png", dpi=130); plt.close(f)

z = np.load("out_swap/swap_spectra.npz"); e = z["ebins"]; n = len(e) - 1; c = .5 * (e[1:] + e[:-1]); N0 = z["N0"]; f, ax = plt.subplots(2, 2, figsize=(13.5, 10), sharex=True)
for i, t in enumerate(("I", "II")):
    for j, (d, o) in enumerate((("SBND", 0), ("ICARUS", 4 * n))):
        a = ax[i, j]; s = slice(o, o + n); y = z[f"true|MB|{t}"][s]; a.stairs(y - N0[s], e, fill=True, color="#d9d9d9"); a.errorbar(c, y - N0[s], np.sqrt(y), fmt="ko", ms=6, capsize=2, zorder=5, label=f"fake data: {NAME[t]}")
        for m in M:
            if m != t: v = z[f"fit|MB|{t}|{m}"][s]; a.stairs(v - N0[s], e, color=COL[m], ls=STY[m], lw=2.8, label=f"best fit with {NAME[m]}", baseline=None); print(t, d, m, "excess below 1 GeV: true %.0f fit %.0f" % ((y - N0[s])[:4].sum(), (v - N0[s])[:4].sum()))
        a.axhline(0, color="#555555", lw=1); a.set_xlim(.2, 3); a.set_title(f"{d}, {NAME[t]} is true", fontsize=14); a.legend(loc="upper right")
        if i: a.set_xlabel("reconstructed energy [GeV]")
        if not j: a.set_ylabel(r"extra $\nu_e$-like events per bin")
f.suptitle("Extra electron-like events: decay is true, other models fitted", weight="bold", fontsize=16); f.tight_layout(); f.savefig("out_figures/12_swap_events.png", dpi=130)
