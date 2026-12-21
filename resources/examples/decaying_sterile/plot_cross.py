"""-> out_figures/13_cross_values_spectra.png, 14_cross_values_likelihood.png (real data; from cross_values.py)"""
import os; os.environ.setdefault("MB_OSC_MISID", "0")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, hkz, mb_fit
plt.rcParams.update({"font.size": 12.5, "legend.fontsize": 11, "legend.frameon": False, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
z = np.load("out_swap/cross.npz"); M = ["osc", "I", "II"]; NAME = {"osc": "3+1", "I": "Model I", "II": "Model II"}; COL = {"osc": "#d95f02", "I": "#2f78c4", "II": "#1b8a3a"}; STY = {"osc": "-", "I": "--", "II": "-."}
e = np.array(mb_fit.E_EDGES)[:-1]; n = len(e) - 1; w = np.diff(e) * 1e3; c = .5 * (e[1:] + e[:-1]); D, B = z["data"][0][:n], z["bkg"][0][:n]; pt = z["point"]
f, ax = plt.subplots(1, 3, figsize=(17.5, 6.2), sharey=True)
for i, m in enumerate(M):
    a = ax[i]; a.stairs(B / w, e, fill=True, color="#dddddd", label="no sterile neutrino")
    for j, b in enumerate(M): a.stairs(z[f"mb|{m}|{b}"][0][:n] / w, e, color=COL[b], ls=STY[b], lw=2.8, baseline=None, label=("its own best fit" if b == m else f"with {NAME[b]} values") + rf"  ($\Delta\chi^2={pt[i, j, 0]:+.0f}$)")
    a.errorbar(c, D / w, np.sqrt(D) / w, fmt="ko", ms=6, label="MiniBooNE data", zorder=6); a.set_xlim(e[0], e[-1]); a.set_ylim(0, 9.5); a.set_title(NAME[m], fontsize=16, weight="bold"); a.set_xlabel(r"reconstructed $E_\nu^{QE}$ [GeV]"); a.legend(loc="upper right")
ax[0].set_ylabel("events / MeV (neutrino mode)"); f.suptitle("Each model with its own best-fit values, and with the values of the other models", fontsize=16); f.tight_layout(); f.savefig("out_figures/13_cross_values_spectra.png", dpi=130); plt.close(f)

um = z["um"]; f, ax = plt.subplots(2, 3, figsize=(17.5, 10.5), sharex=True, sharey="row")
for r, lab in enumerate(("MiniBooNE data", "MicroBooNE data")):
    for i, m in enumerate(M):
        a = ax[r, i]
        for j, b in enumerate(M):
            v = z["values"][j]; a.plot(um, z["curve"][i, j, :, r], color=COL[b], ls=STY[b], lw=2.8, label=(r"own $\Delta m^2$, $|U_{e4}|^2$" if b == m else rf"$\Delta m^2$, $|U_{{e4}}|^2$ of {NAME[b]}")); a.plot(v[2], pt[i, j, r], "*", ms=19, color=COL[b], mec="k", zorder=6, clip_on=True)
        for j in range(3):                                   # stars above the frame: arrow with the value
            top = (30, 40)[r]; h = (72, 46)[r]
            if pt[i, j, r] > top: a.annotate("", (z["values"][j][2], top - .01 * h), (z["values"][j][2], top - .13 * h), arrowprops=dict(arrowstyle="-|>", color=COL[M[j]], lw=2.5)); a.plot(z["values"][j][2], top - .16 * h, "*", ms=19, color=COL[M[j]], mec="k", zorder=6); a.text(z["values"][j][2], top - .21 * h, f"off the plot,\nat {pt[i, j, r]:+.0f}", color=COL[M[j]], ha="center", va="top", fontsize=11.5, weight="bold", bbox=dict(fc="w", ec="none", alpha=.85, pad=1), zorder=7)
        a.axhline(0, color="#555555", lw=1.2); a.set_xscale("log"); a.set_xlim(3e-4, .1); a.set_ylim(*((-42, 30) if r == 0 else (-6, 40)))
        a.text(.03, .05 if r == 0 else .5, "below 0: better than no sterile" if r == 0 else "above 0: worse than no sterile", transform=a.transAxes, fontsize=10.5, color="#555555")
        if r == 0: a.set_title(NAME[m], fontsize=16, weight="bold"); a.legend(loc="upper left")
        else: a.set_xlabel(r"$|U_{\mu4}|^2$")
    ax[r, 0].set_ylabel(lab + "\n" + r"$\Delta\chi^2$ compared with no sterile", fontsize=13)
f.suptitle(r"Likelihood with real data (star: the best-fit $|U_{\mu4}|^2$ that goes with those values)", fontsize=16); f.tight_layout(); f.savefig("out_figures/14_cross_values_likelihood.png", dpi=130)
for i, m in enumerate(M):
    for j, b in enumerate(M): q = z["curve"][i, j]; k = q[:, 0].argmin(); print(m, "values", b, "best along curve MB %.1f at Um2 %.3g (uB %.1f)" % (q[k, 0], um[k], q[k, 1]))
