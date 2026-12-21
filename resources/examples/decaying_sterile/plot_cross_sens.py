"""-> out_figures/15_cross_values_sensitivity.png (from cross_sens.py)"""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 13, "legend.fontsize": 12, "legend.frameon": False, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
z = np.load("out_swap/cross_sens.npz"); M = ["osc", "I", "II"]; NAME = ["3+1", "Model I", "Model II"]; COL = ["#d95f02", "#2f78c4", "#1b8a3a"]; STY = ["-", "--", "-."]; x, y, Q, V, st = z["x"], z["y"], z["chi2"], z["values"], z["star"]; k = list(z["keys"]).index("SBN3")
f, ax = plt.subplots(1, 3, figsize=(18, 8), sharey=True)
for i, a in enumerate(ax):
    a.contourf(x, y, Q[i, :, :, i, 0], [-1e3, st[i, i, 0] + 6.18], colors=["#d9d9d9"])
    for j in range(3): a.contour(x, y, Q[i, :, :, j, k], [11.83], colors=COL[j], linestyles=STY[j], linewidths=2.8)
    for j in range(3): a.plot(V[j, 2], V[j, 0], "*", ms=23, color=COL[j], mec="k", zorder=6)
    a.text(3.5e-4, 21.5, r"$\nu_e$ disappearance", color=COL[1], fontsize=10, va="center")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(3e-4, .25); a.set_ylim(y[0], y[-1]); a.set_title(NAME[i], fontsize=18, weight="bold"); a.set_xlabel(r"$|U_{\mu4}|^2$", fontsize=15); a.set_yticks(10. ** np.arange(-1, 10))
ax[0].set_ylabel(r"$\Delta m^2_{41}$ [eV$^2$]", fontsize=15); L = plt.Line2D
f.legend([L([], [], color=COL[j], ls=STY[j], lw=2.8) for j in range(3)] + [plt.Rectangle((0, 0), 1, 1, fc="#d9d9d9")] + [L([], [], marker="*", ls="", ms=17, color=COL[j], mec="k") for j in range(3)],
         [rf"3σ sensitivity, $|U_{{e4}}|^2$ of {NAME[j]} ({V[j, 1]:.2g})" for j in range(3)] + ["fits MiniBooNE data (model's own $|U_{e4}|^2$)"] + [f"best-fit values of {n}" for n in NAME], loc="lower center", ncol=4, fontsize=11.5)
f.suptitle("SBND + MicroBooNE + ICARUS sensitivity (right of a line, or inside the small loop: signal seen at 3σ)", fontsize=17); f.tight_layout(rect=(0, .09, 1, 1)); f.savefig("out_figures/15_cross_values_sensitivity.png", dpi=130)
