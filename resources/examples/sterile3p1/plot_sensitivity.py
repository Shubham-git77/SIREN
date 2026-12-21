"""Plot the 3+1 sensitivity planes written by sensitivity.py (Asimov, null truth).

Contours are Delta chi2 = 5.99 / 11.83 / 28.74 (95% / 3 sigma / 5 sigma, 2 dof).
PRL 129, 201801 best fits are marked (sin^2 2theta_mue = 4 |Ue4|^2 |Umu4|^2).
"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("OUT", "out")
LEV = [5.99, 11.83, 28.74]
LAB = ["95% CL", r"3$\sigma$", r"5$\sigma$"]
STY = ["-", "--", ":"]
COL = {"SBND": "#1f77b4", "ICARUS_NuMI": "#d62728", "MicroBooNE": "#2ca02c",
       "SBND+MicroBooNE": "#9467bd", "SBND+uB+ICARUS": "black"}
PRL = {"MB only": (0.191, 0.021, 0.500), "MB+uB DL": (0.209, 0.016, 0.500), "MB+uB WC": (0.033, 0.500, 0.500)}
MRK = {"MB only": "*", "MB+uB DL": "o", "MB+uB WC": "s"}


def load(name):
    return np.load(os.path.join(OUT, f"planes_{name}.npz"))


def panel(ax, x, y, Z, col, label, levels=(0,)):
    for i in levels:
        cs = ax.contour(x, y, Z, levels=[LEV[i]], colors=[col], linestyles=[STY[i]])
    ax.plot([], [], color=col, label=label)


def main(names):
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.4))
    for n in names:
        if not os.path.exists(os.path.join(OUT, f"planes_{n}.npz")):
            continue
        z = load(n)
        panel(axs[0], z["s2"], z["dm2"], z["app"], COL[n], n, levels=(0, 2))
        panel(axs[1], z["u"], z["dm2"], z["dis_e"], COL[n], n, levels=(0, 2))
        panel(axs[2], z["u"], z["dm2"], z["dis_mu"], COL[n], n, levels=(0, 2))
    for k, (m, ue, um) in PRL.items():
        axs[0].plot(4 * ue * um, m, MRK[k], color="orange", ms=10, mec="k", label=f"PRL 129,201801 {k}")
        axs[1].plot(ue, m, MRK[k], color="orange", ms=10, mec="k")
        axs[2].plot(um, m, MRK[k], color="orange", ms=10, mec="k")
    titles = [r"$\nu_\mu\to\nu_e$ appearance only", r"$\nu_e$ disappearance ($|U_{\mu4}|^2=0$)",
              r"$\nu_\mu$ disappearance ($|U_{e4}|^2=0$)"]
    xl = [r"$\sin^2 2\theta_{\mu e}$", r"$|U_{e4}|^2$", r"$|U_{\mu4}|^2$"]
    for a, t, x in zip(axs, titles, xl):
        a.set_xscale("log"); a.set_yscale("log"); a.set_title(t); a.set_xlabel(x)
        a.set_ylabel(r"$\Delta m^2_{41}$ [eV$^2$]"); a.grid(alpha=.3, which="both")
    axs[0].plot([], [], "k-", label="95% CL (solid)"); axs[0].plot([], [], "k:", label=r"5$\sigma$ (dotted)")
    axs[0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("3+1 projected sensitivity, SIREN dk2nu flux tables x GENIE G18_10a_02_11b "
                 "(Asimov, flux/xsec/bkg/det systematics; no cosmics/dirt)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "sensitivity_3p1.png"), dpi=140)
    print("wrote", os.path.join(OUT, "sensitivity_3p1.png"))


if __name__ == "__main__":
    main(sys.argv[1:] or ["SBND", "ICARUS_NuMI", "MicroBooNE"])   # single detectors only (no joint fits)
