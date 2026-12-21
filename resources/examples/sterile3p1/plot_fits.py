"""Allowed regions from fit_data.py chi2 cubes, profiled onto 2-D planes (Delta chi2, 2 dof).

Planes: (sin^2 2theta_mue, dm2) -- minimum over all (Ue2, Um2) with 4 Ue2 Um2 in the s2 bin;
(|Ue4|^2, dm2) profiled over Um2; (|Umu4|^2, dm2) profiled over Ue2.
Levels 1 sigma / 2 sigma / 3 sigma for 2 dof: 2.30 / 6.18 / 11.83 above the global minimum.
"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("OUT", "out")
LEV = [2.30, 6.18, 11.83]
PRL = {"MB only": (0.191, 0.021, 0.500, "*"), "MB+uB DL": (0.209, 0.016, 0.500, "o"), "MB+uB WC": (0.033, 0.500, 0.500, "s")}


def project(z):
    chi = z["chi2"]; dm2 = z["dm2_grid"]; u = z["u_grid"]
    s2_edges = np.logspace(-4, 0, 41); s2c = np.sqrt(s2_edges[1:] * s2_edges[:-1])
    app = np.full((len(dm2), len(s2c)), np.nan)
    UE, UM = np.meshgrid(u, u, indexing="ij"); S2 = 4 * UE * UM
    k = np.digitize(S2, s2_edges) - 1
    for i in range(len(dm2)):
        for b in range(len(s2c)):
            m = (k == b)
            if m.any():
                v = chi[i][m]
                if np.isfinite(v).any():
                    app[i, b] = np.nanmin(v)
    de = np.nanmin(chi, axis=2); dmu = np.nanmin(chi, axis=1)
    return dm2, u, s2c, app, de, dmu, np.nanmin(chi)


def main(fits):
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.4))
    cols = plt.cm.tab10.colors
    for c, f in enumerate(fits):
        p = os.path.join(OUT, f"fit_{f}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p); best = json.loads(str(z["best"]))
        dm2, u, s2c, app, de, dmu, mn = project(z)
        for ax, x, Z in ((axs[0], s2c, app), (axs[1], u[1:], de[:, 1:]), (axs[2], u[1:], dmu[:, 1:])):
            ax.contourf(x, dm2, Z - mn, levels=[0, LEV[0]], colors=[cols[c]], alpha=0.25)
            ax.contour(x, dm2, Z - mn, levels=LEV, colors=[cols[c]] * 3, linestyles=["-", "--", ":"])
        lab = f"{f}: best dm2={best['dm2']:.3g}, |Ue4|2={best['Ue2']:.3g}, |Umu4|2={best['Um2']:.3g}, dchi2(null)={best['dchi2']:.1f}"
        axs[0].plot(best["sin2_2th"], best["dm2"], "P", color=cols[c], ms=10, mec="k", label=lab)
        axs[1].plot(max(best["Ue2"], 1.1e-4), best["dm2"], "P", color=cols[c], ms=10, mec="k")
        axs[2].plot(max(best["Um2"], 1.1e-4), best["dm2"], "P", color=cols[c], ms=10, mec="k")
    for k, (m, ue, um, mk) in PRL.items():
        axs[0].plot(4 * ue * um, m, mk, color="white", mec="k", ms=10, label=f"PRL 129,201801 {k}")
        axs[1].plot(ue, m, mk, color="white", mec="k", ms=10)
        axs[2].plot(um, m, mk, color="white", mec="k", ms=10)
    xl = [r"$\sin^2 2\theta_{\mu e}$", r"$|U_{e4}|^2$", r"$|U_{\mu4}|^2$"]
    for a, x in zip(axs, xl):
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel(x); a.set_ylabel(r"$\Delta m^2_{41}$ [eV$^2$]")
        a.grid(alpha=.3, which="both")
    axs[1].set_xlim(1e-4, 0.5); axs[2].set_xlim(1e-4, 0.5)
    axs[0].legend(fontsize=6.5, loc="lower left")
    fig.suptitle(r"3+1 fits to data (filled: 1$\sigma$; lines 1/2/3$\sigma$, 2 dof, profiled). MB: official fullosc ntuple + covariance; "
                 "uB: HEPData DL/WC; SIREN flux tables for L/E and intrinsic shares", fontsize=9)
    fig.tight_layout()
    out = os.path.join(OUT, "fits_3p1.png"); fig.savefig(out, dpi=140); print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:] or ["MB", "MB+DL", "MB+WC"])
