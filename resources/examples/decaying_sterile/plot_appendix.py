"""HKZ Figs. 9, 10, 11, 12 from out*/appendix_*.npz.

Figs. 9, 10, 12: contours relative to the GLOBAL minimum of the 3D cube, 3 dof (as the paper);
MiniBooNE 1-4 sigma filled, MicroBooNE 2/3 sigma lines; open star = slice minimum, closed = global.
Fig. 11: MiniBooNE 3+1 appearance-only and full (profiled over |Ue4|^2 at fixed sin^2 2theta_mue), 3/4 sigma, 2 dof.
"""
import os
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
L3 = [3.53, 8.02, 14.16, 21.10]
L2 = {3: 11.83, 4: 19.33}
BL = ["#08306b", "#2171b5", "#6baed6", "#c6dbef"]


def slice_panel(ax, X, Y, mb, ub, gmin_mb, gmin_ub, is_global):
    c = mb - gmin_mb
    if np.nanmin(c) < L3[-1]:
        ax.contourf(X, Y, c, levels=[0] + L3, colors=BL, alpha=.8)
        ax.contour(X, Y, c, levels=L3, colors="k", linewidths=.3)
        j = np.unravel_index(np.nanargmin(c), c.shape)
        ax.plot(X[j], Y[j], "*", ms=10, mfc="k" if is_global else "w", mec="k")
    u = ub - gmin_ub
    for lv, ls in ((L3[1], "-"), (L3[2], "--")):
        if np.nanmax(u) > lv and np.nanmin(u) < lv:
            ax.contour(X, Y, u, levels=[lv], colors="k", linestyles=ls, linewidths=1.4)
    ax.set_xscale("log"); ax.set_yscale("log")


def cube_figs(fn, tag):
    z = np.load(fn)
    MB, UB, dm, ue, um = z["MB"], z["uB"], z["dm2"], z["ue"], z["um"]
    gmb, gub = np.nanmin(MB), np.nanmin(UB)
    gi = np.unravel_index(np.nanargmin(MB), MB.shape)
    figs = []
    if "cube_I" in fn:
        vals9 = [0.1, 0.3, 0.8, 2.0, 7.0, 20.0, 60.0, 240.0, 490.0]
        vals10 = [1e-3, 2.2e-3, 4.9e-3, 1.3e-2, 2.1e-2, 4.6e-2, 0.1, 0.2, 0.5]
        figs.append(("fig9_slices", "Δm²₄₁ = {:g} eV²", vals9, dm, 0, "|Ue4|²", "|Uμ4|²"))
        figs.append(("fig10_slices", "|Ue4|² = {:g}", vals10, ue, 1, "|Uμ4|²", "Δm²₄₁ [eV²]"))
        title = f"Model I, g_φ = 1, 3 dof {tag}"
    else:
        v12 = [1e-3, 2e-3, 5e-3, 1e-2, 2.1e-2, 5.1e-2, 0.109, 0.234, 0.5]
        figs.append(("fig12_fixUe", "|Ue4|² = {:g}", v12, ue, 1, "|Uμ4|²", "Δm²₄₁ [eV²]"))
        figs.append(("fig12_fixUmu", "|Uμ4|² = {:g}", v12, um, 2, "|Ue4|²", "Δm²₄₁ [eV²]"))
        title = f"3+1 (no decay), 3 dof {tag}"
    for name, fmt, vals, axis, kind, xl, yl in figs:
        fig, ax = plt.subplots(3, 3, figsize=(12, 11), sharex=True, sharey=True)
        for a, v in zip(ax.flat, vals):
            i = int(np.argmin(np.abs(np.log(axis / v))))
            if kind == 0:                                   # fixed dm2: x = Ue, y = Umu
                X, Y = np.meshgrid(ue, um); m, u = MB[i].T, UB[i].T; isg = gi[0] == i
            elif kind == 1:                                 # fixed Ue: x = Umu, y = dm2
                X, Y = np.meshgrid(um, dm); m, u = MB[:, i, :], UB[:, i, :]; isg = gi[1] == i
            else:                                           # fixed Umu: x = Ue, y = dm2
                X, Y = np.meshgrid(ue, dm); m, u = MB[:, :, i], UB[:, :, i]; isg = gi[2] == i
            slice_panel(a, X, Y, m, u, gmb, gub, isg)
            a.set_title(fmt.format(float(axis[i])), fontsize=9)
        for a in ax[-1]:
            a.set_xlabel(xl)
        for a in ax[:, 0]:
            a.set_ylabel(yl)
        h = [plt.Rectangle((0, 0), 1, 1, color=BL[0], label="MB 1σ–4σ"), plt.Line2D([], [], color="k", label="μB 2σ"),
             plt.Line2D([], [], color="k", ls="--", label="μB 3σ")]
        ax.flat[0].legend(handles=h, fontsize=7, loc="lower left")
        fig.suptitle(title); fig.tight_layout()
        p = os.path.join(OUT, name + ".png"); fig.savefig(p, dpi=110); plt.close(fig); print(p)


def fig11(fn):
    z = np.load(fn)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    for a, key, dmk, t in ((ax[0], "app", "dm_app", "3+1 appearance only (no decay)"), (ax[1], "full", "dm_full", "Full 3+1 oscillations (no decay)")):
        c = z[key] - np.nanmin(z[key]); X, Y = np.meshgrid(z["s2"], z[dmk])
        a.contourf(X, Y, c, levels=[0, L2[3], L2[4]], colors=["orange", "#fdd0a2"])
        a.contour(X, Y, c, levels=[L2[3], L2[4]], colors="k", linewidths=.4)
        j = np.unravel_index(np.nanargmin(c), c.shape); a.plot(X[j], Y[j], "k*", ms=10)
        a.set_xscale("log"); a.set_yscale("log"); a.set_title(t); a.set_xlabel(r"$\sin^2 2\theta_{\mu e}$"); a.set_ylabel(r"$\Delta m^2_{41}$ [eV$^2$]")
        a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="orange", label="this work 3σ"), plt.Rectangle((0, 0), 1, 1, color="#fdd0a2", label="this work 4σ")], fontsize=8, loc="lower left")
    fig.tight_layout(); p = os.path.join(OUT, "fig11_3p1_validation.png"); fig.savefig(p, dpi=120); print(p)


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else ""
    for f in ("appendix_cube_I.npz", "appendix_cube_osc.npz"):
        if os.path.exists(os.path.join(OUT, f)):
            cube_figs(os.path.join(OUT, f), tag)
    if os.path.exists(os.path.join(OUT, "appendix_fig11.npz")):
        fig11(os.path.join(OUT, "appendix_fig11.npz"))
