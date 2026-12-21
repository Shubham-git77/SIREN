"""Figures from out/scan_*.npz: HKZ Figs. 3, 4, 5, 6, 8 reproduced (top row) + SBND/ICARUS reach (bottom row).

Contours by Wilks, 2 dof: MiniBooNE preferred regions relative to the plane minimum (1-4 sigma);
MicroBooNE exclusions relative to the plane minimum (data) or to zero (Asimov, null truth);
SBND / ICARUS (single detectors only; no joint fit drawn) are Asimov 3 sigma exclusions (null truth), excluded side shaded.
"""
import os
import sys
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("OUT", os.path.join(HERE, "out"))
LV = {1: 2.30, 2: 6.18, 3: 11.83, 4: 19.33, "99": 9.21}
BLUES = ["#08306b", "#2171b5", "#6baed6", "#c6dbef"]
SBNC = {"SBND": ("tab:red", "-"), "ICARUS_BNB": ("tab:purple", "-"), "ICARUS_NuMI": ("tab:brown", "--")}
SBNL = {"SBND": "SBND 3σ", "ICARUS_BNB": "ICARUS (BNB) 3σ", "ICARUS_NuMI": "ICARUS (NuMI) 3σ"}


def load(pl):
    z = np.load(os.path.join(OUT, f"scan_{pl}.npz"))
    d = {k: z[k] for k in z.files}; d["nulls"] = json.loads(str(z["nulls"]))
    return d


def mb_regions(ax, X, Y, d, levels=(1, 2, 3, 4)):
    c = d["MB"] - np.nanmin(d["MB"])
    lv = [LV[k] for k in levels]
    ax.contourf(X, Y, c, levels=[0] + lv, colors=BLUES[:len(lv)], alpha=0.75)
    ax.contour(X, Y, c, levels=lv, colors="k", linewidths=0.4)
    j, i = np.unravel_index(np.nanargmin(d["MB"]), d["MB"].shape)
    ax.plot(X[j, i], Y[j, i], "*", color="w", mec="k", ms=11)


def line(ax, X, Y, c, lev, **kw):
    if np.nanmax(c) > lev:
        ax.contour(X, Y, c, levels=[lev], **kw)


def panel(ax, d, title, ys=1.0, paper=True, sbn=False, mb_levels=(1, 2, 3, 4), ub_levels=(2, 3), lev=None):
    X, Y = np.meshgrid(d["x"], d["y"] * ys)
    mb_regions(ax, X, Y, d, mb_levels if lev is None else ("99",))
    hand = [plt.Rectangle((0, 0), 1, 1, color=BLUES[0], alpha=.75, label="MB " + ", ".join(f"{k}σ" for k in mb_levels) if lev is None else "MB 99% CL")]
    if paper:
        ub = d["uB"] - np.nanmin(d["uB"])
        if lev is None:
            for k, ls in zip(ub_levels, ("-", "--")):
                line(ax, X, Y, ub, LV[k], colors="k", linestyles=ls, linewidths=1.6)
                hand.append(plt.Line2D([], [], color="k", ls=ls, label=f"μB {k}σ"))
            if 3 in ub_levels and "fig6" not in title:
                line(ax, X, Y, d["uB_asimov"], LV[3], colors="orange", linestyles="--", linewidths=1.6)
                hand.append(plt.Line2D([], [], color="orange", ls="--", label="μB 3σ (Asimov)"))
        else:
            line(ax, X, Y, ub, LV["99"], colors="k", linewidths=1.6)
            hand.append(plt.Line2D([], [], color="k", label="μB 99% CL"))
    if sbn:
        L = LV[3] if lev is None else LV["99"]
        for k, (c, ls) in SBNC.items():
            if np.nanmax(d[k]) > L:                       # shade the excluded side
                ax.contourf(X, Y, d[k], levels=[L, np.inf], colors=[c], alpha=0.10)
            line(ax, X, Y, d[k], L, colors=c, linestyles=ls, linewidths=1.6)
            hand.append(plt.Line2D([], [], color=c, ls=ls, label=SBNL[k] if lev is None else SBNL[k].replace("3σ", "99%")))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(title, fontsize=9)
    return hand


def two_row(planes, titles, fn, ys=1.0, ylab=None, xlab=None, **kw):
    n = len(planes)
    fig, ax = plt.subplots(2, n, figsize=(5.2 * n, 9), squeeze=False)
    for i, (pl, t) in enumerate(zip(planes, titles)):
        d = load(pl)
        h = panel(ax[0, i], d, t + "  [HKZ reproduction]", ys, paper=True, **kw)
        ax[0, i].legend(handles=h, fontsize=7, loc="lower right")
        h = panel(ax[1, i], d, t + "  [SBN Asimov reach]", ys, paper=False, sbn=True, **kw)
        ax[1, i].legend(handles=h, fontsize=7, loc="lower right")
        for a in ax[:, i]:
            a.set_xlabel(xlab or str(d["xlab"])); a.set_ylabel(ylab or str(d["ylab"]))
    fig.tight_layout(); fig.savefig(os.path.join(OUT, fn), dpi=130); plt.close(fig)
    print(os.path.join(OUT, fn))


def fig5():
    fig, ax = plt.subplots(3, 3, figsize=(13, 12), sharex=True, sharey=True)
    fig2, ax2 = plt.subplots(3, 3, figsize=(13, 12), sharex=True, sharey=True)
    for k in range(9):
        d = load(f"fig5_{k}")
        a, b = ax.flat[k], ax2.flat[k]
        h = panel(a, d, f"$g_\\phi^2$ = {k * 0.5:.1f}π, $|U_{{e4}}|^2$=0.05", lev="99")
        h2 = panel(b, d, f"$g_\\phi^2$ = {k * 0.5:.1f}π, $|U_{{e4}}|^2$=0.05", paper=False, sbn=True, lev="99")
        for x in (a, b):
            x.set_xlabel(r"$|U_{\mu4}|^2$"); x.set_ylabel(r"$\Delta m^2_{41}$ [eV$^2$]")
    ax.flat[0].legend(handles=h, fontsize=7, loc="lower right"); ax2.flat[0].legend(handles=h2, fontsize=7, loc="lower right")
    for f, fn in ((fig, "fig5_slices.png"), (fig2, "fig5_slices_sbn.png")):
        f.tight_layout(); f.savefig(os.path.join(OUT, fn), dpi=110); plt.close(f); print(os.path.join(OUT, fn))


if __name__ == "__main__":
    two_row(["fig3a", "fig3b"], [r"Model I | $g_\phi$=2.5 | $|U_{e4}|^2$=0.05", r"Model I | $g_\phi$=2.5 | $|U_{e4}|^2$=0.1"], "fig3_model1.png")
    two_row(["fig4"], [r"Model II | $g_e=10^{-3}$ | $|U_{e4}|^2$=0"], "fig4_model2.png", ys=1e-6, ylab=r"$\Delta m^2_{41}$ [keV$^2$]")
    two_row(["fig8"], [r"Model I (HF) | $g_\phi$=2.5 | $|U_{e4}|^2$=0.05"], "fig8_hf.png")
    two_row(["fig6a", "fig6b"], [r"fig6 Model I | $g_\phi$=1 | $|U_{\mu4}|^2=2.5\times10^{-3}$", r"fig6 Model I | $g_\phi$=1 | $|U_{\mu4}|^2=10^{-2}$"],
            "fig6_m4_ue.png", mb_levels=(1, 2, 3), ub_levels=(3,))
    fig5()
