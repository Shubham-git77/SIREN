"""
Dutta-Kim-style parameter-space figure for all three portals.

One panel per model: mediator mass on x, coupling on y, with our MiniBooNE
preferred region from the Delta-chi2 scans shaded at 68% and 95% (2 dof), the
paper's Table I benchmark marked, and the coupling-reachability envelope hatched.

Inputs (produced by the scans, re-run 2026-09-14 on the corrected engine):
  vector          output/vector_chi2grid.npz      dchi2 over (m_V2, log10 P)
  scalar, pseudo  output/brute_<portal>_chi2cube.npz  prof_mZp_prod over (m_Zp, product)

*** On the hatched band ***  It is NOT a digitised experimental exclusion.  It is
the region unreachable by ANY coupling split, from eps1 <= EPS1_MAX,
eps2 <= EPS2_MAX, alpha_D <= ALPHAD_MAX -- the same envelope scan_vector_grid.py
uses for PRIOR=physical, whose own comment flags EPS2_MAX as a placeholder for a
real curve. Labelled as an envelope so the figure never implies a limit we have
not digitised. Applies to the vector only; the scalar/pseudo panels carry no band.

Run:  /home/shubham/siren_venv/bin/python fig4_exclusion.py
"""
import os, datetime
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
OUT = os.environ.get("SCAN_OUT", "output")

# Delta-chi2 thresholds for 2 fitted parameters (mass, coupling).
L68, L95 = 2.30, 5.99

# Table I benchmarks (Dutta-Kim arXiv:2110.11944), in the coordinates of each panel.
BENCH = {
    "vector": (200.0, 1.3e-7),          # m_V2 [MeV], coupling product P
    "scalar": (49.0, 5e-3 * 1e-2 * 0.44e-3),    # m_Zp [MeV], g_mu*g_n*Lambda [MeV^-1]
    "pseudo": (85.0, 1e-2 * 1e-2 * 6.5e-3),
}

C68, C95, CBEST = "#2a7f62", "#a8d5c2", "#123f33"


def load_vector():
    f = os.path.join(OUT, "vector_chi2grid.npz")
    if not os.path.exists(f):
        return None
    z = np.load(f, allow_pickle=True)
    x = z["mv2_grid"] * 1e3                       # GeV -> MeV
    y = 10.0 ** z["lgP_grid"]
    d = z["chi2"] - np.nanmin(z["chi2"])          # re-reference: dchi2 vs the grid min
    return x, y, d, r"$m_{V_2}$ [MeV]", r"coupling product $P=\epsilon_1\epsilon_2\alpha_D$"


def load_sp(portal):
    f = os.path.join(OUT, "brute_%s_chi2cube.npz" % portal)
    if not os.path.exists(f):
        return None
    z = np.load(f, allow_pickle=True)
    x = z["mzp_MeV"]; y = z["prod"]
    prof = z["prof_mZp_prod"] if "prof_mZp_prod" in z.files else np.nanmin(z["chi2"], axis=0)
    d = prof - np.nanmin(prof)
    return x, y, d, r"$m_{Z'}$ [MeV]", r"$g_\mu g_n \Lambda$ [MeV$^{-1}$]"


def envelope(ax, x):
    """Vector-only: P above eps1_max*eps2_max*alphaD_max is unreachable at any split."""
    eps1 = float(os.environ.get("EPS1_MAX", "4.7e-3"))
    eps2 = float(os.environ.get("EPS2_MAX", "1.0e-3"))
    ad = float(os.environ.get("ALPHAD_MAX", "0.5"))
    pmax = eps1 * eps2 * ad
    ax.axhspan(pmax, ax.get_ylim()[1], facecolor="0.55", alpha=0.30,
               hatch="///", edgecolor="0.35", lw=0.0, zorder=0)
    ax.axhline(pmax, color="0.35", lw=1.0, ls=":", zorder=1)
    return pmax


def panel(ax, dat, title, portal):
    x, y, d, xl, yl = dat
    # contourf wants (ny, nx); both loaders give d as (nx, ny).
    X, Y = np.meshgrid(x, y, indexing="ij")
    # Faint Delta-chi2 background under the contours. scan_brute_grid.py's own
    # notes measure seed-to-seed scatter of sigma ~ 0.86 against a 68% threshold
    # of 2.30, which is enough to break a FLAT valley into disconnected contour
    # islands -- so the filled regions alone can look like noise artefacts when
    # they are really a shallow basin. Showing the surface makes that readable.
    # The same notes find residuals correlate 0.92 between seeds, i.e. most of
    # the structure is reproducible, so the surface is NOT smoothed before
    # contouring: smoothing would erase real structure to tidy the picture.
    pm = ax.pcolormesh(X, Y, np.clip(d, 0, 25), cmap="Blues_r", vmin=0, vmax=25,
                       alpha=0.30, shading="nearest", zorder=1, rasterized=True)
    ax.contourf(X, Y, d, levels=[0, L68], colors=[C68], alpha=0.85, zorder=3)
    ax.contourf(X, Y, d, levels=[L68, L95], colors=[C95], alpha=0.85, zorder=2)
    ax.contour(X, Y, d, levels=[L68, L95], colors=[CBEST], linewidths=[1.3, 0.9],
               linestyles=["-", "--"], zorder=4)

    k = np.unravel_index(np.nanargmin(d), d.shape)
    ax.plot(x[k[0]], y[k[1]], "*", ms=15, color=CBEST, mec="white", mew=0.8,
            zorder=6, label="our best fit")

    bm, bp = BENCH[portal]
    ax.plot(bm, bp, "o", ms=8, mfc="none", mec="#c0504d", mew=2.0, zorder=6,
            label="Dutta-Kim Table I")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(x.min(), x.max()); ax.set_ylim(y.min(), y.max())
    if portal == "vector":
        envelope(ax, x)
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.25, lw=0.5, zorder=0)
    # All panels share vmin/vmax, so the figure draws ONE colorbar, not three.
    return x[k[0]], y[k[1]], float(np.nanmin(d)), pm


def main():
    specs = [("vector", load_vector(), "Vector (double mediator)"),
             ("scalar", load_sp("scalar"), r"Scalar ($\phi$ dark Primakoff)"),
             ("pseudo", load_sp("pseudo"), r"Pseudoscalar ($a$ dark Primakoff)")]
    have = [(p, d, t) for p, d, t in specs if d is not None]
    missing = [p for p, d, _ in specs if d is None]
    if not have:
        raise SystemExit("no scan outputs found in %s -- run the scans first" % OUT)

    # constrained layout, not tight_layout: a figure-level colorbar spanning
    # several axes is not something tight_layout can place, and dropping it
    # outright let the legend collide with the x-axis labels.
    fig, axes = plt.subplots(1, len(have), figsize=(5.6 * len(have), 5.4),
                             squeeze=False, layout="constrained")
    for ax, (portal, dat, title) in zip(axes[0], have):
        mb, pb, dmin, pm = panel(ax, dat, title, portal)
        print("  %-7s best fit: mass=%.1f MeV  coupling=%.3e  (dchi2 min %.2f)"
              % (portal, mb, pb, dmin))

    handles = [Patch(facecolor=C68, label=r"68% CL ($\Delta\chi^2<2.30$)"),
               Patch(facecolor=C95, label=r"95% CL ($\Delta\chi^2<5.99$)"),
               Line2D([], [], ls="none", marker="*", ms=13, color=CBEST, label="our best fit"),
               Line2D([], [], ls="none", marker="o", ms=8, mfc="none", mec="#c0504d",
                      mew=2, label="Dutta-Kim Table I benchmark"),
               Patch(facecolor="0.55", alpha=0.3, hatch="///", edgecolor="0.35",
                     label="unreachable at any coupling split (envelope, not a measured limit)")]
    cb = fig.colorbar(pm, ax=axes[0].tolist(), pad=0.015, fraction=0.035)
    cb.set_label(r"$\Delta\chi^2$ (clipped at 25)", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    fig.legend(handles=handles, loc="outside lower center", ncol=3,
               frameon=False, fontsize=8.5)
    fig.suptitle("MiniBooNE preferred parameter space, three portals -- "
                 "profiled $\\Delta\\chi^2$ from the corrected analytic engine  [%s]"
                 % datetime.date.today().isoformat(), fontsize=11)
    dest = os.path.join(OUT, "MiniBooNE_fig4_exclusion.png")
    fig.savefig(dest, dpi=150); plt.close(fig)
    print("Saved -> %s" % dest)
    if missing:
        print("MISSING (panel omitted, scan not finished): %s" % ", ".join(missing))


if __name__ == "__main__":
    main()
