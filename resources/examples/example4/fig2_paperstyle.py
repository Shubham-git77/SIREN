"""
Dutta-Kim Fig.2-style rebuild for all three portals (MiniBooNE nu-mode E_vis).
MiniBooNE background (tan) + OUR signal (red) stacked, fit-normalized to the
excess, with MiniBooNE data points (black) overlaid -- the way the paper's Fig.2
presents it.

Background + data points are DIGITIZED from the paper's Fig.2 (scalar nu-mode
E_vis; arXiv:2110.11944).  The black points are the REAL MiniBooNE data; the tan
is MiniBooNE's background prediction.

RE-RUN 2026-07-24 on the current authoritative engine (AnalyticRate). Config
paths point at the example4 dir; engine loaded from the installed package copy.

Run:  DK2NU_FILE=/home/shubham/nubeamHighSample.dk2nu.root \
      /home/shubham/siren_venv/bin/python fig2_paperstyle.py
"""
import os, math, importlib.util
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("DK2NU_FILE", "/home/shubham/nubeamHighSample.dk2nu.root")
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
# EXPORT, not just read: the portal configs resolve their own _PROC_DIR from
# SIREN_DNT_DIR and fall back to the INSTALLED siren package when it is unset,
# which would pair a source-tree AnalyticRate with a months-stale DarkPrimakoff.
PKG  = os.environ.setdefault(
    "SIREN_DNT_DIR",
    os.path.abspath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "..", "processes", "DarkNewsTables",
    )),
)

def load(path, name):
    import sys
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m

SA    = load(os.path.join(PKG, "AnalyticRate.py"), "AnalyticRate")
S_sc  = load(os.path.join(HERE, "ScalarPortal_MiniBooNE_multichannel.py"),      "S_sc")
S_ps  = load(os.path.join(HERE, "PseudoscalarPortal_MiniBooNE_multichannel.py"), "S_ps")
S_vec = load(os.path.join(HERE, "VectorPortal_MiniBooNE_fullchain.py"),          "S_vec")

# ---- Digitized MiniBooNE nu-mode E_vis (Dutta-Kim Fig.2 bottom-left) ----
# MiniBooNE nu-mode data now comes from the shared module. It used to be a
# 19-bin digitization inlined here, which matched no official release and
# silently diverged from the corrected 11-bin HEPData binning used by
# scan_brute_grid.py / mcmc_fit.py -- results from the two were not
# comparable. ERR_MODE=quad adds the MiniBooNE background systematics the
# paper says it used; ERR_MODE=stat (default) keeps the historical
# stat-only weighting.
import os as _os
import miniboone_data as MB
import duttakim_fig2 as DK   # the paper's own digitized E_vis bands
DATA_E, DATA_N, DATA_ERR, BKG, EBINS = MB.DATA_E, MB.DATA_N, MB.DATA_ERR, MB.BKG, MB.EBINS
ERR_MODE = _os.environ.get("ERR_MODE", "stat")
EXCESS = MB.EXCESS
INV2 = 1.0 / MB.errors(ERR_MODE) ** 2
PBINS = np.concatenate([[DATA_E[0]-25], DATA_E+25])   # 200,250,...,1150 MeV
WIN_LO, WIN_HI = 0.140, 0.300                          # GeV signal window


def mb_signal(S, vector=False, muon_only=True, n_dec=400):
    fn = SA.analytic_vec_mb if vector else SA.analytic_sp_mb
    meson_fn = SA._mesons_dk2nu if os.environ.get("FLUX", "dk2nu") == "dk2nu" else None
    chans = list(S.CHANNELS) if (vector or not muon_only) else [c for c in S.CHANNELS if "mu" in c]
    h = np.zeros(len(DATA_E)); inwin = 0.0
    for nm in chans:
        E, w = fn(S, nm, n_dec=n_dec, eff_mode="mb", meson_fn=meson_fn)
        E = np.asarray(E); w = np.asarray(w)
        if E.size == 0:
            continue
        h += np.histogram(E * 1e3, bins=PBINS, weights=w)[0]
        inwin += w[(E >= WIN_LO) & (E <= WIN_HI)].sum()
    return h, inwin


def fit_and_panel(ax, sig, bench_in, title, norm_kind="coupling", color="#c0504d",
                  portal=None):
    excess = DATA_N - BKG
    wgt = 1.0 / DATA_ERR**2
    denom = np.sum(wgt * sig * sig)
    A = max(np.sum(wgt * sig * excess) / denom, 0.0) if denom > 0 else 0.0
    sig_fit = A * sig
    chi2 = np.sum(((DATA_N - (BKG + sig_fit))**2) * wgt)
    chi2_null = np.sum((excess**2) * wgt)
    edges = PBINS
    ax.stairs(BKG + sig_fit, edges, fill=True, color=color, alpha=0.9, zorder=1, label="our signal (fit)")
    ax.stairs(BKG, edges, fill=True, color="#cdab7e", zorder=2, label="MiniBooNE bkg")
    ax.stairs(BKG + sig_fit, edges, fill=False, color="0.4", lw=0.8, zorder=3)
    ax.errorbar(DATA_E, DATA_N, yerr=DATA_ERR, fmt="o", color="k", ms=3.5,
                capsize=2, lw=1, zorder=5, label="MiniBooNE data")
    # The paper's OWN prediction for this portal, digitized from its FIG. 2
    # nu-mode E_vis panel (20 uniform 50 MeV bins) and integrated onto our
    # 11-bin HEPData binning through a density -- the two binnings do not line
    # up, so a bin-to-bin map would be wrong. No pseudoscalar panel exists in
    # their figure, so that subplot carries no overlay.
    if portal in DK.EVIS_SIG:
        dk = DK.evis_rebin(portal, EBINS)
        ax.stairs(BKG + dk, edges, fill=False, color="#1f6fb4", lw=1.6, ls="--",
                  zorder=4, label="Dutta-Kim Fig.2 (%s)" % portal)
    ax.set_xlabel(r"$E_{vis}$ [MeV]"); ax.set_ylabel("Counts")
    # Do NOT hardcode the y-limit. The first HEPData bin has data = 732 and
    # background = 527; the previous ylim of 480 clipped that bin entirely and
    # dropped its data point -- hiding the very bin where the excess is largest
    # and where our signal overshoots most.
    ax.set_xlim(EBINS[0] * 1e3, EBINS[-1] * 1e3)
    # Log x: the 11 HEPData bins are variable width and span 200-3000 MeV, so a
    # linear axis squashes the narrow low-energy bins where the excess lives.
    # Matplotlib's default log locator labels only 10^3 over this range, so the
    # ticks are set explicitly -- an unreadable axis is worse than a squashed one.
    ax.set_xscale("log")
    ticks = [200, 300, 400, 600, 800, 1000, 1500, 2000, 3000]
    ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks], fontsize=8)
    ax.minorticks_off()
    top = max((BKG + sig_fit).max(), (DATA_N + DATA_ERR).max())
    ax.set_ylim(0, 1.12 * top)
    ax.legend(frameon=False, fontsize=8); ax.set_title(title, fontsize=10)
    if norm_kind == "coupling":
        txt = ("A = %.3f $\\times$ bench\n$g$-product %.2f $\\times$ bench\n"
               "bench in-win = %.0f ev\n$\\chi^2$=%.1f (null %.1f), 18 dof" % (A, math.sqrt(A), bench_in, chi2, chi2_null))
    else:
        txt = ("A = %.2f $\\times$ bench\n(double-med.; product\n%.2f $\\times$ bench, $N\\!\\propto\\!P^2$)\n"
               "bench in-win = %.0f ev\n$\\chi^2$=%.1f (null %.1f)" % (A, math.sqrt(A), bench_in, chi2, chi2_null))
    ax.text(0.96, 0.70, txt, transform=ax.transAxes, ha="right", va="top",
            fontsize=8, bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    return A, chi2


def main():
    # Re-plotting used to require a full re-simulation (~10 min for three
    # portals). Cache the histograms so styling changes are free; REBUILD=1
    # forces a fresh engine pass.
    cache = os.path.join(HERE, "output", "fig2_paperstyle_hists.npz")
    if os.path.exists(cache) and os.environ.get("REBUILD", "0") != "1":
        z = np.load(cache)
        hsc, bsc = z["hsc"], float(z["bsc"]); hps, bps = z["hps"], float(z["bps"])
        hvec, bvec = z["hvec"], float(z["bvec"])
        print("reusing cached histograms (REBUILD=1 to re-simulate)")
    else:
        print("Scalar ..."); hsc, bsc = mb_signal(S_sc)
        print("Pseudoscalar ..."); hps, bps = mb_signal(S_ps)
        print("Vector ..."); hvec, bvec = mb_signal(S_vec, vector=True)
        os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
        np.savez(cache, hsc=hsc, bsc=bsc, hps=hps, bps=bps, hvec=hvec, bvec=bvec)
    panels = [("Scalar ($\\phi$ Dark Primakoff)",       hsc,  bsc,  "coupling", "scalar"),
              ("Pseudoscalar ($a$ Dark Primakoff)",     hps,  bps,  "coupling", None),
              ("Vector (double-mediator $\\to e^+e^-$)", hvec, bvec, "rate",     "vector")]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.0 * len(panels), 5.0), squeeze=False)
    for ax, (title, sig, bin_, nk, portal) in zip(axes[0], panels):
        A, chi2 = fit_and_panel(ax, sig, bin_, title, norm_kind=nk, portal=portal)
        print("  %-40s A=%.4f  bench-in-win=%.0f  chi2=%.1f" % (title, A, bin_, chi2))
    import datetime
    fig.suptitle(r"MiniBooNE $\nu$-mode $E_{\rm vis}$ -- our signal fit-normalised to the excess."
                 "\n"
                 r"Data and background: HEPData ins1804293 t6. Dashed: Dutta-Kim's own "
                 r"prediction, digitised from their Fig.2 and rebinned.  [%s]"
                 % datetime.date.today().isoformat(), fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(HERE, "output", "MiniBooNE_fig2_paperstyle.png")
    fig.savefig(out, dpi=140); plt.close(fig)
    print("Saved -> %s" % out)


if __name__ == "__main__":
    main()
