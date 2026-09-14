"""
Dutta-Kim Fig.2-style cos(theta) for all THREE portals (MiniBooNE nu-mode) -- the
angular twin of fig2_paperstyle.py, which does only the E_vis panels.

WHAT FIG.2 ACTUALLY IS (read off arXiv:2110.11944 p.4, not assumed): four columns
-- nu-mode E_vis (250-1250 MeV), nubar-mode E_vis (500-2000 MeV), nu-mode cos theta,
nubar-mode cos theta -- by two rows, vector "chi Upscattering" on top and the
long-lived scalar "phi/a Dark Primakoff" below. Its legend carries "MiniBooNE
Background", i.e. the panels are STACKED background + signal with the data points
over them, which is the style reproduced here. The pseudoscalar is NOT in their
Fig.2 (only in their Table I); it is included here as a third panel.

THE PAPER'S STATED METHOD (arXiv:2110.11944 p.3), all of it now implemented:
  * they fit the MiniBooNE EXCESS (residual events) in both observables;
  * "a 140 MeV energy threshold"  -> eff_vec/eff_elike are zero below 0.140 GeV;
  * "a <10 deg angular separation for e+e- pairs" -> AnalyticRate.pair_separation
    simulates V1 -> e+e- and applies it. It is not a formality: the minimum lab
    opening angle is 2*arctan(1/(gamma*beta)), so the cut is UNSATISFIABLE below
    E_V1 = m_V1/tan(5 deg) = 194 MeV at m_V1 = 17 MeV. Acceptance is 0% at 150
    MeV, 22% at 200, 63% at 250, 92% at 500;
  * "energy-dependent detection efficiencies [76, 77]" -> the official MiniBooNE
    2012 release curve (_EE/_EF in AnalyticRate), which is [77]'s own source.
    eff_elike used to be a flat 0.20 placeholder; it is now that measured curve;
  * "statistical and systematic uncertainties added by quadrature ... systematics
    in backgrounds based on TABLE I in [3]" -> ERR_MODE=quad.

WHERE THE DATA AND BACKGROUND COME FROM: the paper takes nu-mode from its ref [3]
= MiniBooNE arXiv:2006.16883 and nubar-mode from ref [2] = arXiv:1805.12028. For
cos theta there is NO HEPData table in either record (checked: ins1804293 has 15
tables, all E_vis / oscillation / covariance), so the angular data AND the angular
background exist only in FIG. 8 of [3]. miniboone_costheta.py extracts both from
that figure's vector graphics, which is necessarily the same route the paper took.

WHERE THE ANGLE COMES FROM (all simulated, nothing templated):
  scalar / pseudo : analytic_sp_mb(return_cos=True) gives the MEDIATOR direction,
                    then DarkPrimakoff.smear_photon_beam rotates it by the sampled
                    Primakoff angle (t drawn from dsigma/dt) to get the PHOTON.
  vector          : analytic_vec_mb(return_cos=True) -- the chi' is deflected at
                    the upscatter by an angle drawn from dsigma/dQ2, then
                    chi' -> chi V1, then V1 -> e+e-, and the reported direction is
                    the ENERGY-WEIGHTED pair direction (the merged Cherenkov ring).

NOT USED: cos_template_{nu,vector_nu}.json. Fitting our signal to a shape extracted
from the paper's own Fig.2 band would be circular, and the scalar/pseudo one is not
even separable from MiniBooNE's background (see costheta_vs_paper.py).

NORMALISATION (env NORM):
  'evis' (default) -- amplitude A fitted on the 11-bin E_vis excess and APPLIED to
      the angular histogram, so cos theta is a zero-free-parameter PREDICTION.
  'cos'  -- A refitted on the angular excess itself (shape-only comparison).

CAVEATS: E_vis and cos(theta) are two projections of the SAME events, so a combined
chi2 double-counts; they are reported separately here and never added. MiniBooNE's
Fig.8 selection is 200 < E_nu^QE < 1250 MeV while we cut on E_vis -- E_nu^QE is
angle-dependent, so the two selections are not identical (COS_EWIN).

Env: PORTAL (default all), NDEC, ERR_MODE=stat|quad, NORM=evis|cos,
     COS_EWIN="0.2,1.25" (GeV), FLUX=dk2nu
Out: output/MiniBooNE_fig2_costheta.png (+ .npz)
"""
import os, sys, math, importlib.util
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("DK2NU_FILE", "/home/shubham/nubeamHighSample.dk2nu.root")
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
# EXPORT, not just read. The portal configs resolve their own _PROC_DIR from
# SIREN_DNT_DIR and fall back to the INSTALLED siren package when it is unset --
# so a driver that merely reads the variable to load AnalyticRate leaves the
# configs pulling VectorPortal/DarkPrimakoff out of site-packages, which here are
# months stale (2026-06-11 / 2026-07-20). That is silent: the run completes and
# prints numbers computed from retired physics. Setting it makes the whole chain
# come from this source tree.
PKG = os.environ.setdefault(
    "SIREN_DNT_DIR",
    os.path.abspath(os.path.join(HERE, "..", "..", "processes", "DarkNewsTables")))

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m
    spec.loader.exec_module(m); return m

SA = load(os.path.join(PKG, "AnalyticRate.py"), "AnalyticRate")
DP = load(os.path.join(PKG, "DarkPrimakoff.py"), "DarkPrimakoff")
import miniboone_data as MB
import miniboone_costheta as MC
import duttakim_fig2 as DK

NDEC     = int(os.environ.get("NDEC", "300"))
ERR_MODE = os.environ.get("ERR_MODE", "stat")
NORM     = os.environ.get("NORM", "evis")
PORTALS  = os.environ.get("PORTAL", "scalar,pseudo,vector").split(",")
EWIN     = tuple(float(x) for x in os.environ.get("COS_EWIN", "0.2,1.25").split(","))
MESON_FN = SA._mesons_dk2nu if os.environ.get("FLUX", "dk2nu") == "dk2nu" else None
RNG      = np.random.default_rng(11)

CFG = {"scalar": ("ScalarPortal_MiniBooNE_multichannel.py", False),
       "pseudo": ("PseudoscalarPortal_MiniBooNE_multichannel.py", False),
       "vector": ("VectorPortal_MiniBooNE_fullchain.py", True)}
TITLE = {"scalar": r"Scalar ($\phi$ Dark Primakoff)",
         "pseudo": r"Pseudoscalar ($a$ Dark Primakoff)",
         "vector": r"Vector (double-mediator $\to e^+e^-$)"}


def simulate(portal):
    """Return (E_vis[GeV], weight[ev], cos_theta) for the OBSERVED particle."""
    cfg, is_vec = CFG[portal]
    S = load(os.path.join(HERE, cfg), "S_%s" % portal)
    fn = SA.analytic_vec_mb if is_vec else SA.analytic_sp_mb
    # scalar/pseudo: the paper sets g_e = 0, so only muon channels produce
    chans = list(S.CHANNELS) if is_vec else [c for c in S.CHANNELS if "mu" in c]
    Es, Ws, Cs = [], [], []
    for ch in chans:
        pdg, m_M, m_l, lp, nu, g = S.CHANNELS[ch]
        E, w, c = fn(S, ch, n_dec=NDEC, eff_mode="mb", return_cos=True, meson_fn=MESON_FN)
        E, w, c = np.asarray(E), np.asarray(w), np.asarray(c)
        if E.size == 0:
            print("  %-8s   (closed)" % ch); continue
        if not is_vec:
            # mediator direction -> photon direction, per channel (its own dp)
            dp = S.build_onshell_models(pdg, m_M, m_l, lp, nu)["models"]["primakoff"]._dp
            c = DP.smear_photon_beam(c, E, dp, RNG)
        Es.append(E); Ws.append(w); Cs.append(c)
        print("  %-8s %8d entries  %10.3f ev" % (ch, E.size, w.sum()), flush=True)
    if not Es:
        return (np.array([]),) * 3
    return np.concatenate(Es), np.concatenate(Ws), np.concatenate(Cs)


def amplitude(sig, exc, err):
    """Least-squares scale factor A >= 0 for sig against excess exc."""
    wgt = 1.0 / err ** 2
    den = np.sum(wgt * sig * sig)
    return max(np.sum(wgt * sig * exc) / den, 0.0) if den > 0 else 0.0


def panel(ax, portal, E, w, c):
    e_err = MB.errors(ERR_MODE)
    hE = np.histogram(E, bins=MB.EBINS, weights=w)[0]
    A_evis = amplitude(hE, MB.EXCESS, e_err)

    m = (E >= EWIN[0]) & (E <= EWIN[1])
    hC = np.histogram(c[m], bins=MC.EDGES, weights=w[m])[0]
    c_err = MC.errors(ERR_MODE)          # paper adds stat+syst in quadrature
    A_cos = amplitude(hC, MC.EXCESS, c_err)
    A = A_evis if NORM == "evis" else A_cos

    fit = A * hC
    chi2 = np.sum((MC.EXCESS - fit) ** 2 / c_err ** 2)
    chi2_null = np.sum(MC.EXCESS ** 2 / c_err ** 2)
    fwd = fit[MC.CENTRES > 0.9].sum() / fit.sum() if fit.sum() > 0 else float("nan")

    ax.stairs(MC.BKG + fit, MC.EDGES, fill=True, color="#c0504d", alpha=0.9,
              zorder=1, label="our signal (%s-normalised)" % NORM)
    ax.stairs(MC.BKG, MC.EDGES, fill=True, color="#cdab7e", zorder=2, label="MiniBooNE bkg")
    ax.stairs(MC.BKG + fit, MC.EDGES, fill=False, color="0.4", lw=0.8, zorder=3)
    ax.errorbar(MC.CENTRES, MC.DATA, yerr=c_err, fmt="o", color="k", ms=3.5,
                capsize=2, lw=1, zorder=5, label="MiniBooNE data (Fig.8)")
    # the paper's OWN stack for this portal, digitized from its Fig.2 (no pseudo panel)
    if portal in DK.SIG:
        ax.stairs(MC.BKG + DK.SIG[portal], MC.EDGES, fill=False, color="#1f6fb4",
                  lw=1.6, ls="--", zorder=4,
                  label="Dutta-Kim Fig.2 stack (%s)" % portal)
    ax.set_xlabel(r"$\cos\theta$  (photon / $e^+e^-$ wrt beam)")
    ax.set_ylabel("Counts")
    ax.set_xlim(-1, 1); ax.set_ylim(0, 1.12 * max((MC.BKG + fit).max(), MC.DATA.max()))
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title(TITLE[portal], fontsize=10)
    pk = DK.SIG.get(portal)
    ptxt = ("" if pk is None else
            "\npaper Fig.2: %.0f ev, %.1f%% fwd, last bin %.0f"
            % (pk.sum(), 100 * pk[MC.CENTRES > 0.9].sum() / pk.sum(), pk[-1]))
    txt = ("A = %.3g $\\times$ bench\nsignal = %.0f ev in [%.2f, %.2f] GeV, last bin %.0f\n"
           "forward frac = %.1f%% (data %.1f%%)\n$\\chi^2_{\\cos}$ = %.0f (null %.0f), 20 bins%s"
           % (A, fit.sum(), EWIN[0], EWIN[1], fit[-1], 100 * fwd,
              100 * MC.EXCESS[MC.CENTRES > 0.9].sum() / MC.EXCESS.sum(), chi2, chi2_null, ptxt))
    ax.text(0.03, 0.62, txt, transform=ax.transAxes, ha="left", va="top", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    return dict(A=A, A_evis=A_evis, A_cos=A_cos, hC=hC, hE=hE,
                chi2=chi2, chi2_null=chi2_null, fwd=fwd, n_sig=fit.sum())


def main():
    print("NDEC=%d  ERR_MODE=%s  NORM=%s  E-window=[%.2f, %.2f] GeV  flux=%s"
          % (NDEC, ERR_MODE, NORM, EWIN[0], EWIN[1], os.environ["DK2NU_FILE"]))
    print("data: excess %.1f ev, %.1f%% of it at cos>0.9"
          % (MC.EXCESS.sum(), 100 * MC.EXCESS[MC.CENTRES > 0.9].sum() / MC.EXCESS.sum()))
    fig, axes = plt.subplots(1, len(PORTALS), figsize=(6.0 * len(PORTALS), 5.0), squeeze=False)
    res = {}
    for ax, portal in zip(axes[0], PORTALS):
        print("\n%s ..." % portal.upper())
        E, w, c = simulate(portal)
        if E.size == 0:
            ax.set_title("%s (no events)" % portal); continue
        r = panel(ax, portal, E, w, c); res[portal] = r
        print("  -> A=%.4g (evis %.4g / cos %.4g)  chi2_cos=%.1f (null %.1f)  forward=%.1f%%"
              % (r["A"], r["A_evis"], r["A_cos"], r["chi2"], r["chi2_null"], 100 * r["fwd"]))
    fig.suptitle(r"MiniBooNE $\nu$-mode $\cos\theta$ -- our simulation vs FIG.8 of "
                 r"arXiv:2006.16883 (%s-normalised, %s errors)" % (NORM, ERR_MODE), fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(HERE, "output", "MiniBooNE_fig2_costheta.png")
    fig.savefig(out, dpi=140); plt.close(fig)
    np.savez(out.replace(".png", ".npz"),
             EDGES=MC.EDGES, DATA=MC.DATA, BKG=MC.BKG, EXCESS=MC.EXCESS, STAT=MC.STAT,
             EWIN=np.array(EWIN), NDEC=NDEC, NORM=NORM, ERR_MODE=ERR_MODE,
             **{"%s_%s" % (p, k): v for p, r in res.items()
                for k, v in r.items()})
    print("\nSaved -> %s" % out)


if __name__ == "__main__":
    main()
