"""E_vis and cos(theta) for SBND and ICARUS -- all three portals, absolute rates.

The MiniBooNE side of this analysis (fig2_costheta.py) had, until 2026-08-30, the
only physical angular prediction in the directory: analytic_*_mb returned an angle
and fig2_costheta smeared the scalar/pseudo MEDIATOR direction into the observed
PHOTON direction outside the engine. SBND and ICARUS had no cos(theta) at all --
report_detector dropped it -- so the SBN plots were E_vis only, and the vector's
chi' deflection at the upscatter was never applied on the box path.

This driver is the SBN twin of fig2_costheta.py. Everything the MiniBooNE fix
touched is now carried here through AnalyticRate.report_detector(return_cos=True):

  * scalar / pseudo : the reported angle is the outgoing PHOTON, obtained by
      rotating the mediator direction through the sampled Dark-Primakoff opening
      angle (t drawn from dsigma/dt). Reporting the mediator direction instead
      puts every event at cos = 1.
  * vector : the chi N -> chi' N upscatter runs in the NUCLEON limit (Dutta-Kim
      Table I: the double-mediator fit is done in the nucleon limit -- a statement
      about the regime, so it holds for argon as it does for carbon) and the chi'
      is DEFLECTED by an angle drawn from dsigma/dQ2 before chi' -> chi V1_sig.
  * scalar / pseudo channel set : g_e = 0 in the benchmark, so only K_mu / pi_mu
      produce. report_detector used to sum all four channels, which inflated the
      scalar/pseudo rate at every detector relative to the fits' own numbers.

DELIBERATELY NOT ported from MiniBooNE (they are Cherenkov-specific, not physics):
  * the <10 deg e+e- pair-separation cut -- MiniBooNE needs the two rings to merge
    into one electron-like ring. A LArTPC resolves the pair and separates 1 vs 2
    MIP by dE/dx, so a wide pair is signal there. Imposing it would cut every
    event below E_V1 = m_V1/tan(5 deg) ~ 194 MeV.
  * the MiniBooNE energy-dependent nu_e efficiency -- argon uses eff_mode="lartpc"
    (photon conversion + fiducial containment + EM-shower reco turn-on).

BASELINE CHECK: the rates are also reported as  N x L^2 / (POT x V_active), the
combination that is CONSTANT if the dark flux is broad compared with the detector
and the yield is pure inverse-square x volume. It is not constant here, and the
table says by how much: the mediator flux has a finite angular spread, so a near
detector intercepts a larger fraction of it than 1/L^2 alone predicts.

Env: NDEC (default 200), UPS_REGIME (incoherent|coherent), DK2NU_FILE,
     DETS (default SBND,ICARUS -- add MiniBooNE for the reference row),
     PORTALS (default scalar,pseudo,vector),
     COMBINE=0 to skip the overlay/scaling step (per-detector worker),
     COMBINE_ONLY=1 to build them from already-written per-detector npz
Out: output/<DET>_evis_costheta.png (+ .npz), output/SBN_evis_costheta_overlay.png,
     output/SBN_baseline_scaling.txt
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

NDEC    = int(os.environ.get("NDEC", "200"))
REGIME  = os.environ.get("UPS_REGIME", "incoherent")
DETS    = [d.strip() for d in os.environ.get("DETS", "SBND,ICARUS").split(",")]
PORTALS = [p.strip() for p in os.environ.get("PORTALS", "scalar,pseudo,vector").split(",")]

CFG = {
 "scalar": {"MiniBooNE": "ScalarPortal_MiniBooNE_multichannel.py",
            "SBND": "ScalarPortal_SBND_multichannel.py",
            "ICARUS": "ScalarPortal_ICARUS_multichannel.py", "vector": False},
 "pseudo": {"MiniBooNE": "PseudoscalarPortal_MiniBooNE_multichannel.py",
            "SBND": "PseudoscalarPortal_SBND_multichannel.py",
            "ICARUS": "PseudoscalarPortal_ICARUS_multichannel.py", "vector": False},
 "vector": {"MiniBooNE": "VectorPortal_MiniBooNE_fullchain.py",
            "SBND": "VectorPortal_SBND_fullchain.py",
            "ICARUS": "VectorPortal_ICARUS_fullchain.py", "vector": True},
}
TITLE = {"scalar": r"Scalar ($\phi$ Dark Primakoff, $\gamma$)",
         "pseudo": r"Pseudoscalar ($a$ Dark Primakoff, $\gamma$)",
         "vector": r"Vector (double-mediator, $e^+e^-$)"}
COLOR = {"scalar": "#1f6fb4", "pseudo": "#2e8b57", "vector": "#c0504d"}

# 25 MeV bins out to 2 GeV. The pseudoscalar spectrum is still substantial at
# 1.5 GeV -- the earlier 1.5 GeV top silently truncated it, so the histogram did
# not add up to the total printed beside it. Events above the top edge are CLIPPED
# INTO the last bin (an overflow bin, flagged on the axis) rather than dropped, so
# the drawn histogram always integrates to the quoted rate.
EBINS = np.linspace(0.0, 2.0, 81)          # GeV, visible energy (last = overflow)
CBINS = np.linspace(-1.0, 1.0, 41)         # cos(theta) wrt beam
ECEN  = 0.5 * (EBINS[1:] + EBINS[:-1])
CCEN  = 0.5 * (CBINS[1:] + CBINS[:-1])


def geometry(S, det):
    """(baseline L [m] from the BNB target, POT, active volume [m^3])."""
    if det == "MiniBooNE":
        c = np.asarray(S._BNB.DET_CENTER, float); pot = S.MINIBOONE_POT
        vol = 4.0 / 3.0 * math.pi * S.R_OIL ** 3
    elif det == "SBND":
        c = np.asarray(getattr(S, "SBND_CENTER", SA.DET), float); pot = S.SBND_POT
        vol = S._TPC_BOX_X * S._TPC_BOX_Y * S._TPC_BOX_Z
    else:
        cs = np.asarray(S.ICARUS_MODULE_CENTERS_BNB, float)
        c = cs.mean(axis=0); pot = S.ICARUS_POT
        vol = len(cs) * S._TPC_BOX_X * S._TPC_BOX_Y * S._TPC_BOX_Z
    return float(np.linalg.norm(c)), float(pot), float(vol)


def simulate(portal, det):
    cfg = CFG[portal]
    S = load(os.path.join(HERE, cfg[det]), "S_cur")
    L, pot, vol = geometry(S, det)
    res = SA.report_detector(S, "%s %s" % (portal, det), det.lower(),
                             vector=cfg["vector"], n_dec=NDEC, return_cos=True)
    E = np.concatenate([v[0] for v in res.values()])
    w = np.concatenate([v[1] for v in res.values()])
    c = np.concatenate([v[2] for v in res.values()])
    per_ch = {k: float(v[1].sum()) for k, v in res.items()}
    return dict(E=E, w=w, c=c, L=L, pot=pot, vol=vol, per_ch=per_ch,
                total=float(w.sum()),
                mE=float((E * w).sum() / w.sum()) if w.sum() > 0 else 0.0,
                fwd=float(w[c > 0.9].sum() / w.sum()) if w.sum() > 0 else float("nan"),
                medc=float(np.interp(0.5, np.cumsum(w[np.argsort(c)]) / w.sum(),
                                     np.sort(c))) if w.sum() > 0 else float("nan"))


def plot_det(det, saved, out):
    """Render the E_vis / cos(theta) panel grid from per-portal histograms.

    Kept separate from the engine run so the figure can be restyled from the
    saved npz (COMBINE_ONLY=1) without paying for the cascade again.
    """
    ports = [p for p in PORTALS if p in saved]
    fig, axes = plt.subplots(len(ports), 2, figsize=(11.5, 3.6 * len(ports)),
                             squeeze=False)
    for row, portal in zip(axes, ports):
        r = saved[portal]
        for ax, h, bins, xl in ((row[0], r["hE"], EBINS, r"$E_{\rm vis}$ [GeV]"),
                                (row[1], r["hC"], CBINS, r"$\cos\theta$ wrt beam")):
            ax.stairs(h, bins, fill=True, color=COLOR[portal], alpha=0.85)
            ax.stairs(h, bins, fill=False, color="0.3", lw=0.8)
            ax.set_xlabel(xl); ax.set_ylabel("events / %.2e POT" % r["pot"])
        row[0].annotate("last bin = overflow", (EBINS[-1], 0), xytext=(-4, 4),
                        textcoords="offset points", ha="right", va="bottom",
                        fontsize=7, color="0.45")
        # The angular distribution spans orders of magnitude between the forward
        # peak and the wide-angle tail; a linear axis shows only the peak, which
        # is exactly the part every portal agrees on. Log-y wherever the range
        # warrants it, so the tail that actually distinguishes them is visible.
        hC = r["hC"]; nz = hC[hC > 0]
        if nz.size and nz.max() / nz.min() > 50:
            row[1].set_yscale("log"); row[1].set_ylim(0.5 * nz.min(), 2.0 * nz.max())
        else:
            row[1].set_ylim(bottom=0)
        row[0].set_ylim(bottom=0)
        row[0].set_title("%s -- %s" % (det, TITLE[portal]), fontsize=10)
        row[1].set_title(r"$L$ = %.0f m from the BNB target" % r["L"], fontsize=10)
        txt = ("total = %.4g events\n$\\langle E_{\\rm vis}\\rangle$ = %.0f MeV\n"
               "forward (cos>0.9) = %.1f%%\nmedian cos = %.4f"
               % (r["total"], r["mE"] * 1e3, 100 * r["fwd"], r["medc"]))
        row[1].text(0.03, 0.96, txt, transform=row[1].transAxes, ha="left", va="top",
                    fontsize=8, bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    fig.suptitle("%s, BNB -- analytic $\\sigma N\\ell$ engine (NDEC=%d, vector regime=%s)"
                 % (det, NDEC, REGIME), fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, dpi=140); plt.close(fig)
    print("wrote %s" % out)


def det_figure(det, out):
    saved = {}
    for portal in PORTALS:
        print("\n%s / %s ..." % (det, portal.upper()), flush=True)
        r = simulate(portal, det); saved[portal] = r
        # One 2-D (E_vis, cos) histogram is the primary product: both marginals
        # come out of it, and so does any later E-window cut on the angle -- the
        # raw event arrays are far too large to keep (nK x NDEC per channel).
        Ecl = np.clip(r["E"], EBINS[0], EBINS[-1] - 1e-9)      # overflow into last bin
        r["H2"] = np.histogram2d(Ecl, r["c"], bins=[EBINS, CBINS], weights=r["w"])[0]
        r["hE"] = r["H2"].sum(axis=1)
        r["hC"] = r["H2"].sum(axis=0)
        print("  -> %.4e events, <E_vis>=%.0f MeV, forward=%.1f%%, median cos=%.4f"
              % (r["total"], r["mE"] * 1e3, 100 * r["fwd"], r["medc"]), flush=True)
    plot_det(det, saved, out)
    np.savez(out.replace(".png", ".npz"), EBINS=EBINS, CBINS=CBINS, NDEC=NDEC,
             regime=REGIME,
             **{"%s_%s" % (p, k): v for p, r in saved.items()
                for k, v in r.items() if k not in ("E", "w", "c", "per_ch")})
    return saved


def overlay(all_res, out):
    """Shape overlay: SBND vs ICARUS, area-normalised, one column per portal."""
    dets = [d for d in DETS if d in all_res]
    fig, axes = plt.subplots(2, len(PORTALS), figsize=(5.2 * len(PORTALS), 7.4),
                             squeeze=False)
    ls = {"SBND": "-", "ICARUS": "--", "MiniBooNE": ":"}
    for j, portal in enumerate(PORTALS):
        for det in dets:
            r = all_res[det][portal]
            for i, (h, cen, xl) in enumerate(((r["hE"], ECEN, r"$E_{\rm vis}$ [GeV]"),
                                              (r["hC"], CCEN, r"$\cos\theta$"))):
                n = h.sum()
                axes[i][j].plot(cen, h / n if n > 0 else h, ls[det], lw=1.6,
                                color=COLOR[portal] if det == "SBND" else "0.25",
                                label="%s (%.3g ev, L=%.0f m)" % (det, r["total"], r["L"]))
                axes[i][j].set_xlabel(xl); axes[i][j].set_ylabel("fraction of events")
        axes[0][j].set_title(TITLE[portal], fontsize=10)
        # Linear cos(theta) is all last-bin: every portal at every baseline puts
        # 20-70% of its events in the final 0.05 of cos, so the panel shows one
        # spike and nothing else. Log-y is what makes the wide-angle tail -- the
        # part that actually differs between portals -- visible at all.
        axes[1][j].set_yscale("log")
        for i in (0, 1):
            axes[i][j].legend(frameon=False, fontsize=7.5)
    fig.suptitle("SBN shape comparison -- same engine, same flux, different baseline",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out, dpi=140); plt.close(fig)
    print("wrote %s" % out)


def scaling_table(all_res):
    """N x L^2 / (POT x V) -- constant iff the yield is pure inverse-square x volume."""
    L = ["", "=" * 96,
         "  BASELINE SCALING -- is the rate consistent with the detector's distance?",
         "=" * 96,
         "  The dark flux leaves the BNB target and spreads. If it were broad compared",
         "  with every detector, the yield would be  POT x V_active / L^2  exactly, and",
         "  the last column would be the SAME number everywhere. Departures measure how",
         "  much of the flux each detector actually intercepts.",
         "",
         "  %-8s %-10s %8s %10s %11s %13s %12s" %
         ("portal", "detector", "L [m]", "V [m^3]", "POT", "events", "N L^2/(V POT)")]
    for portal in PORTALS:
        ref = None
        for det in DETS:
            if det not in all_res:
                continue
            r = all_res[det][portal]
            k = r["total"] * r["L"] ** 2 / (r["vol"] * r["pot"])
            ref = k if ref is None else ref
            L.append("  %-8s %-10s %8.1f %10.1f %11.3e %13.4e %12.4e  (%.2fx)" %
                     (portal, det, r["L"], r["vol"], r["pot"], r["total"], k, k / ref))
        L.append("  " + "-" * 92)
    L += ["  The ratio in brackets is against the FIRST detector listed.",
          "",
          "  SBND vs ICARUS is the meaningful comparison: same beamline, same POT, same",
          "  argon target, same lartpc efficiency, so the ratio isolates baseline and",
          "  shape. It comes out at 0.72-0.81 rather than 1.00, and bnb_distance_scaling.py",
          "  shows that is not an ICARUS geometry effect: sliding the SBND box ITSELF from",
          "  110 m to 600 m -- nothing else changed -- gives the same 0.72-0.77. The cause",
          "  is that the parents decay along the 50 m BNB pipe (flux-weighted <vz> ~ 9 m",
          "  for K+, 15 m for pi+), so the true source distance is z - <vz>: SBND is",
          "  effectively 12% closer than its 110 m label, ICARUS only 2% closer than 600 m.",
          "",
          "  MiniBooNE's row is NOT comparable in this column and its 0.02-0.06 must not be",
          "  read as a discrepancy. It differs in target (carbon, n = 3.63e22/cm3, vs argon",
          "  2.10e22 -- a factor 1.7 the other way), in selection (the MiniBooNE Cherenkov",
          "  efficiency runs 0.089-0.139 with a hard 140 MeV threshold, against a LArTPC",
          "  conversion x containment x reco of order 0.5-0.9), and for the vector in the",
          "  additional <10 deg e+e- pair cut (a further 2.6x). Those factors, not the",
          "  baseline, are what the small ratio is made of.",
          "=" * 96]
    txt = "\n".join(L)
    print(txt)
    open(os.path.join("output", "SBN_baseline_scaling.txt"), "w").write(txt + "\n")


def reload_det(det):
    """Re-read a per-detector npz written by an earlier det_figure run.

    The three detectors are independent, so the expensive part is run as three
    concurrent processes (COMBINE=0, one DETS= each) and stitched afterwards with
    COMBINE=1. Only the histograms and scalars are needed downstream -- the raw
    event arrays are not saved, and the overlay/scaling step never touches them.
    """
    p = os.path.join("output", "%s_evis_costheta.npz" % det)
    z = np.load(p, allow_pickle=True)
    out = {}
    for portal in PORTALS:
        keys = [k for k in z.files if k.startswith(portal + "_")]
        if not keys:
            continue
        out[portal] = {k[len(portal) + 1:]: (z[k].item() if z[k].shape == () else z[k])
                       for k in keys}
    print("reloaded %s (%s)" % (p, ", ".join(out)))
    return out


def main():
    print("NDEC=%d  regime=%s  dets=%s  portals=%s  flux=%s"
          % (NDEC, REGIME, ",".join(DETS), ",".join(PORTALS), os.environ["DK2NU_FILE"]))
    os.makedirs("output", exist_ok=True)
    combine = os.environ.get("COMBINE", "1") == "1"
    all_res = {}
    for det in DETS:
        if os.environ.get("COMBINE_ONLY", "0") == "1":
            all_res[det] = reload_det(det)
            plot_det(det, all_res[det],
                     os.path.join("output", "%s_evis_costheta.png" % det))
        else:
            all_res[det] = det_figure(det,
                os.path.join("output", "%s_evis_costheta.png" % det))
    if combine:
        overlay(all_res, os.path.join("output", "SBN_evis_costheta_overlay.png"))
        scaling_table(all_res)


if __name__ == "__main__":
    main()
