"""Corrected analytic event rates for ALL THREE detectors x ALL THREE portals.

Runs `AnalyticRate.report_detector`, which is the authoritative sigma*N*chord
engine (the SIREN directed sampler over-estimates 60-400x) with the right
geometry, POT, target and efficiency per detector:

  MiniBooNE  sphere / carbon,  MINIBOONE_POT, eff="mb"      (Cherenkov selection)
  SBND       box / argon,      SBND_POT,      eff="lartpc"  (EM-shower)
  ICARUS     box / argon,      ICARUS_POT,    eff="lartpc", summed over BOTH cryostats

WHAT CHANGED (2026-08-30) and where it does or does not reach:

  * VECTOR, all three detectors -- the chi N -> chi' N upscatter now runs in the
    NUCLEON limit (Dutta-Kim Table I caption: "we fit the data in the limit of
    nucleon (nucleus) scattering for the double-mediator scenario"). That is a
    statement about the scattering REGIME at m_V2 = 200 MeV, not about the target,
    so it applies to argon as well as carbon. Q_eff^2 goes Z^2*F_helm^2 -> Z and the
    recoiling mass goes from the nucleus to a free nucleon, which cuts the cross
    section and widens the chi' deflection. Run with UPS_REGIME=coherent to get the
    old numbers back.
  * VECTOR, all three -- the chi' deflection is now sampled from dsigma/dQ2 in
    analytic_vec too, not just analytic_vec_mb. Direction only; rates unaffected.
  * VECTOR, MiniBooNE ONLY -- eff_elike became the measured energy-dependent curve
    (was a flat 0.20) and the <10 deg e+e- pair cut is applied. Neither touches
    SBND/ICARUS: they use eff="lartpc", and the pair cut is a Cherenkov
    ring-merging requirement that a LArTPC does not have (it resolves the pair).
  * SCALAR / PSEUDO, all three -- the CHANNEL SET is now the benchmark's own.
    Dutta-Kim set g_e = 0 for the Dark-Primakoff portals, so K_e and pi_e produce
    nothing; report_detector used to sum all four channels regardless, which is
    why its scalar/pseudo totals sat above the numbers the MiniBooNE fits
    (fig2_costheta, scan_brute_grid) quote from the same engine -- those have
    always selected 'mu' channels. The vector keeps all four: it couples through
    the V1, not a charged-lepton Yukawa. Pass channels="all" to restore.
    Their efficiency and their dsigma/dt Primakoff angle were already correct.
  * ALL -- SIREN_DNT_DIR is now EXPORTED by this driver, not merely read. Without
    it the portal configs load VectorPortal/DarkPrimakoff from the INSTALLED
    siren package (stale since 2026-06-11 here) while AnalyticRate comes from the
    source tree, so half the physics silently reverts.

Env: NDEC (default 200), UPS_REGIME (incoherent|coherent), DK2NU_FILE
Out : output/all_detectors_rates.txt (+ .npz), and one
      output/<DET>_<portal>_analytic.npz per cell for plot_analytic.py
"""
import os, sys, importlib.util, math
import numpy as np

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
NDEC = int(os.environ.get("NDEC", "200"))

# (portal, config per detector, vector?)
CFG = {
 "scalar": (("ScalarPortal_MiniBooNE_multichannel.py", "ScalarPortal_SBND_multichannel.py",
             "ScalarPortal_ICARUS_multichannel.py"), False),
 "pseudo": (("PseudoscalarPortal_MiniBooNE_multichannel.py", "PseudoscalarPortal_SBND_multichannel.py",
             "PseudoscalarPortal_ICARUS_multichannel.py"), False),
 "vector": (("VectorPortal_MiniBooNE_fullchain.py", "VectorPortal_SBND_fullchain.py",
             "VectorPortal_ICARUS_fullchain.py"), True),
}
DETS = ("MiniBooNE", "SBND", "ICARUS")

def baseline(S, det):
    """Distance from the BNB target to the detector centre [m], and the POT used."""
    if det == "MiniBooNE":
        c = np.asarray(S._BNB.DET_CENTER, float); pot = S.MINIBOONE_POT
    elif det == "SBND":
        c = np.asarray(getattr(S, "SBND_CENTER", SA.DET), float); pot = S.SBND_POT
    else:
        c = np.mean(np.asarray(S.ICARUS_MODULE_CENTERS_BNB, float), axis=0); pot = S.ICARUS_POT
    return float(np.linalg.norm(c)), pot

rows = []
for portal, (cfgs, vec) in CFG.items():
    for det, cfg in zip(DETS, cfgs):
        for m in ("S_cur",):
            sys.modules.pop(m, None)
        S = load(os.path.join(HERE, cfg), "S_cur")
        L, pot = baseline(S, det)
        res = SA.report_detector(S, "%s %s" % (portal, det), det.lower(),
                                 vector=vec, n_dec=NDEC)
        tot = sum(w.sum() for (_, w) in res.values())
        Eall = np.concatenate([E for (E, _) in res.values()])
        wall = np.concatenate([w for (_, w) in res.values()])
        mE = (Eall * wall).sum() / wall.sum() if wall.sum() > 0 else 0.0
        rows.append((portal, det, L, pot, tot, mE * 1e3,
                     {k: v[1].sum() for k, v in res.items()}))
        # Also write the per-channel npz that plot_analytic.py consumes, so the
        # figures come from THIS engine run rather than a stale file. Same format
        # the portal scripts' --engine analytic path writes: <ch>_E / <ch>_w.
        np.savez(os.path.join("output", "%s_%s_analytic.npz" % (det, portal)),
                 **{("%s_%s" % (ch, k)): v
                    for ch, (E, w) in res.items()
                    for k, v in (("E", E), ("w", w))})

reg = os.environ.get("UPS_REGIME", "incoherent")
out = ["", "=" * 78,
       "  ANALYTIC EVENT RATES -- 3 detectors x 3 portals   (NDEC=%d, vector regime=%s)" % (NDEC, reg),
       "=" * 78,
       "  %-8s %-10s %9s %11s %14s %11s" % ("portal", "detector", "L [m]", "POT", "events", "<E_vis>")]
for portal, det, L, pot, tot, mE, _ in rows:
    out.append("  %-8s %-10s %9.1f %11.3e %14.4e %8.0f MeV" % (portal, det, L, pot, tot, mE))
out.append("=" * 78)
# per-baseline scaling check: rate should fall roughly as 1/L^2 x acceptance
out.append("  Rates are NOT a pure 1/L^2 scaling: the dark flux is forward-boosted, so the")
out.append("  solid-angle loss is partly offset by the detector's transverse size and by the")
out.append("  different target (carbon sphere vs argon box) and POT. Compare with care.")
txt = "\n".join(out)
print(txt)
os.makedirs("output", exist_ok=True)
open(os.path.join("output", "all_detectors_rates.txt"), "w").write(txt + "\n")
np.savez(os.path.join("output", "all_detectors_rates.npz"),
         rows=np.array([(p, d, L, pot, t, e) for p, d, L, pot, t, e, _ in rows], dtype=object),
         regime=reg, ndec=NDEC)
print("\nwrote output/all_detectors_rates.{txt,npz}")
