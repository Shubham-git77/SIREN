"""SBND / ICARUS rates with the LArTPC efficiency systematic propagated.

WHY THIS EXISTS. The argon efficiency splits into two parts of very different
epistemic status, and quoting a single SBN number hides that:

  COMPUTED    photon pair-conversion in the fiducial volume (mean free path
              (9/7) X0 = 18 cm in argon) and shower containment, checked against
              the longitudinal shower depth t_max = X0 ln(E/Ec).
  ASSUMED     the reconstruction turn-on -- wire signal-to-noise, hit finding and
              shower clustering. This is a detector parameter. It is not derivable
              here and is currently a GENERIC-LAr placeholder, not an SBND or
              ICARUS selection efficiency.

Measured 2026-09-13: the SCALAR rate is dominated by the assumed part. Moving the
50% point from 50 to 150 MeV multiplies it by 0.35, because 67% of scalar events
fall below 150 MeV. The pseudoscalar moves by 0.89 and the vector by 0.74. So a
single scalar SBN number is a statement about the placeholder as much as about the
model, and it has to be quoted as a band.

This reads the saved (E_vis, cos theta) histograms, strips the default turn-on and
re-applies each variant, so no re-simulation is needed: the conversion and
containment factors are energy-independent at fixed geometry and cancel in the
ratio.

Out: output/sbn_efficiency_band.txt (+ .npz)
"""
import os, sys, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
PKG = os.environ.setdefault(
    "SIREN_DNT_DIR",
    os.path.abspath(os.path.join(HERE, "..", "..", "processes", "DarkNewsTables")))
spec = importlib.util.spec_from_file_location("AR", os.path.join(PKG, "AnalyticRate.py"))
SA = importlib.util.module_from_spec(spec); sys.modules["AR"] = SA; spec.loader.exec_module(SA)

DETS = [d.strip() for d in os.environ.get("DETS", "SBND,ICARUS").split(",")]
PORTALS = ("scalar", "pseudo", "vector")
VARIANTS = ("optimistic", "default", "conservative")

L = ["", "=" * 92,
     "  SBN RATES WITH THE LArTPC EFFICIENCY SYSTEMATIC",
     "=" * 92,
     "  The reconstruction turn-on is an ASSUMED detector parameter, not a computed",
     "  one. Rates are given for three turn-on curves spanning a defensible range;",
     "  the spread is the systematic that belongs on every SBN number below.",
     ""]
for nm in VARIANTS:
    p = SA.RECO_BAND[nm]
    L.append("    %-13s plateau %.2f, 50%% at %3.0f MeV, width %2.0f MeV, threshold %2.0f MeV"
             % (nm, p["plateau"], p["e50"]*1e3, p["w"]*1e3, p["ethr"]*1e3))
L += ["", "  %-9s %-8s %13s %13s %13s %14s"
      % ("detector", "portal", "optimistic", "default", "conservative", "band / default"), ""]

res = {}
for det in DETS:
    z = np.load(os.path.join("output", "%s_evis_costheta.npz" % det), allow_pickle=True)
    EC = 0.5 * (z["EBINS"][1:] + z["EBINS"][:-1])
    base = SA.reco_turnon(EC)                       # the curve the histogram was made with
    curves = dict(zip(VARIANTS, SA.reco_turnon_band(EC)))
    for p in PORTALS:
        h = z["%s_H2" % p].sum(axis=1)
        stripped = np.where(base > 0, h / np.where(base > 0, base, 1.0), 0.0)
        tot = {nm: float((stripped * curves[nm]).sum()) for nm in VARIANTS}
        res["%s_%s" % (det, p)] = tot
        d = tot["default"]
        L.append("  %-9s %-8s %13.4g %13.4g %13.4g   %+.0f%% / %+.0f%%"
                 % (det, p, tot["optimistic"], d, tot["conservative"],
                    100*(tot["optimistic"]/d - 1), 100*(tot["conservative"]/d - 1)))
    L.append("")
L += ["  The scalar band is wide because its spectrum sits inside the turn-on; the",
      "  pseudoscalar band is narrow because its spectrum does not. Quote the scalar",
      "  SBN rate as a range, or state the assumed turn-on alongside it.",
      "=" * 92]
txt = "\n".join(L)
print(txt)
open(os.path.join("output", "sbn_efficiency_band.txt"), "w").write(txt + "\n")
np.savez(os.path.join("output", "sbn_efficiency_band.npz"),
         **{k: np.array([v[n] for n in VARIANTS]) for k, v in res.items()},
         variants=np.array(VARIANTS, dtype=object))
print("\nwrote output/sbn_efficiency_band.{txt,npz}")
