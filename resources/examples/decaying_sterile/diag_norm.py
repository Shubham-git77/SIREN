"""Absolute normalisation check: MiniBooNE fullosc ntuple (full nu_mu->nu_e transmutation, nu mode) vs SIREN
dk2nu flux x GENIE mb_nue_ccqe response for the same transmutation at MiniBooNE; and SIREN vs the WC release
for the intrinsic nu_e CC at MicroBooNE."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MB_OSC_MISID", "0")
import numpy as np, hkz, mb_fit
import predict as PR, sensitivity as SE
mb = hkz.MiniBooNE(); m = mb.modes[0]
d = PR.Detector("MiniBooNE", os.environ["FLUX_BNB"], os.environ["RESP"], mb_fit.E_EDGES, ["mb_nue_ccqe"])
sir = d.appearance_full("mb_nue_ccqe")
print("MB fullosc (ntuple) per bin :", np.round(m.m.fullosc, 0), "total", round(m.m.fullosc.sum()))
print("MB SIREN transmutation      :", np.round(sir, 0), "total", round(sir.sum()), " ratio ntuple/SIREN", round(m.m.fullosc.sum() / sir.sum(), 3))
intr = d.null()["mb_nue_ccqe"]
print("MB intrinsic: SIREN", round(intr.sum()), " vs release-derived", round(m.m.intr.sum()))
ub = hkz.MicroBooNE()
du = PR.Detector("MicroBooNE", os.environ["FLUX_BNB"], os.environ["RESP"], np.arange(0, 2.61, 0.1), ["nue_cc"])
du.cfg["pot"] = 6.369e20
print("uB nue CC intrinsic: SIREN (FV, no eff)", round(du.null()["nue_cc"].sum() * 6.369 / 6.86), " WC FC+PC signal", round(ub.wc.S[0].sum() + ub.wc.S[1].sum()))
