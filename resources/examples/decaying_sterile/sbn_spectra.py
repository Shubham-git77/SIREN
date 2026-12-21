"""SBND, ICARUS (BNB 600 m) and ICARUS (NuMI) nu_e CC and nu_mu CC spectra at HKZ Table I benchmarks.

Rows: detectors. Columns: nu_e CC true-flavour selection split into intrinsic (after disappearance +
regeneration), oscillation appearance, decay appearance; and the nu_mu CC ratio to no-new-physics.
"""
import os
import sys
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("MB_OSC_MISID", "0")
import hkz  # noqa: E402
from hkz import Params  # noqa: E402

OUT = os.environ.get("OUT", os.path.join(HERE, "out"))
BENCH = {"Model I  g=2.5, 29 eV², Ue²=2.1e-2, Uμ²=9.8e-3": Params("I", 29, 2.1e-2, 9.8e-3, 2.5),
         "Model II g_e=1e-3, 2.7 keV², Uμ²=1.2e-2": Params("II", 2.7e6, 0.0, 1.2e-2, 1e-3),
         "3+1 osc 0.18 eV², Ue²=3.1e-2, Uμ²=0.42": Params("osc", 0.18, 3.1e-2, 0.42)}
DETS = {"SBND (BNB, 110 m)": "SBND", "ICARUS (BNB, 600 m)": "ICARUS_BNB", "ICARUS (NuMI, off-axis)": "ICARUS"}

if __name__ == "__main__":
    S = {k: hkz.SBN([v]) for k, v in DETS.items()}
    fig, ax = plt.subplots(len(DETS), 2 * len(BENCH), figsize=(5 * len(BENCH) * 2 * 0.62, 3.4 * len(DETS)))
    summary = {}
    for r, (dl, s) in enumerate(S.items()):
        d = s.names[0]; det = s.dets[d]; e = det.ebins; w = np.diff(e)
        n0 = s.nulls[d]
        for c, (bl, p) in enumerate(BENCH.items()):
            x = s.pred(d, p, split=True)
            a = ax[r, 2 * c]
            b = np.zeros(len(w))
            for k, lab, col in (("nue_cc:surv", "intrinsic ν_e (osc.)", "salmon"), ("nue_cc:dec_regen", "ν_e regeneration (decay)", "gold"),
                                ("nue_cc:osc_app", "ν_μ→ν_e (osc)", "tab:green"), ("nue_cc:dec_app", "ν_μ→ν_e (decay)", "tab:blue")):
                a.bar(e[:-1], x[k] / w, width=w, bottom=b, align="edge", color=col, label=lab, alpha=.85); b = b + x[k] / w
            a.step(e, np.r_[n0["nue_cc"], n0["nue_cc"][-1]] / np.r_[w, w[-1]], where="post", color="k", ls="--", label="no new physics")
            a.set_title(f"{dl}\n{bl}", fontsize=8); a.set_xlabel(r"$E_{reco}$ [GeV]"); a.set_ylabel(r"$\nu_e$ CC events / GeV")
            if r == 0 and c == 0:
                a.legend(fontsize=7)
            a2 = ax[r, 2 * c + 1]
            a2.step(e, np.r_[x["numu_cc"] / n0["numu_cc"], (x["numu_cc"] / n0["numu_cc"])[-1]], where="post", color="k")
            a2.axhline(1, color="grey", lw=.5); a2.set_ylim(0.9, 1.02)
            a2.set_title(f"{dl}: ν_μ CC / no-NP", fontsize=8); a2.set_xlabel(r"$E_{reco}$ [GeV]")
            summary.setdefault(bl, {})[dl] = dict(
                nue_null=float(n0["nue_cc"].sum()), nue_app_osc=float(x["nue_cc:osc_app"].sum()),
                nue_app_dec=float(x["nue_cc:dec_app"].sum()), nue_regen=float(x["nue_cc:dec_regen"].sum()),
                nue_surv=float(x["nue_cc:surv"].sum()), numu_ratio=float(x["numu_cc"].sum() / n0["numu_cc"].sum()),
                asimov_chi2=s.chi2(p), pot=det.cfg["pot"])
    fig.tight_layout(); fn = os.path.join(OUT, "sbn_spectra.png"); fig.savefig(fn, dpi=110)
    json.dump(summary, open(os.path.join(OUT, "sbn_spectra.json"), "w"), indent=1)
    print(fn); print(json.dumps(summary, indent=1))
