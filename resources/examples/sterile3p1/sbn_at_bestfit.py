"""What SBND (BNB) and ICARUS (NuMI) would see at the 3+1 points the data prefer.

Points: our MB / MB+DL / MB+WC best fits (out/fit_*.npz) and the PRL 129,201801 Table I fits.
For each: Asimov Delta chi2 (sensitivity.py systematics) for SBND, ICARUS-NuMI, SBND+uB and all,
and the predicted nu_e-like / nu_mu-CC spectra vs no oscillation (out/sbn_at_bestfit.png).
"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sensitivity as S  # noqa: E402

OUT = os.environ.get("OUT", "out")


def points():
    pts = {}
    for f in ("MB", "MB+DL", "MB+WC"):
        p = os.path.join(OUT, f"fit_{f}.npz")
        if os.path.exists(p):
            b = json.loads(str(np.load(p)["best"]))
            pts[f"ours {f}"] = (b["dm2"], b["Ue2"], b["Um2"])
    pts.update({"PRL " + k: v for k, v in S.PRL_BEST.items()})
    return pts


if __name__ == "__main__":
    dets = S.load()
    combos = {"SBND": ["SBND"], "ICARUS_NuMI": ["ICARUS"], "SBND+MicroBooNE": ["SBND", "MicroBooNE"],
              "SBND+uB+ICARUS": ["SBND", "MicroBooNE", "ICARUS"]}
    cbs = {k: S.Combo(dets, v) for k, v in combos.items()}
    pts = points()
    table = {p: {c: round(cb.chi2(*v), 1) for c, cb in cbs.items()} for p, v in pts.items()}
    print(json.dumps(table, indent=1))
    json.dump(table, open(os.path.join(OUT, "sbn_at_bestfit.json"), "w"), indent=1)

    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    for col, d in enumerate(("SBND", "ICARUS")):
        det = dets[d]; e = det.ebins; c = 0.5 * (e[1:] + e[:-1]); w = np.diff(e)
        null = det.null()
        nue0 = null["nue_cc"] + null["nc_gamma"] + null["numu_gamma"]
        axs[0, col].step(e, np.r_[nue0, nue0[-1]] / np.r_[w, w[-1]], where="post", color="k", lw=2, label="no oscillation")
        axs[1, col].step(e, np.ones(len(e)), where="post", color="k", lw=2)
        for k, (name, v) in enumerate(pts.items()):
            pr = det.predict(*v)
            nue = pr["nue_cc"] + pr["nc_gamma"] + pr["numu_gamma"]
            ls = "-" if name.startswith("ours") else "--"
            axs[0, col].step(e, np.r_[nue, nue[-1]] / np.r_[w, w[-1]], where="post", ls=ls, color=f"C{k}",
                             label=f"{name} (dm2={v[0]:.3g}, Ue={v[1]:.3g}, Um={v[2]:.3g})")
            r = pr["numu_cc"] / null["numu_cc"]
            axs[1, col].step(e, np.r_[r, r[-1]], where="post", ls=ls, color=f"C{k}")
        beam = "BNB" if d == "SBND" else "NuMI"
        axs[0, col].set_title(f"{d} ({beam}, {det.cfg['pot']:.3g} POT): nu_e-like selection")
        axs[0, col].set_ylabel("events / GeV"); axs[0, col].set_yscale("log")
        axs[1, col].set_title(f"{d}: nu_mu CC, 3+1 / no oscillation")
        axs[1, col].set_ylabel("ratio"); axs[1, col].set_xlabel("reconstructed E [GeV]")
        for a in axs[:, col]:
            a.grid(alpha=.3)
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "sbn_at_bestfit.png"), dpi=130)
    print("wrote", os.path.join(OUT, "sbn_at_bestfit.png"))
