"""Projected 3+1 sensitivities (Asimov, null truth) for SBND (BNB), ICARUS (NuMI), MicroBooNE (BNB).

Each detector contributes two samples, both in reconstructed energy:
  nu_e-like = nue_cc (intrinsic + appeared) + nc_gamma + numu_gamma misID backgrounds
  nu_mu CC  = numu_cc (disappearance; also pins flux x xsec normalisation)
chi2(theta) = (N(theta) - N0)^T C^-1 (N(theta) - N0),  C = diag(N0) + C_syst(N0)
with C_syst from random universes (see `syst_cov`). Dirt and cosmic backgrounds (BNB only)
enter the covariance with the SBN-proposal totals and an ASSUMED exp(-E/0.3 GeV) shape.

Outputs (OUT dir): chi2 cube npz per detector combination, contour PNGs and a rates table.
Env: FLUX_BNB, FLUX_NUMI, RESP (npz paths), OUT, NDM (dm2 points), NU (|U|^2 points).
"""
import os
import sys
import json
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "processes", "Sterile3p1"))
import predict as P  # noqa: E402

FLUX = {"BNB": os.environ.get("FLUX_BNB", "flux_BNB.npz"), "NuMI": os.environ.get("FLUX_NUMI", "flux_NuMI.npz")}
RESP = os.environ.get("RESP", "response_lar.npz")
OUT = os.environ.get("OUT", "out"); os.makedirs(OUT, exist_ok=True)
SELS = ["nue_cc", "nc_gamma", "numu_gamma", "numu_cc"]
EBINS = {"BNB": np.round(np.arange(0.2, 3.0001, 0.2), 3), "NuMI": np.round(np.arange(0.2, 5.0001, 0.3), 3)}
DETS = {"SBND": "BNB", "MicroBooNE": "BNB", "ICARUS": "NuMI"}

# systematic model (fractional, 1 sigma)
SYS = dict(flux_norm=0.15, flux_shape=0.10, xs_norm=0.10, xs_shape=0.05, gamma_bkg=0.20, det=0.03, ext=0.50,
           uncorr=float(os.environ.get("SYS_UNCORR", 0.02)))     # uncorr: per bin, sample and detector
# SBN proposal (arXiv:1503.01520) Table IX: dirt, cosmogenic (after the time cut), POT of that table
EXTERNAL = {"SBND": (44, 9, 6.6e20), "MicroBooNE": (47, 11, 13.2e20), "ICARUS_BNB": (67, 10, 6.6e20)}
N_UNIV = 4000


def load():
    return {d: P.Detector(d, FLUX[b], RESP, EBINS[b], SELS) for d, b in DETS.items()}


def samples(pred):
    """Collapse selections to the two fitted samples."""
    nue = pred["nue_cc"] + pred["nc_gamma"] + pred["numu_gamma"]
    return np.concatenate([nue, pred["numu_cc"]])


def external(d, det):
    """Dirt + cosmic nu_e-like events per bin (no estimate for ICARUS on NuMI: zero)."""
    e = det.ebins
    if d not in EXTERNAL:
        return np.zeros(len(e) - 1)
    dirt, cos, pot = EXTERNAL[d]
    s = np.exp(-e[:-1] / 0.3) - np.exp(-e[1:] / 0.3)
    return (dirt + cos) * det.cfg["pot"] / pot * s / s.sum()


def total_cov(dets, null_parts, seed=5):
    """Statistical + systematic covariance including the external backgrounds and the uncorrelated per-bin error."""
    ext = np.concatenate([np.r_[external(d, dets[d]), np.zeros(len(dets[d].ebins) - 1)] for d in dets])
    N = np.concatenate([samples(null_parts[d]) for d in dets]) + ext
    C = syst_cov(dets, null_parts, np.random.default_rng(seed)) + np.diag(N + (SYS["uncorr"] * N) ** 2)
    i = 0
    for d in dets:
        n = 2 * (len(dets[d].ebins) - 1); v = np.zeros(len(N)); v[i:i + n] = SYS["ext"] * ext[i:i + n]
        C += np.outer(v, v); i += n
    return C


def syst_cov(dets, null_parts, rng):
    """Covariance over the concatenated [det1 nue, det1 numu, det2 ...] vector.

    Universes multiply each component by
      flux:  (1 + flux_norm a_beam + flux_shape * Legendre(E; b_beam))  -- shared per beam
      xsec:  (1 + xs_norm c + xs_shape Legendre(E; e))                   -- shared by all Ar detectors
      gamma: (1 + gamma_bkg g)  on nc_gamma + numu_gamma                 -- shared (misID is a LAr property)
      det:   (1 + det h_det)                                             -- per detector
    """
    names = list(dets)
    blocks = []
    for d in names:
        e = dets[d].ebins; x = (0.5 * (e[1:] + e[:-1]) - e[0]) / (e[-1] - e[0]) * 2 - 1
        blocks.append((d, DETS[d], x))
    tot = []
    for _ in range(N_UNIV):
        a = {b: rng.normal() for b in ("BNB", "NuMI")}
        bshape = {b: rng.normal(size=3) for b in ("BNB", "NuMI")}
        c = rng.normal(); eshape = rng.normal(size=3); g = rng.normal()
        vec = []
        for d, beam, x in blocks:
            leg = lambda co: co[0] * x + co[1] * 0.5 * (3 * x * x - 1) + co[2] * 0.5 * (5 * x ** 3 - 3 * x)
            fl = 1 + SYS["flux_norm"] * a[beam] + SYS["flux_shape"] * leg(bshape[beam]) / np.sqrt(3)
            xs = 1 + SYS["xs_norm"] * c + SYS["xs_shape"] * leg(eshape) / np.sqrt(3)
            h = 1 + SYS["det"] * rng.normal()
            p = null_parts[d]
            nue = (p["nue_cc"] + (p["nc_gamma"] + p["numu_gamma"]) * (1 + SYS["gamma_bkg"] * g)) * fl * xs * h
            numu = p["numu_cc"] * fl * xs * h
            vec.append(np.concatenate([nue, numu]))
        tot.append(np.concatenate(vec))
    tot = np.array(tot)
    return np.cov(tot, rowvar=False)


class Combo:
    """Precomputed null, covariance inverse and per-dm2 templates for a detector combination."""

    def __init__(self, dets, names):
        self.dets = {d: dets[d] for d in names}; self.names = list(names)
        self.nulls = {d: dets[d].null() for d in names}
        self.N0 = np.concatenate([samples(self.nulls[d]) for d in names])
        self.C = total_cov(self.dets, self.nulls)
        self.Ci = np.linalg.inv(self.C)
        self._T = {}

    def T(self, dm2):
        if dm2 not in self._T:
            self._T[dm2] = {d: self.dets[d].templates(dm2) for d in self.names}
        return self._T[dm2]

    def chi2(self, dm2, Ue2=0.0, Um2=0.0, app_only=False, s2=None):
        T = self.T(dm2)
        N = np.concatenate([samples(P.Detector.combine(self.nulls[d], T[d], Ue2, Um2, app_only, s2)) for d in self.names])
        r = N - self.N0
        return float(r @ self.Ci @ r)


# PRL 129, 201801 best fits (Table I): name -> (dm2, |Ue4|^2, |Umu4|^2)
PRL_BEST = {"MiniBooNE only": (0.191, 0.021, 0.500),
            "MB + uB CCQE (DL)": (0.209, 0.016, 0.500),
            "MB + uB inclusive (WC)": (0.033, 0.500, 0.500)}


def planes(cb, dm2s, s2s, us):
    app = np.array([[cb.chi2(m, app_only=True, s2=s) for s in s2s] for m in dm2s])
    dis_e = np.array([[cb.chi2(m, Ue2=u, Um2=0.0) for u in us] for m in dm2s])
    dis_m = np.array([[cb.chi2(m, Ue2=0.0, Um2=u) for u in us] for m in dm2s])
    return app, dis_e, dis_m


def rates_table(dets):
    rows = []
    for d, det in dets.items():
        comp = det.components(); n = det.null()
        app = det.appearance_full("nue_cc")
        rows.append(dict(det=d, pot=det.cfg["pot"], fv_m3=round(det.V, 2),
                         numu_cc=round(float(n["numu_cc"].sum())),
                         nue_cc_intrinsic=round(float(n["nue_cc"].sum())),
                         nc_gamma=round(float(n["nc_gamma"].sum())),
                         numu_gamma=round(float(n["numu_gamma"].sum())),
                         fullosc_nue=round(float(app.sum())),
                         ratio_nue_numu_flux=float(comp[("nue_cc", 12)] / max(comp[("numu_cc", 14)], 1))))
    return rows


if __name__ == "__main__":
    t0 = time.time()
    dets = load()
    rows = rates_table(dets)
    print(json.dumps(rows, indent=1))
    json.dump(rows, open(os.path.join(OUT, "rates.json"), "w"), indent=1)
    dm2s = np.logspace(-2, 2, int(os.environ.get("NDM", 61)))
    s2s = np.logspace(-4, 0, int(os.environ.get("NU", 61)))
    us = np.logspace(-3, np.log10(0.5), int(os.environ.get("NU", 61)))
    combos = {"SBND": ["SBND"], "ICARUS_NuMI": ["ICARUS"], "MicroBooNE": ["MicroBooNE"],
              "SBND+MicroBooNE": ["SBND", "MicroBooNE"], "SBND+uB+ICARUS": ["SBND", "MicroBooNE", "ICARUS"]}
    best = {}
    for name in (sys.argv[1:] or list(combos)):
        cb = Combo(dets, combos[name])
        app, de, dmu = planes(cb, dm2s, s2s, us)
        best[name] = {k: cb.chi2(*v) for k, v in PRL_BEST.items()}
        np.savez_compressed(os.path.join(OUT, f"planes_{name}.npz"), app=app, dis_e=de, dis_mu=dmu,
                            dm2=dm2s, s2=s2s, u=us, N0=cb.N0, C=cb.C, sys=json.dumps(SYS))
        print(f"{name}: PRL best-fit chi2 " + ", ".join(f"{k}: {v:.1f}" for k, v in best[name].items())
              + f"   ({time.time() - t0:.0f} s)", flush=True)
    json.dump(best, open(os.path.join(OUT, "prl_bestfit_chi2.json"), "w"), indent=1)
