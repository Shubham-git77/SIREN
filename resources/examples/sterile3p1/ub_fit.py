"""MicroBooNE 3+1 predictions and chi2 from the public eLEE releases + SIREN BNB flux tables.

Method (as in PRL 129, 201801, with SIREN replacing the MiniBooNE BNB simulation):
the oscillation enters through flux-level ratios at MicroBooNE as a function of TRUE energy,

    Sbar_f(E)  = sum_L phi_f(E,L) S(E,L) / sum_L phi_f(E,L)      (f = nu_e or nu_mu family)
    r_app(E)   = sum_L phi_mu(E,L) S(E,L) / sum_L phi_e(E,L)      (nu_e CC response cancels)

with S the cell-averaged sin^2(1.267 dm2 L/E) and L the true decay-vertex-to-interaction
baseline from the dk2nu flux tables (tables/flux_BNB.npz, MicroBooNE FV).

DL 1e1p (arXiv:2110.14080): the released intrinsic-nu_e events (E_true, E_reco, w) are
reweighted, w -> w [1 - 4Ue(1-Ue) Sbar_e + 4 Ue Um r_app], and rescaled per reco bin to the
CONSTRAINED intrinsic prediction (constrained total - nu_mu background). nu_mu background is
not oscillated (the paper neglects nu_mu disappearance for this sample).
WC inclusive (arXiv:2110.13978): nu_e CC FC/PC and nu_mu CC FC/PC; each channel's signal is
multiplied per reco bin by <P> over the released E_true x E_reco resolution matrix;
backgrounds are kept. The 4-channel block of the unconstrained 7-channel covariance is used
as a FRACTIONAL covariance, so fitting the nu_mu channels jointly applies the constraint.
Statistics: CNP chi2 (Ji et al., arXiv:1903.07185) + systematic covariance. The paper used a
Poisson likelihood with MC-statistics and covariance nuisance terms; chi2 values will differ
somewhat, especially for the low-count DL sample.
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "processes", "Sterile3p1"))
import oscillation as O   # noqa: E402
import ub_data            # noqa: E402

FLUX = os.environ.get("FLUX_BNB", os.path.join(HERE, "tables", "flux_BNB.npz"))


class FluxRatios:
    """Sbar_e, Sbar_mu, r_app on the flux-table E grid for one detector."""

    def __init__(self, det="MicroBooNE", flux=FLUX):
        z = np.load(flux)
        self.E = z["E_edges"]; self.Ec = 0.5 * (self.E[1:] + self.E[:-1])
        phi = z[det + "/phi"]; L = z[det + "/L_edges"]
        fl = list(z["flavours"])
        self.phi_mu = phi[fl.index(14)] + phi[fl.index(-14)]
        self.phi_e = phi[fl.index(12)] + phi[fl.index(-12)]
        self._Llo, self._Lhi = L[:-1][None, :], L[1:][None, :]
        self._Elo, self._Ehi = self.E[:-1][:, None], self.E[1:][:, None]
        self._cache = {}

    def at(self, dm2):
        if dm2 not in self._cache:
            S = O.avg_sin2(dm2, self._Llo, self._Lhi, self._Elo, self._Ehi)
            ne = self.phi_e.sum(1); nm = self.phi_mu.sum(1)
            Se = np.where(ne > 0, (self.phi_e * S).sum(1) / np.where(ne > 0, ne, 1), 0.5)
            Sm = np.where(nm > 0, (self.phi_mu * S).sum(1) / np.where(nm > 0, nm, 1), 0.5)
            ra = np.where(ne > 0, (self.phi_mu * S).sum(1) / np.where(ne > 0, ne, 1), 0.0)
            self._cache[dm2] = (Se, Sm, ra)
        return self._cache[dm2]

    def interp(self, dm2, E):
        Se, Sm, ra = self.at(dm2)
        i = np.clip(np.searchsorted(self.E, E) - 1, 0, len(self.Ec) - 1)
        return Se[i], Sm[i], ra[i]

    def on_grid(self, dm2, edges):
        """Flux-weighted averages of Sbar/r_app over coarser true-energy bins (edges in GeV)."""
        Se, Sm, ra = self.at(dm2)
        ne = self.phi_e.sum(1); nm = self.phi_mu.sum(1)
        k = np.digitize(self.Ec, edges) - 1; nb = len(edges) - 1; ok = (k >= 0) & (k < nb)
        def avg(v, w):
            num = np.bincount(k[ok], (v * w)[ok], nb); den = np.bincount(k[ok], w[ok], nb)
            return np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
        # r_app on a coarse bin = sum phi_mu S / sum phi_e  (both summed over the bin)
        num = np.bincount(k[ok], (ra * ne)[ok], nb); den = np.bincount(k[ok], ne[ok], nb)
        return avg(Se, ne), avg(Sm, nm), np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)


def cnp_stat(D, P):
    P = np.maximum(P, 1e-9)
    return np.where(D > 0, 3.0 / (1.0 / np.maximum(D, 1e-9) + 2.0 / P), P / 2.0)


LIK = os.environ.get("UB_LIK", "cnp")       # 'cnp' or 'poisson' (PRL-style, nuisance-profiled)


_FI = {}


def poisson_nuisance(D, P, F):
    """-2 ln L, Poisson per bin with multiplicative nuisances alpha ~ N(1, F), profiled.

    f(alpha) = 2 sum[P a - D + D ln(D / (P a))] + (a-1)^T F^-1 (a-1); F regularised by 1e-4 I.
    This is the structure of PRL 129, 201801 (refs [17-19]) minus the finite-MC term.
    Minimised with L-BFGS-B, alpha in [1e-6, 20] (Newton stalls on empty-prediction bins).
    """
    from scipy.optimize import minimize
    P = np.maximum(P, 1e-9)
    key = id(F)
    if key not in _FI:
        _FI[key] = np.linalg.inv(F + 1e-4 * np.eye(len(F)))
    Fi = _FI[key]
    lnD = np.where(D > 0, D * np.log(np.where(D > 0, D, 1)), 0.0)

    def f(a):
        mu = P * a
        v = 2 * np.sum(mu - D + lnD - np.where(D > 0, D * np.log(mu), 0.0)) + (a - 1) @ Fi @ (a - 1)
        g = 2 * (P - D / a) + 2 * Fi @ (a - 1)
        return v, g
    r = minimize(f, np.ones_like(P), jac=True, method="L-BFGS-B",
                 bounds=[(1e-6, 20.0)] * len(P), options=dict(maxiter=2000, ftol=1e-12, gtol=1e-8))
    return float(r.fun)


def chi2_cov(D, P, F):
    if LIK == "poisson":
        return poisson_nuisance(D, P, F)
    C = np.diag(cnp_stat(D, P)) + F * np.outer(P, P)
    r = D - P
    return float(r @ np.linalg.solve(C, r))


class DL:
    def __init__(self, fr):
        self.fr = fr; d = ub_data.load_dl(); self.d = d
        self.ib = np.digitize(d["sim_Ereco"], d["edges"]) - 1
        ok = (self.ib >= 0) & (self.ib < len(d["data"]))
        self.ok = ok
        hw = np.bincount(self.ib[ok], d["sim_w"][ok], len(d["data"]))
        self.k = np.where(hw > 0, d["nue_intr"] / np.where(hw > 0, hw, 1), 0.0)   # constraint factor
        self.null = d["bkg_tot"]

    def predict(self, dm2, Ue2, Um2):
        d = self.d
        Se, Sm, ra = self.fr.interp(dm2, d["sim_Etrue"])
        w = d["sim_w"] * (1 - 4 * Ue2 * (1 - Ue2) * Se + 4 * Ue2 * Um2 * ra)
        h = np.bincount(self.ib[self.ok], w[self.ok], len(d["data"]))
        return d["numu_bkg"] + self.k * h

    def components(self, dm2, Ue2, Um2):
        d = self.d
        Se, Sm, ra = self.fr.interp(dm2, d["sim_Etrue"])
        h = lambda w: self.k * np.bincount(self.ib[self.ok], w[self.ok], len(d["data"]))
        return dict(numu_misid=d["numu_bkg"], intrinsic=h(d["sim_w"] * (1 - 4 * Ue2 * (1 - Ue2) * Se)),
                    app=h(d["sim_w"] * 4 * Ue2 * Um2 * ra))

    def chi2(self, dm2, Ue2, Um2):
        return chi2_cov(self.d["data"], self.predict(dm2, Ue2, Um2), self.d["fraccov"])

    def chi2_null(self):
        return chi2_cov(self.d["data"], self.null, self.d["fraccov"])


class WC:
    TRUE_EDGES = np.arange(0, 3.0001, 0.05)

    def __init__(self, fr):
        self.fr = fr; w = ub_data.load_wc(); self.w = w
        self.chans = ub_data.WC_CHANNELS
        self.D, self.S, self.B = [], [], []
        for c in self.chans:
            v = w["channels"][c]
            keys = list(v)
            dk = [k for k in keys if k.endswith("Data")][0]
            bk = [k for k in keys if k.endswith("Unconstrained Background Prediction")][0]
            sb = [k for k in keys if k.endswith("Unconstrained Signal+Background Prediction")][0]
            self.D.append(v[dk]); self.B.append(v[bk]); self.S.append(v[sb] - v[bk])
        self.D = np.concatenate(self.D); P0 = np.concatenate(self.S) + np.concatenate(self.B)
        nb = ub_data.WC_NBINS * len(self.chans)
        C = w["cov7"][:nb, :nb]
        den = np.outer(P0, P0)
        self.F = np.where(den > 0, C / np.where(den > 0, den, 1), 0.0)
        self.P0 = P0
        # reco 0.05-GeV bins -> analysis bins (0.1 GeV, last = overflow >= 2.5)
        self.map = np.minimum(np.arange(60) // 2, ub_data.WC_NBINS - 1)
        self.M = {}
        for c in self.chans:
            R = w["resolution"][c]                                        # [true, reco]
            A = np.zeros((60, ub_data.WC_NBINS))
            for r in range(60):
                A[:, self.map[r]] += R[:, r]
            A /= np.maximum(A.sum(0, keepdims=True), 1e-300)              # P(true | reco bin)
            self.M[c] = A

    def predict(self, dm2, Ue2, Um2):
        Se, Sm, ra = self.fr.on_grid(dm2, self.TRUE_EDGES)
        Pee = 1 - 4 * Ue2 * (1 - Ue2) * Se + 4 * Ue2 * Um2 * ra     # intrinsic survival + appearance (per nu_e)
        Pmm = 1 - 4 * Um2 * (1 - Um2) * Sm
        out = []
        for c, s, b in zip(self.chans, self.S, self.B):
            f = (Pee if c.startswith("nu_e") else Pmm) @ self.M[c]
            out.append(s * f + b)
        return np.concatenate(out)

    def components(self, dm2, Ue2, Um2):
        """Per channel: intrinsic (after disappearance), appeared nu_e, background (kept)."""
        Se, Sm, ra = self.fr.on_grid(dm2, self.TRUE_EDGES)
        out = {}
        for c, s, b in zip(self.chans, self.S, self.B):
            if c.startswith("nu_e"):
                out[c] = dict(intrinsic=s * ((1 - 4 * Ue2 * (1 - Ue2) * Se) @ self.M[c]),
                              app=s * ((4 * Ue2 * Um2 * ra) @ self.M[c]), bkg=b)
            else:
                out[c] = dict(numu=s * ((1 - 4 * Um2 * (1 - Um2) * Sm) @ self.M[c]), bkg=b)
        return out

    def chi2(self, dm2, Ue2, Um2):
        return chi2_cov(self.D, self.predict(dm2, Ue2, Um2), self.F)

    def chi2_null(self):
        return chi2_cov(self.D, self.P0, self.F)


if __name__ == "__main__":
    fr = FluxRatios()
    dl, wc = DL(fr), WC(fr)
    print(f"DL null chi2 {dl.chi2_null():.2f} / {len(dl.d['data'])} bins;  WC null chi2 {wc.chi2_null():.2f} / {len(wc.D)} bins")
    for name, (m, ue, um) in {"MB-only": (0.191, 0.021, 0.5), "CCQE combo": (0.209, 0.016, 0.5),
                              "WC combo": (0.033, 0.5, 0.5)}.items():
        print(f"{name:11s} DL chi2 {dl.chi2(m, ue, um):7.2f}  WC chi2 {wc.chi2(m, ue, um):7.2f}")
        print("   DL pred", dl.predict(m, ue, um).round(2))
