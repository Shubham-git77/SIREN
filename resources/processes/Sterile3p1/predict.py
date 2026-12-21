"""3+1 event predictions from flux tables x GENIE responses, with a fast template algebra.

For a detector, selection `sel` and reconstructed-energy binning, the expected count is

  N(Er) = POT V sum_nuc n_nuc sum_src sum_E [ sum_L phi_src(E,L) P(E,L) ] R[dst,nuc,sel](E -> Er)

P is linear in the cell-averaged S = <sin^2(1.267 dm2 L/E)>, so for each dm2 we form
Phi0_src(E) = sum_L phi and PhiS_src(E) = sum_L phi S once, project onto R, and every
(|Ue4|^2, |Umu4|^2) point is then a linear combination of fixed templates:

  CC, src -> dst (dst != src):   4 U_src U_dst                * TS[src->dst]
  CC, src -> src:                T0[src] - 4 U_src (1-U_src)  * TS[src->src]
  NC, src:                       T0nc[src] - 4 U_src U_s      * TSnc[src]       (U_s = 1-Ue-Um)

Neutrinos and antineutrinos (14,-14,12,-12) are treated separately (no CPV at one dm2),
and wrong-sign components ride along with the same probabilities.
"""
import os
import sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import detectors as D       # noqa: E402
import oscillation as O     # noqa: E402

CM2_TO_M2 = 1e-4
XS_UNIT = 1e-38 * CM2_TO_M2          # response tensors are in 1e-38 cm^2 / nucleus
PARTNER = {14: 12, 12: 14, -14: -12, -12: -14}
FL_KEY = {14: "mu", -14: "mu", 12: "e", -12: "e"}


class Detector:
    def __init__(self, name, flux_npz, resp_npz, ebins, selections):
        self.name = name
        self.cfg = D.get(name)
        z = np.load(flux_npz)
        self.flavours = [int(f) for f in z["flavours"]]
        self.E_edges = z["E_edges"]
        self.phi = z[name + "/phi"]                       # (flav, E, L)  nu/m^2/POT
        self.phi_err2 = z[name + "/phi_err2"]
        self.L_edges = z[name + "/L_edges"]
        self.V = self.cfg["volume"].volume                  # current FV; phi is a volume AVERAGE
        r = np.load(resp_npz)
        assert np.allclose(r["E_edges"], self.E_edges)
        self.ebins = np.asarray(ebins, float)
        self.selections = list(selections)
        # rebin response columns (E_reco) onto the analysis bins; keep E_true fine
        Ec = 0.5 * (self.E_edges[1:] + self.E_edges[:-1])
        col = np.digitize(Ec, self.ebins) - 1
        good = (col >= 0) & (col < len(self.ebins) - 1)
        nb = len(self.ebins) - 1
        Mreb = np.zeros((len(Ec), nb)); Mreb[np.flatnonzero(good), col[good]] = 1.0
        self.R = {}                                       # (flav, sel) -> (E_true, Er) summed over nuclei, x n_nuc
        for fl in (14, -14, 12, -12):
            for s in self.selections:
                acc = 0.0
                for nuc, n in self.cfg["targets"].items():
                    acc = acc + n * r[f"{fl}|{nuc}|{s}"] @ Mreb
                self.R[(fl, s)] = acc * XS_UNIT * self.V * self.cfg["pot"]
        Lc = 0.5 * (self.L_edges[1:] + self.L_edges[:-1])
        self._Llo, self._Lhi = self.L_edges[:-1][None, :], self.L_edges[1:][None, :]
        self._Elo, self._Ehi = self.E_edges[:-1][:, None], self.E_edges[1:][:, None]
        self.Phi0 = {fl: self.phi[i].sum(1) for i, fl in enumerate(self.flavours)}
        self._Lc = Lc

    # ---- templates -----------------------------------------------------
    def null(self):
        """No-oscillation prediction per selection: dict sel -> array(nb)."""
        out = {}
        for s in self.selections:
            out[s] = sum(self.Phi0[fl] @ self.R[(fl, s)] for fl in self.flavours)
        return out

    def templates(self, dm2):
        """Per-selection template pieces for one dm2 (see module docstring)."""
        S = O.avg_sin2(dm2, self._Llo, self._Lhi, self._Elo, self._Ehi)
        PhiS = {fl: (self.phi[i] * S).sum(1) for i, fl in enumerate(self.flavours)}
        T = {}
        for s in self.selections:
            nc = s.startswith("nc")
            d = {}
            for fl in self.flavours:
                d[("dis", fl)] = PhiS[fl] @ self.R[(fl, s)]          # times 4U(1-U) (CC) or 4 U U_s (NC)
                if not nc:
                    d[("app", fl)] = PhiS[fl] @ self.R[(PARTNER[fl], s)]   # src fl -> partner, times 4 Ue Um
            T[s] = d
        return T

    @staticmethod
    def combine(null, T, Ue2, Um2, app_only=False, sin2_2th=None):
        """Prediction dict sel -> array for given mixings.

        app_only=True drops every disappearance term (the conventional nu_mu->nu_e
        appearance-only analysis); then pass sin2_2th directly (Ue2/Um2 ignored).
        """
        U = {"e": Ue2, "mu": Um2}
        Us = 1.0 - Ue2 - Um2
        app = 4 * Ue2 * Um2 if sin2_2th is None else sin2_2th
        out = {}
        for s, d in T.items():
            nc = s.startswith("nc")
            n = null[s].copy()
            for (kind, fl), v in d.items():
                a = FL_KEY[fl]
                if kind == "dis":
                    if app_only:
                        continue
                    coef = 4 * U[a] * Us if nc else 4 * U[a] * (1 - U[a])
                    n = n - coef * v
                else:
                    n = n + app * v
            out[s] = n
        return out

    def predict(self, dm2, Ue2, Um2):
        return self.combine(self.null(), self.templates(dm2), Ue2, Um2)

    def components(self):
        """No-oscillation counts per (selection, source flavour) -- for the background table."""
        return {(s, fl): float((self.Phi0[fl] @ self.R[(fl, s)]).sum())
                for s in self.selections for fl in self.flavours}

    def appearance_full(self, sel="nue_cc"):
        """'Full transmutation' nu_mu -> nu_e (P = 1): the MiniBooNE 'fullosc' normalisation."""
        return sum(self.Phi0[fl] @ self.R[(PARTNER[fl], sel)] for fl in (14, -14))
