"""MiniBooNE 3+1 fit from the public HEPData record ins1804293 (arXiv:2006.16883).

The record carries MiniBooNE's own full-transmutation ("fullosc") ntuples -- per event
E_nu(true), L (stored in cm despite the 'meters' label), E_vis and weight -- plus data,
backgrounds, nu_mu CCQE samples and the 30x30 (nu mode) / 60x60 (combined) fractional
covariance. This is the input PRL 129, 201801 reweights, so the appearance term is exact:

    signal_b = sum_{events in b} w P_mue(L, E)

What the release does NOT carry is the background composition, so the intrinsic-nu_e share
of each nu_e-background bin and the true-energy spread behind each nu_mu-CCQE bin come from
SIREN: dk2nu flux tables at MiniBooNE x GENIE (mb_nue_ccqe / mb_numu_ccqe E_QE responses):

    intrinsic_b = fullosc_b(P=1) * [sum_E phi_e  sigma_e R_e(E->b)] / [sum_E phi_mu sigma_e R_e(E->b)]

(the nu_e CC response cancels in the ratio), and survival factors <P_ee>_b, <P_mumu>_b average
P over the SIREN (E, L) distribution feeding each bin. NC-like (pi0, Delta->N gamma) and dirt
backgrounds are NOT oscillated: MiniBooNE constrains them in situ (NC pi0 measured in the same
beam), which already absorbs any NC deficit.
Antineutrino mode: the RHC (E, L) flux is the FHC table's L profile at each E, renormalised to
the official BNB_RHC.dat spectrum per flavour.

chi2: MiniBooNE recipe -- M = F . outer(P, P) on [fullosc*P_mue, bkg, numu] per mode, signal
statistical variance added to the diagonal, collapse to [nu_e-like, nu_mu-like] per mode,
-2lnL = chi2 + ln det M_collapsed (the covariance depends on the prediction).
"""
import os
import sys
import glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "processes", "Sterile3p1"))
sys.path.insert(0, HERE)
import oscillation as O   # noqa: E402
from ub_data import _blocks   # noqa: E402

MB_DIR = glob.glob(os.path.join(HERE, "data", "MB", "HEPData-*"))[0]
FLUX = os.environ.get("FLUX_BNB", os.path.join(HERE, "tables", "flux_BNB.npz"))
RESP = os.environ.get("RESP", os.path.join(HERE, "tables", "response_lar.npz"))
E_EDGES = np.array([200, 300, 375, 475, 550, 675, 800, 950, 1100, 1250, 1500, 3000]) / 1e3
MU_EDGES = np.array([0, 500, 700, 900, 1100, 1300, 1500, 1700, 1900]) / 1e3
NE, NM = 11, 8
# variant switches (env, default = full 3+1 treatment):
#   MB_LOGDET  include ln det M in -2lnL (MiniBooNE's published grid does)
#   MB_OSC_INTR / MB_OSC_NUMU  oscillate the intrinsic-nu_e background / nu_mu CCQE sample
LOGDET = os.environ.get("MB_LOGDET", "1") == "1"
OSC_INTR = os.environ.get("MB_OSC_INTR", "1") == "1"
OSC_NUMU = os.environ.get("MB_OSC_NUMU", "1") == "1"
#   MB_OSC_MISID  how the nu_mu-induced misID backgrounds (bkg - intrinsic nu_e: pi0, Delta->N gamma,
#                 dirt) oscillate: '0' = not at all (default: constrained in situ, and what HKZ do),
#                 'nc' = 1 - P(mu->s) (NC survival; cross-check, also honoured by the decay models), 'numu' = P(mu->mu)
#                 (the label PRL 129,201801 Fig. 1b uses; equal for small |Ue4|^2)
#   MB_MCSTAT     add the fullosc-ntuple MC-statistics variance (sum of (w P)^2) to the signal (PRL S1)
OSC_MISID = os.environ.get("MB_OSC_MISID", "0")
MCSTAT = os.environ.get("MB_MCSTAT", "1") == "1"


def _f(name):
    return os.path.join(MB_DIR, name)


def _datapred(name):
    b = _blocks(_f(name))
    return b[0][1][:, 3], b[1][1][:, 3]


def _ntuple(name):
    b = _blocks(_f(name))
    a, c = b[0][1], b[1][1]
    assert np.allclose(a[:, 0], c[:, 0])
    # weights are normalised per ntuple size: verified against the official combined-fit
    # -2lnL grid (300 random points: mean diff -0.009, rms 0.245, max 1.0)
    return dict(E=a[:, 0] / 1e3, L=a[:, 1] / 100.0, Evis=a[:, 2] / 1e3, w=c[:, 2] / len(c))


def _fraccov(name):
    import csv
    rows = []
    for line in open(_f(name)):
        if line[:1].isdigit():
            c = next(csv.reader([line]))
            rows.append((int(float(c[0])), int(float(c[1])), float(c[-1])))
    a = np.array(rows); i = a[:, 0].astype(int); j = a[:, 1].astype(int); n = i.max() + 1
    F = np.zeros((n, n)); F[i, j] = a[:, 2]
    return F


class Mode:
    """One beam mode (nu or nubar) of the MiniBooNE fit."""

    def __init__(self, nu=True, combined=True):
        tag = "" if nu else "Bar"
        self.data_e, self.bkg = _datapred(f"NuE{tag}dataandbackground.csv")
        self.data_m, self.numu = _datapred(f"NuMu{tag}dataandprediction.csv")
        nt = "NuMutoNuEsimulation.csv" if nu else ("CombinedFitNuMuBartoNuEBarsimulation.csv" if combined
                                                     else "AntineutrinoFitNuMuBartoNuEBarsimulation.csv")
        self.nt = _ntuple(nt)
        self.ib = np.digitize(self.nt["Evis"], E_EDGES) - 1
        self.ok = (self.ib >= 0) & (self.ib < NE)
        self.fullosc = np.bincount(self.ib[self.ok], self.nt["w"][self.ok], NE)
        self.nu = nu
        self.siren = SirenMB(nu)
        # SIREN-derived intrinsic nu_e content of each background bin; capped at the bin total.
        # INTR_SCALE (env) varies its normalisation -- it is the one input the release lacks.
        scale = float(os.environ.get("INTR_SCALE", 1.0))
        self.intr = np.minimum(self.fullosc * self.siren.intrinsic_ratio() * scale, self.bkg)
        self._sig = {}

    def signal(self, dm2, app):
        """sum w * app * sin^2(1.267 dm2 L/E), with app = sin^2 2theta_mue."""
        if dm2 not in self._sig:
            x = O.K_OSC * dm2 * self.nt["L"] / (self.nt["E"] * 1e3)
            s2 = np.sin(x) ** 2
            self._sig[dm2] = (np.bincount(self.ib[self.ok], (self.nt["w"] * s2)[self.ok], NE),
                              np.bincount(self.ib[self.ok], (self.nt["w"] ** 2 * s2 ** 2)[self.ok], NE))
        return app * self._sig[dm2][0]

    def signal_mcvar(self, dm2, app):
        self.signal(dm2, app)
        return app ** 2 * self._sig[dm2][1]

    def components(self, dm2, Ue2, Um2):
        """nu_e-like prediction split as in PRL Fig. 1b: appeared, intrinsic (after nu_e
        disappearance), misID (after nu_mu-flavour disappearance); plus the nu_mu sample."""
        sig, bkg, numu = self.pieces(dm2, Ue2, Um2)
        See, _ = self.siren.survival_S(dm2)
        intr = self.intr * ((1 - 4 * Ue2 * (1 - Ue2) * See) if OSC_INTR else 1.0)
        return dict(app=sig, intrinsic=intr, misid=bkg - intr, numu=numu)

    def pieces(self, dm2, Ue2, Um2, two_flavour_s2=None):
        if two_flavour_s2 is not None:
            return self.signal(dm2, two_flavour_s2), self.bkg.copy(), self.numu.copy()
        sig = self.signal(dm2, 4 * Ue2 * Um2)
        See, Smm = self.siren.survival_S(dm2)
        Smis = self.siren.misid_S(dm2)
        misid = self.bkg - self.intr
        if OSC_MISID == "nc":
            fmis = 1 - 4 * Um2 * (1 - Ue2 - Um2) * Smis
        elif OSC_MISID == "numu":
            fmis = 1 - 4 * Um2 * (1 - Um2) * Smis
        else:
            fmis = 1.0
        bkg = misid * fmis + self.intr * ((1 - 4 * Ue2 * (1 - Ue2) * See) if OSC_INTR else 1.0)
        numu = self.numu * ((1 - 4 * Um2 * (1 - Um2) * Smm) if OSC_NUMU else 1.0)
        return sig, bkg, numu


class SirenMB:
    """SIREN flux x GENIE response at MiniBooNE: intrinsic fraction and <S> per analysis bin."""

    def __init__(self, nu=True):
        z = np.load(FLUX); r = np.load(RESP)
        self.E = z["E_edges"]; Ec = 0.5 * (self.E[1:] + self.E[:-1])
        fl = [int(f) for f in z["flavours"]]
        phi = {f: z["MiniBooNE/phi"][fl.index(f)] for f in fl}
        if not nu:                                             # RHC: FHC L-profile x official RHC spectrum
            o = self._official("BNB_RHC.dat"); fh = self._official("BNB_FHC.dat")
            for f, col in ((14, "numu"), (-14, "numubar"), (12, "nue"), (-12, "nuebar")):
                ratio = np.interp(Ec, o["Ec"], o[col], left=0, right=0) / np.maximum(
                    np.interp(Ec, fh["Ec"], fh[col], left=0, right=0), 1e-300)
                phi[f] = phi[f] * ratio[:, None]
        self.phi = phi
        self.L = z["MiniBooNE/L_edges"]
        reb = lambda edges: (lambda k: (k, (k >= 0) & (k < len(edges) - 1)))(np.digitize(Ec, edges) - 1)
        self.Re, self.Rm = {}, {}
        ke, oke = reb(E_EDGES); km, okm = reb(MU_EDGES)
        for f in fl:
            A = r[f"{f}|C12|mb_nue_ccqe"] + 2 * r[f"{f}|H1|mb_nue_ccqe"]
            B = r[f"{f}|C12|mb_numu_ccqe"] + 2 * r[f"{f}|H1|mb_numu_ccqe"]
            Re = np.zeros((len(Ec), NE)); Rm = np.zeros((len(Ec), NM))
            Re[:, ke[oke]] += 0; Rm[:, km[okm]] += 0
            for j in np.flatnonzero(oke):
                Re[:, ke[j]] += A[:, j]
            for j in np.flatnonzero(okm):
                Rm[:, km[j]] += B[:, j]
            self.Re[f], self.Rm[f] = Re, Rm
        self.Rmis = {}
        for f in fl:
            key = f"{f}|C12|mb_misid"
            if key in r:
                A = r[key] + 2 * r[f"{f}|H1|mb_misid"]
                Rx = np.zeros((len(Ec), NE))
                for j in np.flatnonzero(oke):
                    Rx[:, ke[j]] += A[:, j]
                self.Rmis[f] = Rx
        self.partner = {14: 12, -14: -12}
        self._c = {}

    @staticmethod
    def _official(name):
        # official BNB flux tables (copied from siren resources/fluxes/BNB/BNB-v1.0 into tables/)
        p = os.path.join(HERE, "tables", name)
        L = [l.split() for l in open(p) if l.strip()]
        h = L[0]; a = np.array(L[1:], float)
        d = {k: a[:, h.index(k)] for k in h}; d["Ec"] = 0.5 * (a[:, 0] + a[:, 1])
        return d

    def intrinsic_ratio(self):
        num = sum(self.phi[f].sum(1) @ self.Re[f] for f in (12, -12))
        den = sum(self.phi[f].sum(1) @ self.Re[self.partner[f]] for f in (14, -14))
        return np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)

    def misid_S(self, dm2):
        """<S> over the nu_mu-flavour NC single-gamma events feeding each E_vis bin."""
        if not self.Rmis:
            return np.zeros(NE)
        k = ("mis", dm2)
        if k not in self._c:
            S = O.avg_sin2(dm2, self.L[:-1][None, :], self.L[1:][None, :], self.E[:-1][:, None], self.E[1:][:, None])
            num = sum((self.phi[f] * S).sum(1) @ self.Rmis[f] for f in (14, -14) if f in self.Rmis)
            den = sum(self.phi[f].sum(1) @ self.Rmis[f] for f in (14, -14) if f in self.Rmis)
            self._c[k] = np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)
        return self._c[k]

    def survival_S(self, dm2):
        if dm2 not in self._c:
            S = O.avg_sin2(dm2, self.L[:-1][None, :], self.L[1:][None, :], self.E[:-1][:, None], self.E[1:][:, None])
            ne = sum((self.phi[f] * S).sum(1) @ self.Re[f] for f in (12, -12))
            de = sum(self.phi[f].sum(1) @ self.Re[f] for f in (12, -12))
            nm = sum((self.phi[f] * S).sum(1) @ self.Rm[f] for f in (14, -14))
            dmn = sum(self.phi[f].sum(1) @ self.Rm[f] for f in (14, -14))
            self._c[dm2] = (np.where(de > 0, ne / np.maximum(de, 1e-300), 0), np.where(dmn > 0, nm / np.maximum(dmn, 1e-300), 0))
        return self._c[dm2]


class MB:
    """MiniBooNE likelihood. combined=True: nu + nubar modes (60x60 cov), else nu mode only."""

    def __init__(self, combined=True, sig_stat=True, logdet=None):
        logdet = LOGDET if logdet is None else logdet
        self.modes = [Mode(True, combined)] + ([Mode(False, combined)] if combined else [])
        self.F = _fraccov("Combinedfractionalcovariancematrix.csv" if combined else "Neutrinofractionalcovariancematrix.csv")
        self.sig_stat, self.logdet = sig_stat, logdet
        n = NE + NE + NM
        K = np.zeros((NE + NM, n)); K[np.arange(NE), np.arange(NE)] = 1; K[np.arange(NE), NE + np.arange(NE)] = 1
        K[NE + np.arange(NM), 2 * NE + np.arange(NM)] = 1
        self.K = np.kron(np.eye(len(self.modes)), K)
        self.D = np.concatenate([np.r_[m.data_e, m.data_m] for m in self.modes])

    def nll2(self, dm2, Ue2=0.0, Um2=0.0, s2=None):
        P = np.concatenate([np.concatenate(m.pieces(dm2, Ue2, Um2, s2)) for m in self.modes])
        M = self.F * np.outer(P, P)
        if self.sig_stat:
            for k, m in enumerate(self.modes):
                o = k * (2 * NE + NM)
                M[o + np.arange(NE), o + np.arange(NE)] += P[o:o + NE]
                if MCSTAT and s2 is None:
                    M[o + np.arange(NE), o + np.arange(NE)] += m.signal_mcvar(dm2, 4 * Ue2 * Um2)
        Mc = self.K @ M @ self.K.T; Pc = self.K @ P; r = self.D - Pc
        chi2 = float(r @ np.linalg.solve(Mc, r))
        return chi2 + (np.linalg.slogdet(Mc)[1] if self.logdet else 0.0)

    def constrained(self, dm2, Ue2, Um2):
        """nu_e-like prediction per mode after the nu_mu-CCQE constraint (Gaussian conditioning
        on the collapsed covariance), the 'Constr.' curves of PRL Fig. 1b."""
        P = np.concatenate([np.concatenate(m.pieces(dm2, Ue2, Um2)) for m in self.modes])
        M = self.F * np.outer(P, P)
        Mc = self.K @ M @ self.K.T; Pc = self.K @ P
        out = []
        for k in range(len(self.modes)):
            o = k * (NE + NM); e = slice(o, o + NE); mu = slice(o + NE, o + NE + NM)
            Cem = Mc[e, mu]; Cmm = Mc[mu, mu] + np.diag(self.D[mu])
            out.append(Pc[e] + Cem @ np.linalg.solve(Cmm, self.D[mu] - Pc[mu]))
        return out

    # interface used by fit_data.py
    def chi2(self, dm2, Ue2, Um2):
        return self.nll2(dm2, Ue2, Um2)

    def chi2_null(self):
        return self.nll2(1.0, 0.0, 0.0)


if __name__ == "__main__":
    for comb in (False, True):
        mb = MB(combined=comb)
        m = mb.modes[0]
        print(("combined" if comb else "nu-mode"), "fullosc per bin", m.fullosc.round(0), " total", round(m.fullosc.sum()))
        print("  SIREN intrinsic nu_e / bkg:", (m.intr / m.bkg).round(3), " intrinsic total", round(m.intr.sum()))
        print("  -2lnL null", round(mb.chi2_null(), 2))
