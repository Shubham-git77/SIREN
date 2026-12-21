"""MiniBooNE, MicroBooNE (Wire-Cell) and SBND / ICARUS predictions for decaying steriles (arXiv:2406.04401).

Physics engine: resources/processes/Sterile3p1/decay.py (Models I, II; Eqs. 2-13, A1 of HKZ).
Data machinery: the 3+1 study in ../sterile3p1 (mb_fit.py, ub_fit.py, sensitivity.py).

MiniBooNE (nu + nubar, 2020 release, 60x60 fractional covariance, MiniBooNE -2lnL recipe):
  appearance (osc)   per fullosc-ntuple event:  w * P_osc(mu->e; E, L)      [Eq. 10, exact per event]
  appearance (decay) sum_E  [Phi^dec_{mu->e}(E) / Phi_mu(E)] * FO(E -> E_vis)
                     FO = the fullosc ntuple histogrammed in (true E, E_vis), i.e. MiniBooNE's own
                     sigma x efficiency x smearing for a nu_e of true energy E; Phi from SIREN dk2nu tables
  intrinsic nu_e     x [sum_E (Phi_e P_ee + Phi^dec_{e->e}) R_e] / [sum_E Phi_e R_e]  (R_e: GENIE E_QE response)
  nu_mu CCQE         x [sum_E (Phi_mu P_mumu + Phi^dec_{mu->mu}) R_mu] / [sum_E Phi_mu R_mu]
  misID (pi0, Delta, dirt) not oscillated by default (NC; as HKZ); MB_OSC_MISID=nc applies the active fraction
MicroBooNE WC (nu_e CC FC/PC, nu_mu CC FC/PC; unconstrained 4-channel block of the 7-channel
  covariance; CNP chi2): each channel's signal is scaled by the true-energy flux ratio
  Phi_new(E)/Phi_0(E) folded with the released E_true x E_reco resolution; backgrounds kept.
SBND (BNB), ICARUS (BNB 600 m and NuMI): Asimov (null truth), nu_e-like + nu_mu CC samples of
  sensitivity.py with its systematics covariance; CC selections use the new fluxes, NC gamma the active flux.
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S3 = os.path.join(HERE, "..", "sterile3p1")
sys.path.insert(0, os.path.join(HERE, "..", "..", "processes", "Sterile3p1"))
sys.path.insert(0, S3)
os.environ.setdefault("FLUX_BNB", os.path.join(S3, "tables", "flux_BNB.npz"))
os.environ.setdefault("RESP", os.path.join(S3, "tables", "response_lar.npz"))
import decay as DK          # noqa: E402
import mb_fit               # noqa: E402
import ub_fit               # noqa: E402

NE, NM = mb_fit.NE, mb_fit.NM
# HKZ_LOWE=1: scale MiniBooNE decay appearance in the two lowest E_QE bins to the HKZ Fig. 2 level
# (paper 0.9 and 0.8 ev/MeV vs ours 0.51 and 0.70 at g=1, m4=1 keV, Ue2=0.05, Um2=3e-3). Default off:
# the first-principles mapping (MiniBooNE fullosc response) is used. See README for the diagnosis.
# HKZ_LOWE=clip: mechanistic version (default for paper comparisons): decay daughters are binned in TRUE
# energy on 0.1-GeV bins starting at 0.2 GeV and migrated with the fullosc response of each bin; daughters
# below 0.2 GeV land in the first (0.2-0.3 GeV) bin as underflow. Reproduces HKZ Fig. 2 (diag_lowe.py).
LOWE_MODE = os.environ.get("HKZ_LOWE", "0")
LOWE = np.ones(11)
if LOWE_MODE == "1":
    LOWE[:2] = (0.90 / 0.51, 0.80 / 0.70)
Params = DK.Params


# ===================================================================== MiniBooNE ====
class MBMode:
    def __init__(self, mode):
        self.m = mode
        s = mode.siren
        self.eng = DK.FluxEngine(s.phi, s.E, s.L)
        nt = mode.nt
        # FO(E_true fine, E_vis bin): MiniBooNE's own response to a transmuted nu_e
        ie = np.clip(np.digitize(nt["E"], s.E) - 1, 0, len(s.E) - 2)
        ok = mode.ok
        self.FO = np.zeros((len(s.E) - 1, NE))
        np.add.at(self.FO, (ie[ok], mode.ib[ok]), nt["w"][ok])
        self.phimu0 = self.eng.Phi0[14] + self.eng.Phi0[-14]
        self.den_e = sum(self.eng.Phi0[f] @ s.Re[f] for f in (12, -12))
        self.den_m = sum(self.eng.Phi0[f] @ s.Rm[f] for f in (14, -14))
        Ec = 0.5 * (s.E[1:] + s.E[:-1])
        cb = np.r_[0.0, np.arange(0.2, 3.0001, 0.1)]
        self.kc = np.clip(np.digitize(Ec, cb) - 1, 0, len(cb) - 2); self.nc = len(cb) - 1
        self.FOc = np.zeros((self.nc, NE)); np.add.at(self.FOc, self.kc, self.FO)
        self.FOc[1] += self.FOc[0]; self.FOc[0] = 0
        self.phic = np.bincount(self.kc, self.phimu0, self.nc); self.phic[0] = 0
        self.E, self.L, self.w = nt["E"][ok], nt["L"][ok], nt["w"][ok]
        self.ib = mode.ib[ok]

    def pieces(self, p, split=False):
        m, s = self.m, self.m.siren
        P = DK.event_p_osc(p, "mu", "e", self.E, self.L)
        app_osc = np.bincount(self.ib, self.w * P, NE)
        mcvar = np.bincount(self.ib, (self.w * P) ** 2, NE)
        fl = self.eng.fluxes(p, parts=True)
        dec = sum(np.asarray(fl[f]["dec_app"]) * 1.0 for f in (12, -12))
        r = np.where(self.phimu0 > 0, dec / np.where(self.phimu0 > 0, self.phimu0, 1), 0.0)
        if LOWE_MODE == "clip":
            dc = np.bincount(self.kc, dec, self.nc); dc[1] += dc[0]; dc[0] = 0
            app_dec = np.where(self.phic > 0, dc / np.maximum(self.phic, 1e-300), 0.0) @ self.FOc
        else:
            app_dec = (r @ self.FO) * LOWE
        num_e = sum((fl[f]["surv"] + fl[f]["dec_regen"]) @ s.Re[f] for f in (12, -12))
        num_m = sum((fl[f]["surv"] + fl[f]["dec_regen"]) @ s.Rm[f] for f in (14, -14))
        fe = np.where(self.den_e > 0, num_e / np.where(self.den_e > 0, self.den_e, 1), 1.0)
        fm = np.where(self.den_m > 0, num_m / np.where(self.den_m > 0, self.den_m, 1), 1.0)
        intr = m.intr * fe
        misid = m.bkg - m.intr
        if mb_fit.OSC_MISID == "nc":
            ac = DK.nc_active(self.eng, p)
            den = sum(self.eng.Phi0[f] @ s.Rmis[f] for f in (14, -14))
            misid = misid * np.where(den > 0, sum(ac[f] @ s.Rmis[f] for f in (14, -14)) / np.maximum(den, 1e-300), 1.0)
        elif mb_fit.OSC_MISID != "0":
            raise ValueError("MB_OSC_MISID must be '0' or 'nc' for the decay engine")
        numu = m.numu * fm
        if split:
            return dict(app_osc=app_osc, app_dec=app_dec, intrinsic=intr, intrinsic0=m.intr, misid=misid,
                        numu=numu, numu0=m.numu, data_e=m.data_e, data_m=m.data_m, bkg0=m.bkg)
        return app_osc + app_dec, misid + intr, numu, mcvar


class MiniBooNE:
    def __init__(self, combined=True):
        self.base = mb_fit.MB(combined=combined)
        self.modes = [MBMode(md) for md in self.base.modes]

    def chi2(self, p, asimov=None):
        b = self.base
        parts = [md.pieces(p) for md in self.modes]
        P = np.concatenate([np.concatenate(x[:3]) for x in parts])
        M = b.F * np.outer(P, P)
        for k, x in enumerate(parts):
            o = k * (2 * NE + NM)
            M[o + np.arange(NE), o + np.arange(NE)] += x[0] + (x[3] if mb_fit.MCSTAT else 0.0)
        Mc = b.K @ M @ b.K.T; Pc = b.K @ P
        D = b.D if asimov is None else asimov
        r = D - Pc
        return float(r @ np.linalg.solve(Mc, r)) + (np.linalg.slogdet(Mc)[1] if b.logdet else 0.0)

    def chi2_null(self):
        return self.chi2(Params("osc", 1.0, 0.0, 0.0))


# ===================================================================== MicroBooNE ==
class MicroBooNE:
    """Wire-Cell inclusive nu_e (FC, PC) + nu_mu (FC, PC)."""

    def __init__(self, nchan=None):
        fr = ub_fit.FluxRatios()
        self.wc = ub_fit.WC(fr)
        # WC7 (default, as HKZ): add nu_mu CC pi0 FC/PC (scaled by the flux x E-weighted nu_mu survival,
        # E > 0.4 GeV: no neutrino-energy response is released for them) and NC pi0 (not oscillated),
        # with the full 137-bin 7-channel covariance.  UB_NCHAN=4 restores the 4-channel fit.
        self.nchan = int(nchan or os.environ.get("UB_NCHAN", 7))
        if self.nchan == 7:
            import ub_data
            D, S, B = [self.wc.D], [], []
            self.extra = ["nu_muCCpi^0FC", "nu_muCCpi^0PC", "NCpi^0"]
            for c in self.extra:
                _, cols = ub_data.load_wc_channel(c)
                ks = list(cols)
                dk = [k for k in ks if k.endswith("Data")][0]
                bk = [k for k in ks if k.endswith("Unconstrained Background Prediction")][0]
                sb = [k for k in ks if k.endswith("Unconstrained Signal+Background Prediction")][0]
                D.append(cols[dk]); S.append(cols[sb] - cols[bk]); B.append(cols[bk])
            self.xS, self.xB = S, B
            self.D = np.concatenate(D)
            self.P0 = np.concatenate([self.wc.P0] + [s + b for s, b in zip(S, B)])
            C = self.wc.w["cov7"]
            assert C.shape[0] == len(self.D), (C.shape, len(self.D))
            den = np.outer(self.P0, self.P0)
            self.F = np.where(den > 0, C / np.where(den > 0, den, 1), 0.0)
        else:
            self.D, self.P0, self.F = self.wc.D, self.wc.P0, self.wc.F
        z = np.load(os.environ["FLUX_BNB"])
        fl = [int(f) for f in z["flavours"]]
        phi = {f: z["MicroBooNE/phi"][fl.index(f)] for f in fl}
        self.Etab = z["E_edges"]
        self.eng = DK.FluxEngine(phi, self.Etab, z["MicroBooNE/L_edges"])
        Ec = 0.5 * (self.Etab[1:] + self.Etab[:-1])
        T = self.wc.TRUE_EDGES
        self.k = np.digitize(Ec, T) - 1; self.nb = len(T) - 1
        self.okk = (self.k >= 0) & (self.k < self.nb)
        self.e0 = self._reb(self.eng.Phi0[12] + self.eng.Phi0[-12])
        self.m0 = self._reb(self.eng.Phi0[14] + self.eng.Phi0[-14])
        self.wpi = np.where(Ec > 0.4, (self.eng.Phi0[14] + self.eng.Phi0[-14]) * Ec, 0.0)
        # UB_APP_FROM=MB: HKZ/Ref.[34]-style -- the appeared nu_e is the MiniBooNE-predicted excess unfolded to a
        # nu_e flux per nu_mu flux (appearance probability at MiniBooNE's baselines), carried to MicroBooNE.
        self.app_from = os.environ.get("UB_APP_FROM", "uB")
        if self.app_from == "MBev":
            # event-level unfolding: nu_e excess fraction per MiniBooNE E_QE bin = predicted appeared events /
            # full-transmutation events (nu mode), applied at E_true = E_QE to MicroBooNE's nu_mu flux
            self.mbmode = MBMode(mb_fit.Mode(True, True))
            T = self.wc.TRUE_EDGES; Tc = 0.5 * (T[1:] + T[:-1])
            self.kq = np.clip(np.digitize(Tc, mb_fit.E_EDGES) - 1, 0, NE - 1)
        if self.app_from == "MB":
            phiM = {f: z["MiniBooNE/phi"][fl.index(f)] for f in fl}
            self.engMB = DK.FluxEngine(phiM, self.Etab, z["MiniBooNE/L_edges"])
            self.mu_uB = self.eng.Phi0[14] + self.eng.Phi0[-14]; self.mu_MB = self.engMB.Phi0[14] + self.engMB.Phi0[-14]

    def _reb(self, v):
        return np.bincount(self.k[self.okk], np.asarray(v)[self.okk], self.nb)

    def ratios(self, p):
        fl = self.eng.fluxes(p, parts=True)
        g = lambda f, keys: sum(np.asarray(fl[f][k]) * 1.0 for k in keys)
        sd = lambda a, b: np.where(b > 0, a / np.where(b > 0, b, 1), 1.0)
        if self.app_from == "MB":
            fm = self.engMB.fluxes(p, parts=True)
            for f in (12, -12):
                for k in ("osc_app", "dec_app"):
                    fl[f][k] = fm[f][k] * np.where(self.mu_MB > 0, self.mu_uB / np.maximum(self.mu_MB, 1e-300), 0.0)
        e = {k: sd(self._reb(g(12, [k]) + g(-12, [k])), self.e0) for k in ("surv", "osc_app", "dec_app", "dec_regen")}
        if self.app_from == "MBev":
            x = self.mbmode.pieces(p, split=True); fo = self.mbmode.m.fullosc
            for k in ("app_osc", "app_dec"):
                fb = np.where(fo > 0, x[k] / np.maximum(fo, 1e-300), 0.0)
                e[{"app_osc": "osc_app", "app_dec": "dec_app"}[k]] = fb[self.kq] * sd(self.m0, self.e0)
        mfl = g(14, ["surv", "dec_regen"]) + g(-14, ["surv", "dec_regen"])
        mu = sd(self._reb(mfl), self.m0)
        self._fpi = float((mfl / np.maximum(self.eng.Phi0[14] + self.eng.Phi0[-14], 1e-300) * self.wpi).sum() / self.wpi.sum())
        return e, mu

    def predict(self, p, split=False):
        e, mu = self.ratios(p)
        Pe = e["surv"] + e["osc_app"] + e["dec_app"] + e["dec_regen"]
        out, parts = [], {}
        for c, s, b in zip(self.wc.chans, self.wc.S, self.wc.B):
            if c.startswith("nu_e"):
                out.append(s * (Pe @ self.wc.M[c]) + b)
                parts[c] = dict(intrinsic=s * ((e["surv"] + e["dec_regen"]) @ self.wc.M[c]),
                                app_osc=s * (e["osc_app"] @ self.wc.M[c]), app_dec=s * (e["dec_app"] @ self.wc.M[c]),
                                bkg=b, intrinsic0=s)
            else:
                out.append(s * (mu @ self.wc.M[c]) + b)
                parts[c] = dict(numu=s * (mu @ self.wc.M[c]), bkg=b, numu0=s)
        if self.nchan == 7:
            for c, s, b in zip(self.extra, self.xS, self.xB):
                f = self._fpi if c.startswith("nu_mu") else 1.0
                out.append(s * f + b); parts[c] = dict(sig=s * f, bkg=b)
        return parts if split else np.concatenate(out)

    def chi2(self, p, asimov=False):
        D = self.P0 if asimov else self.D
        return ub_fit.chi2_cov(D, self.predict(p), self.F)

    def chi2_null(self, asimov=False):
        return self.chi2(Params("osc", 1.0, 0.0, 0.0), asimov)


# ===================================================================== SBND / ICARUS ==
class SBN:
    """Asimov sensitivity for a set of LAr detectors (sensitivity.py samples + systematics)."""

    def __init__(self, names, flux_files=None):
        import sensitivity as SE
        import predict as PR
        self.SE = SE
        flux_files = flux_files or {}
        self.dets = {}
        for d in names:
            beam = {"SBND": "BNB", "MicroBooNE": "BNB", "ICARUS": "NuMI", "ICARUS_BNB": "BNB"}[d]
            ff = flux_files.get(d) or {"ICARUS": os.path.join(S3, "tables", "flux_NuMI.npz"),
                                       "ICARUS_BNB": os.path.join(S3, "tables", "flux_BNB_icarus.npz")}.get(d, os.environ["FLUX_BNB"])
            SE.DETS[d] = beam
            self.dets[d] = PR.Detector(d, ff, os.environ["RESP"], SE.EBINS[beam], SE.SELS)
        self.names = list(names)
        self.eng = {d: DK.FluxEngine({f: det.phi[i] for i, f in enumerate(det.flavours)}, det.E_edges, det.L_edges)
                    for d, det in self.dets.items()}
        self.nulls = {d: det.null() for d, det in self.dets.items()}
        self.N0 = np.concatenate([SE.samples(self.nulls[d]) for d in names])
        self.C = SE.total_cov(self.dets, self.nulls)
        self.Ci = np.linalg.inv(self.C)

    def pred(self, d, p, split=False):
        det = self.dets[d]
        fl = self.eng[d].fluxes(p, parts=split)
        out = {}
        nc = DK.nc_active(self.eng[d], p)
        for s in det.selections:
            if s.startswith("nc"):
                out[s] = sum(nc[f] @ det.R[(f, s)] for f in det.flavours)
            elif split and s == "nue_cc":
                for k in ("surv", "osc_app", "dec_app", "dec_regen"):
                    out["nue_cc:" + k] = sum(np.asarray(fl[f][k]) * np.ones(len(det.E_edges) - 1) @ det.R[(f, s)] for f in det.flavours)
                out[s] = sum(out["nue_cc:" + k] for k in ("surv", "osc_app", "dec_app", "dec_regen"))
            else:
                F = fl if not split else {f: sum(np.asarray(v) * 1.0 for v in fl[f].values()) for f in fl}
                out[s] = sum(np.asarray(F[f]) @ det.R[(f, s)] for f in det.flavours)
        return out

    def chi2(self, p):
        N = np.concatenate([self.SE.samples(self.pred(d, p)) for d in self.names])
        r = N - self.N0
        return float(r @ self.Ci @ r)
