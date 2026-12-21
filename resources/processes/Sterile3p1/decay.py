"""Decaying sterile neutrinos at short baselines: Hostert, Kelly & Zhou, arXiv:2406.04401 (HKZ).

Two models (Dirac nu_4, stable scalar phi lighter than the light neutrinos, U_tau4 = 0):

  Model I  (mixing):    nu_4 -> nu_hat_s phi,  Gamma = |Us4|^2 (1-|Us4|^2) (g_phi^2/16 pi) m4^2 / E4   (HKZ Eq. 2)
                        daughter flavour content |<nu_b|nu_hat_s>|^2 = |Ub4|^2 |Us4|^2 / (1 - |Us4|^2)
                        (derived from Eq. 3; sums with the sterile share 1-|Us4|^2 to 1)
  Model II (dim-5 op):  nu_4 -> nu_e phi,      Gamma = (g_e^2/16 pi) m4^2 / E4                          (HKZ Eq. 5)
                        daughter is a pure nu_e

with |Us4|^2 = 1 - |Ue4|^2 - |Umu4|^2 and m4^2 = dm2_41.  Transition probabilities (Eqs. 9-13):

  P_osc(a->b) = d_ab - 2 d_ab Ua (1 - A) + Ua Ub (1 - 2A + B)                (Eq. 10, Ux = |Ux4|^2)
        A = exp(-L/2Ldec) cos(dm2 L / 2E),   B = exp(-L/Ldec)
  P_dec(a->b, E4 -> Enu) = Ua f_b (1 - B(E4)) S(E4 -> Enu)                    (Eq. 11)
        S = 2 Enu/E4^2  helicity conserving (Eq. 13);  (2/E4)(1 - Enu/E4)  helicity flipping (Eq. A1)

Everything acts on SIREN dk2nu flux tables phi[flav](E, L) (L = true decay-vertex to detector
baseline). A and B are averaged exactly over each L cell (closed form) and sampled in E; the
energy migration is a matrix from parent to daughter E bins (parent at the bin centre).
Neutrinos and antineutrinos are treated identically (helicity-conserving decays keep the
lepton number; Dirac, so no nu -> nubar).
"""
import numpy as np

HBARC = 1.973269804e-7          # eV m
K_OSC = 1.267                   # dm2[eV^2] L[m] / E[MeV] -> phase of sin^2 (= dm2 L / 4E)
PARTNER = {14: 12, 12: 14, -14: -12, -12: -14}
FL = {14: "mu", -14: "mu", 12: "e", -12: "e"}


class Params:
    """Model point. model in {'I','II','osc'}; g = g_phi (I) or g_e (II); kernel 'hc' or 'hf'."""

    def __init__(self, model, dm2, Ue2, Um2, g=0.0, kernel="hc"):
        self.model, self.dm2, self.Ue2, self.Um2, self.g, self.kernel = model, float(dm2), float(Ue2), float(Um2), float(g), kernel
        self.Us2 = 1.0 - self.Ue2 - self.Um2
        a = self.g ** 2 / (4 * np.pi)
        if model == "I":
            self.c = self.Us2 * (1 - self.Us2) * a / 4.0
            den = 1.0 - self.Us2
            self.f = {"e": self.Ue2 * self.Us2 / den if den > 0 else 0.0,
                      "mu": self.Um2 * self.Us2 / den if den > 0 else 0.0}
        elif model == "II":
            self.c = a / 4.0
            self.f = {"e": 1.0, "mu": 0.0}
        else:
            self.c = 0.0; self.f = {"e": 0.0, "mu": 0.0}
        self.U = {"e": self.Ue2, "mu": self.Um2}

    def Ldec(self, E_GeV):
        """Lab-frame decay length [m] at nu_4 energy E (GeV); inf when stable."""
        if self.c <= 0:
            return np.full_like(np.asarray(E_GeV, float), np.inf)
        gam = self.c * self.dm2 / (np.asarray(E_GeV, float) * 1e9)        # eV
        return HBARC / gam

    def __repr__(self):
        return f"Params({self.model}, dm2={self.dm2:g}, Ue2={self.Ue2:g}, Um2={self.Um2:g}, g={self.g:g}, {self.kernel})"


# -------------------------------------------------------------- cell averages -----
def _avg_expcos(a, k, Llo, Lhi):
    """<exp(-a L) cos(k L)> for L uniform in [Llo, Lhi] (a, k >= 0, broadcast)."""
    z = -a + 1j * k
    dL = Lhi - Llo
    small = np.abs(z * dL) < 1e-6
    zs = np.where(small, -1.0, z)          # placeholder; exp(-L) cannot overflow
    val = (np.exp(zs * Lhi) - np.exp(zs * Llo)) / (zs * dL)
    mid = np.exp(z * 0.5 * (Llo + Lhi))
    return np.real(np.where(small, mid, val))


def cell_AB(p, E_lo, E_hi, L_lo, L_hi, n_sub=4):
    """Cell averages <A>, <B> (see module doc) and the decayed fraction <1-B> at E (GeV, column) x L (m, row)."""
    A = 0.0; B = 0.0
    for kk in range(n_sub):
        f = (kk + 0.5) / n_sub
        E = E_lo + f * (E_hi - E_lo)
        Ld = p.Ldec(E)
        a = np.where(np.isfinite(Ld), 1.0 / Ld, 0.0)
        kosc = 2 * K_OSC * p.dm2 / (E * 1e3)                    # dm2 L / 2E per metre
        A = A + _avg_expcos(0.5 * a, kosc, L_lo, L_hi)
        B = B + _avg_expcos(a, 0.0 * kosc, L_lo, L_hi)
    return A / n_sub, B / n_sub


def p_osc(p, src, dst, A, B):
    """Eq. 10; src/dst in {'e','mu'}."""
    Ua, Ub = p.U[src], p.U[dst]
    if src == dst:
        return 1 - 2 * Ua * (1 - A) + Ua * Ua * (1 - 2 * A + B)
    return Ua * Ub * (1 - 2 * A + B)


def migration(E_edges, kernel="hc"):
    """K[j, i] = fraction of a parent at the centre of E bin j whose daughter lands in bin i."""
    lo, hi = E_edges[:-1], E_edges[1:]
    E4 = 0.5 * (lo + hi)
    x_lo = np.clip(lo[None, :] / E4[:, None], 0, 1)
    x_hi = np.clip(hi[None, :] / E4[:, None], 0, 1)
    F = (lambda x: x * x) if kernel == "hc" else (lambda x: 2 * x - x * x)
    return F(x_hi) - F(x_lo)


class FluxEngine:
    """Oscillated + decay-regenerated fluxes for one detector's flux table.

    phi: dict flav -> (nE, nL) array (nu / m^2 / POT, per E bin); E_edges (GeV), L_edges (m).
    """

    def __init__(self, phi, E_edges, L_edges):
        self.phi = {int(f): np.asarray(v, float) for f, v in phi.items()}
        self.E = np.asarray(E_edges, float); self.L = np.asarray(L_edges, float)
        self._Elo, self._Ehi = self.E[:-1][:, None], self.E[1:][:, None]
        self._Llo, self._Lhi = self.L[:-1][None, :], self.L[1:][None, :]
        self.Phi0 = {f: v.sum(1) for f, v in self.phi.items()}
        self._K = {}

    def K(self, kernel):
        if kernel not in self._K:
            self._K[kernel] = migration(self.E, kernel)
        return self._K[kernel]

    def AB(self, p):
        """cell_AB on this grid; the last point is kept, so CC and NC calls at one point share it."""
        key = (p.model, p.dm2, p.Ue2, p.Um2, p.g)
        if getattr(self, "_ab", (None,))[0] != key:
            self._ab = (key, cell_AB(p, self._Elo, self._Ehi, self._Llo, self._Lhi))
        return self._ab[1]

    def fluxes(self, p, parts=False):
        """New CC-visible flux per destination flavour, summed over L: dict dst -> (nE,).

        parts=True returns dict dst -> {'surv','osc_app','dec_app','dec_regen'} where
        surv = same-flavour oscillation term, osc_app = partner -> dst oscillation,
        dec_app = partner -> nu_4 -> dst decays, dec_regen = dst -> nu_4 -> dst decays.
        """
        A, B = self.AB(p)
        K = self.K(p.kernel)
        out = {}
        for dst in self.phi:
            src = PARTNER[dst]
            b, a = FL[dst], FL[src]
            d = {}
            d["surv"] = (self.phi[dst] * p_osc(p, b, b, A, B)).sum(1)
            z = np.zeros(len(self.E) - 1)
            d["osc_app"] = (self.phi[src] * p_osc(p, a, b, A, B)).sum(1) if src in self.phi else z
            if p.c > 0 and p.f[b] > 0:
                dec = 1.0 - B
                par_app = (self.phi[src] * dec).sum(1) * p.U[a] * p.f[b] if src in self.phi else z
                par_reg = (self.phi[dst] * dec).sum(1) * p.U[b] * p.f[b]
                d["dec_app"] = par_app @ K
                d["dec_regen"] = par_reg @ K
            else:
                d["dec_app"] = z; d["dec_regen"] = z
            out[dst] = d if parts else d["surv"] + d["osc_app"] + d["dec_app"] + d["dec_regen"]
        return out


def nc_active(eng, p):
    """Flux still active for NC, per source flavour: P(a -> active) of the oscillating state plus the active share
    of the nu_4 decay daughters (migrated in energy). Reduces to phi (1 - 4 Ua Us S) without decay."""
    A, B = eng.AB(p)
    out = {}
    for f, phi in eng.phi.items():
        Ua = p.U[FL[f]]
        out[f] = (phi * (1 - Ua * p.Us2 * (1 - 2 * A + B) - Ua * (1 - B))).sum(1)
        if p.c > 0:
            out[f] = out[f] + ((phi * (1 - B)).sum(1) * Ua * (p.f["e"] + p.f["mu"])) @ eng.K(p.kernel)
    return out


def event_p_osc(p, src, dst, E_GeV, L_m):
    """Eq. 10 evaluated per event (no averaging) -- for MiniBooNE's fullosc ntuple."""
    Ld = p.Ldec(E_GeV)
    a = np.where(np.isfinite(Ld), 1.0 / Ld, 0.0)
    A = np.exp(-0.5 * a * L_m) * np.cos(2 * K_OSC * p.dm2 * L_m / (E_GeV * 1e3))
    B = np.exp(-a * L_m)
    return p_osc(p, src, dst, A, B)


if __name__ == "__main__":
    # 1) no-decay limit reproduces the standard 3+1 formulae
    import oscillation as O
    p = Params("I", 1.3, 0.03, 0.02, g=0.0)
    E, L = 0.6, 520.0
    s = np.sin(K_OSC * 1.3 * L / 600.0) ** 2
    for a, b in (("mu", "e"), ("e", "e"), ("mu", "mu")):
        x = event_p_osc(p, a, b, np.array([E]), np.array([L]))[0]
        y = O.prob(a, b, s, 0.03, 0.02)
        assert abs(x - y) < 1e-12, (a, b, x, y)
    # 2) probability conservation with decay: P(mu->e)+P(mu->mu)+P(mu->s)+P(->nu4 decayed) = 1 is not
    #    checkable without the sterile row; instead check the fast-decay limit of Eq. 10
    p = Params("I", 1e4, 0.05, 0.003, g=2.5)
    Ld = float(p.Ldec(np.array([0.8]))[0]); print(f"Model I gphi=2.5 dm2=1e4: Ldec(0.8 GeV) = {Ld:.3g} m, f_e={p.f['e']:.3f} f_mu={p.f['mu']:.3f}")
    x = event_p_osc(p, "mu", "mu", np.array([0.8]), np.array([5e4]))[0]
    assert abs(x - (1 - 0.003) ** 2) < 1e-9, x
    p2 = Params("II", 2.7e6, 0.0, 0.012, g=1e-3)
    print(f"Model II ge=1e-3 dm2=2.7 keV^2: Ldec(0.8 GeV) = {float(p2.Ldec(np.array([0.8]))[0]):.3g} m")
    # 3) migration kernels conserve number (parent inside the grid) and give <E_nu>/E4 = 2/3, 1/3
    edges = np.linspace(0, 4, 401)
    for ker, mean in (("hc", 2 / 3), ("hf", 1 / 3)):
        Km = migration(edges, ker); j = 300
        Ec = 0.5 * (edges[1:] + edges[:-1])
        assert abs(Km[j].sum() - 1) < 1e-12
        m = (Km[j] * Ec).sum() / Ec[j]
        assert abs(m - mean) < 5e-3, (ker, m)
    print("decay.py self-checks OK")
