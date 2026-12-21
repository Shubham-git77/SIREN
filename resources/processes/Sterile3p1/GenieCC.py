"""SIREN CrossSection: neutrino charged-current scattering from GENIE G18_10a_02_11b.

Total cross section: GENIE tot_cc spline for (flavour, nucleus), in cm^2 per nucleus.
Final state: an event drawn from a GENIE kinematics library (gevgen, 1/E spectrum) at the
nearest library energy, its lepton (E_l, cos theta_l) kept and the lepton energy scaled by
E_nu / E_lib (sub-percent: library events are binned in 1% steps of ln E). The hadronic system
takes the remaining four-momentum (target at rest). Secondaries: [charged lepton, Hadrons].

Weighting: the SAME instance must serve as injection and physical process. Its
FinalStateProbability is then identical on both sides of SIREN's weight ratio and cancels,
which is why it can return 1 (kinematics are sampled from the library, not from a density).
Do not mix this class with a different physical cross section in one weighter.

Rates and the 3+1 analysis do NOT need this class (predict.py works on flux tables and
response matrices); it exists so the SIREN injector path can produce the same CC events with
full geometry, and serves as the cross-check of the flux-table engine.
"""
import os
import numpy as np

try:
    from siren.interactions import CrossSection as _CrossSection
    from siren import dataclasses
    from siren.dataclasses import Particle
    from siren.injection import PhaseSpaceConvention as _Conv
    from siren.injection import PhaseSpaceTopology as _Topo
    from siren.injection import PhaseSpaceMeasure as _Meas
    _HAVE_SIREN = True
except Exception:          # standalone use / testing
    _CrossSection = object
    _HAVE_SIREN = False

_HERE = os.path.dirname(os.path.abspath(__file__))
XSEC_NPZ = os.path.join(_HERE, "genie_xsec_G18_10a_02_11b.npz")
KINLIB_NPZ = os.path.join(_HERE, "genie_kinlib_cc.npz")
FLAV_NAME = {12: "nu_e", -12: "nu_e_bar", 14: "nu_mu", -14: "nu_mu_bar"}
LEPTON = {12: 11, -12: -11, 14: 13, -14: -13}
LEP_MASS = {11: 0.000511, 13: 0.1056584}
NUCLEUS = {"Ar40": (1000180400, 37.2155), "C12": (1000060120, 11.1749), "H1": (2212, 0.938272)}


class GenieCCTables:
    """Pure-python core: totals and library sampling (usable without SIREN)."""

    def __init__(self, nucleus, flavours=(12, -12, 14, -14)):
        self.nucleus = nucleus
        z = np.load(XSEC_NPZ)
        self.E = z["E"]
        self.tot = {f: z[f"{FLAV_NAME[f]}|{nucleus}|tot_cc"] * 1e-38 for f in flavours}
        self.lib = {}
        if os.path.exists(KINLIB_NPZ):
            k = np.load(KINLIB_NPZ)
            for f in flavours:
                key = f"{f}|{nucleus}"
                if key + "|Ev" in k:
                    Ev = k[key + "|Ev"]; o = np.argsort(Ev)
                    self.lib[f] = (Ev[o], k[key + "|El"][o], k[key + "|cosl"][o])

    def total(self, flav, E):
        return float(np.interp(E, self.E, self.tot[flav], left=0.0)) if flav in self.tot else 0.0

    def sample(self, flav, E, u):
        """u in [0,1): returns (E_l, cos theta_l). Picks among the 64 library events nearest in E."""
        Ev, El, cl = self.lib[flav]
        i = np.searchsorted(Ev, E)
        lo = max(0, i - 32); hi = min(len(Ev), lo + 64); lo = max(0, hi - 64)
        j = lo + int(u * (hi - lo))
        m = LEP_MASS[abs(LEPTON[flav])]
        El_s = max(El[j] * E / Ev[j], m * 1.0001)
        return El_s, float(cl[j])


class GenieCC(_CrossSection):
    def __init__(self, nucleus="Ar40", flavours=(12, -12, 14, -14)):
        super().__init__()
        self.t = GenieCCTables(nucleus, flavours)
        self.flavours = tuple(flavours)
        self.tgt_pdg, self.tgt_mass = NUCLEUS[nucleus]

    # ---- signatures ----
    def _tgt(self):
        tt = Particle.ParticleType(self.tgt_pdg)
        return Particle.ParticleType.HNucleus if tt == Particle.ParticleType.PPlus else tt

    def GetPossibleTargets(self):
        return [self._tgt()]

    def GetPossibleTargetsFromPrimary(self, primary_type):
        return self.GetPossibleTargets() if int(primary_type) in self.flavours else []

    def GetPossiblePrimaries(self):
        return [Particle.ParticleType(f) for f in self.flavours]

    def _sig(self, f):
        s = dataclasses.InteractionSignature()
        s.primary_type = Particle.ParticleType(f)
        s.target_type = self._tgt()
        s.secondary_types = [Particle.ParticleType(LEPTON[f]), Particle.ParticleType.Hadrons]
        return s

    def GetPossibleSignatures(self):
        return [self._sig(f) for f in self.flavours]

    def GetPossibleSignaturesFromParents(self, primary_type, target_type):
        f = int(primary_type)
        return [self._sig(f)] if f in self.flavours and target_type == self._tgt() else []

    # ---- cross sections ----
    def TotalCrossSection(self, arg1, energy=None, target=None):
        if _HAVE_SIREN and isinstance(arg1, dataclasses.InteractionRecord):
            return self.t.total(int(arg1.signature.primary_type), arg1.primary_momentum[0])
        return self.t.total(int(arg1), energy)

    def TotalCrossSectionAllFinalStates(self, record):
        return self.TotalCrossSection(record)

    def DifferentialCrossSection(self, arg1, *a):
        return self.TotalCrossSection(arg1, *a)

    def FinalStateProbability(self, record):
        return 1.0 if self.TotalCrossSection(record) > 0 else 0.0

    def InteractionThreshold(self, interaction):
        return 0.0

    def TargetMass(self, target_type):
        return self.tgt_mass

    def SecondaryMasses(self, secondary_types):
        return [LEP_MASS[abs(int(secondary_types[0]))], 0.0]

    def SecondaryHelicities(self, record):
        return [record.primary_helicity, record.target_helicity]

    def DensityVariables(self):
        return ["Bjorken x", "Bjorken y"]

    def Convention(self):
        return _Conv.MandelstamST

    def Topology(self):
        return _Topo.Scatter2to2

    def Measure(self):
        return _Meas.MandelstamQ2()

    def equal(self, other):
        return self is other

    def SampleFinalState(self, record, random):
        f = int(record.signature.primary_type)
        p = np.array(record.primary_momentum, float)
        E = p[0]
        El, cl = self.t.sample(f, E, random.Uniform(0.0, 1.0))
        lep = LEPTON[f]; m = LEP_MASS[abs(lep)]
        pl = np.sqrt(max(El * El - m * m, 0.0)); sl = np.sqrt(max(1 - cl * cl, 0.0))
        ph = random.Uniform(0.0, 2 * np.pi)
        v = np.array([pl * sl * np.cos(ph), pl * sl * np.sin(ph), pl * cl])
        z = p[1:] / max(np.linalg.norm(p[1:]), 1e-12)
        arb = np.array([0, 1, 0]) if abs(z[1]) < 0.9 else np.array([1, 0, 0])
        x = np.cross(z, arb); x /= np.linalg.norm(x); y = np.cross(z, x)
        vl = np.column_stack([x, y, z]) @ v
        P_l = np.array([El, *vl])
        P_h = np.array([E + self.tgt_mass - El, *(p[1:] - vl)])
        for sec in record.get_secondary_particle_records():
            if int(sec.type) == lep:
                sec.four_momentum = P_l; sec.mass = m
            else:
                sec.four_momentum = P_h
                sec.mass = float(np.sqrt(max(P_h[0] ** 2 - P_h[1:] @ P_h[1:], 0.0)))
