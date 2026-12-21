"""Detector definitions for the 3+1 study: fiducial volumes in the BEAM frame, targets, exposure.

All positions in metres. Frames and placements come from
resources/detectors/SBN/SBN-v1/sbn_geometry.py (G4BNB bsim::Location values and the
icaruscode GNuMIFlux.xml ICARUS->NuMI rotation), so the dk2nu decay vertices (beam frame)
and the detector points share one coordinate system.

Fiducial choices (documented, adjustable):
  SBND      TPC active x,y in [-2,2], z in [0,5] (LArSoft); FV 25 cm from the sides,
            30 cm upstream, 50 cm downstream -- the SBN-proposal (arXiv:1503.01520) nu_e FV.
  MicroBooNE TPC active 2.56 x 2.33 x 10.37 m, centred on the G4BNB location (0,0,470) as in
            sbn_geometry; FV as SBND (25/30/50 cm), used for the event PROJECTIONS only. The flux table
            averages the flux over an older 10 cm FV (same density to <1%); the data fits use released responses.
  MiniBooNE sphere R = 5.0 m (the nu_e analysis FV) about (0, 1.896, 541.34).
  ICARUS    two cryostats (active 3.0 x 3.16 x 17.95 m each) placed with R_ICARUS_TO_NUMI,
            T_ICARUS_IN_NUMI_M into the NuMI frame; FV as SBND (25/30/50 cm).
These are DETECTOR exposures; the flux tables are already normalised per POT with the simulated POT stored in
the dk2nu files (dkmeta/pots: BNB 1.2e7, NuMI 1e6).
Exposures: SBND 7.0e20 (collected in its first two years, arXiv:2610.11782); MiniBooNE 18.75e20 (nu mode, 2020
release); MicroBooNE 6.369e20 (Wire-Cell inclusive eLEE, the same exposure as the data fit); ICARUS-NuMI 3.4e20 = NuMI FHC POT actually
collected by ICARUS in Run 1 (0.68e20, 2022) + Run 2 (2.7e20, 2022-23) (ICARUS NuFact 2024 / NuInt 2024 talks;
the published CCQE-like analysis, arXiv:2604.24925, uses a 2.5e20 subset; Run 3 is RHC and does not apply to the
FHC flux table). Previously a 3e21 placeholder. Override with env POT_<DET>.
"""
import os
import sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "..", "detectors", "SBN", "SBN-v1"))
import sbn_geometry as G  # noqa: E402

N_A = 6.02214076e23
# number densities [1/m^3]
LAR_RHO = 1.3954e6             # g/m^3
N_AR40 = LAR_RHO / 39.948 * N_A
OIL_RHO = 0.845e6              # g/m^3 mineral oil, modelled as CH2
N_CH2 = OIL_RHO / 14.027 * N_A


class Box:
    """Axis-aligned box in a detector-native frame, placed by a rigid transform."""

    def __init__(self, lo, hi, R=np.eye(3), t=np.zeros(3)):
        self.lo = np.asarray(lo, float); self.hi = np.asarray(hi, float)
        self.R = np.asarray(R, float); self.t = np.asarray(t, float)
        self.volume = float(np.prod(self.hi - self.lo))

    def sample(self, n, rng):
        u = rng.random((n, 3))
        p = self.lo + u * (self.hi - self.lo)
        return p @ self.R.T + self.t


class Sphere:
    def __init__(self, r, c):
        self.r = float(r); self.c = np.asarray(c, float)
        self.volume = 4 / 3 * np.pi * self.r ** 3

    def sample(self, n, rng):
        v = rng.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
        rad = self.r * rng.random(n) ** (1 / 3)
        return self.c + v * rad[:, None]


class Composite:
    """Union of disjoint volumes, sampled in proportion to their volume."""

    def __init__(self, parts):
        self.parts = parts
        self.volume = sum(p.volume for p in parts)

    def sample(self, n, rng):
        f = np.array([p.volume for p in self.parts]) / self.volume
        k = rng.choice(len(self.parts), n, p=f)
        out = np.empty((n, 3))
        for i, p in enumerate(self.parts):
            s = k == i
            out[s] = p.sample(int(s.sum()), rng)
        return out


def _fv_box(lo, hi, side, up, down):
    lo = np.array(lo, float); hi = np.array(hi, float)
    return [lo[0] + side, lo[1] + side, lo[2] + up], [hi[0] - side, hi[1] - side, hi[2] - down]


def _sbnd():
    lo, hi = _fv_box([-2.0, -2.0, 0.0], [2.0, 2.0, 5.0], .25, .30, .50)
    T = G.transform("SBND_LArSoft", "BNB")
    return Box(lo, hi, T.R, T.t)


def _microboone():
    a = np.array([1.28125, 1.165, 5.184])
    lo, hi = _fv_box(-a, a, .25, .30, .50)
    T = G.transform("MicroBooNE_LArSoft", "BNB")
    return Box(lo, hi, T.R, T.t)


def _miniboone():
    return Sphere(5.0, G.convert([0, 0, 0], "MiniBooNE_local", "BNB"))


def _icarus(beam="NuMI"):
    T = G.transform("ICARUS_LArSoft", beam)
    parts = []
    for xc in (-2.10215, +2.10215):
        lo, hi = _fv_box([xc - 1.5, -0.202 - 1.58, -8.975], [xc + 1.5, -0.202 + 1.58, 8.975], .25, .30, .50)
        parts.append(Box(lo, hi, T.R, T.t))
    return Composite(parts)


DETECTORS = {
    #  name          beam    volume factory   targets {nucleus: number density 1/m^3}        POT
    "SBND":       dict(beam="BNB",  vol=_sbnd,       targets={"Ar40": N_AR40},                       pot=7.0e20),
    "MicroBooNE": dict(beam="BNB",  vol=_microboone, targets={"Ar40": N_AR40},                       pot=6.369e20),
    "MiniBooNE":  dict(beam="BNB",  vol=_miniboone,  targets={"C12": N_CH2, "H1": 2 * N_CH2},        pot=18.75e20),
    "ICARUS":     dict(beam="NuMI", vol=_icarus,     targets={"Ar40": N_AR40},                       pot=3.4e20),
    # ICARUS as the SBN far detector on the BNB (600 m); 6.6e20 POT as in the SBN proposal
    "ICARUS_BNB": dict(beam="BNB",  vol=lambda: _icarus("BNB"), targets={"Ar40": N_AR40},            pot=6.6e20),
}


def get(name):
    d = dict(DETECTORS[name])
    d["name"] = name
    d["volume"] = d["vol"]()
    d["pot"] = float(os.environ.get("POT_" + name.upper(), d["pot"]))
    return d


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for n in DETECTORS:
        d = get(n); p = d["volume"].sample(200000, rng)
        mass_t = sum(nd * {"Ar40": 39.948, "C12": 12.011, "H1": 1.008}[k] / N_A for k, nd in d["targets"].items()) * d["volume"].volume / 1e6
        print(f"{n:11s} beam={d['beam']:4s} FV={d['volume'].volume:8.2f} m3  mass={mass_t:7.1f} t  "
              f"centre(beam frame)={p.mean(0).round(2)}  |c|={np.linalg.norm(p.mean(0)):.1f} m  POT={d['pot']:.3g}")
