"""Absolute test of the paper's OWN single-mediator point -- no anchor, no tuning.

Every other comparison in this directory fits a coupling PRODUCT P against an
anchor, and is therefore blind to the alpha_D degeneracy: Table I quotes only
P = eps1 eps2 g'^2/(4pi), while the rate goes as eps1^2 eps2^2 g'^2 = 16 pi^2 P^2
/ g'^2, so at fixed P the rate still spans orders of magnitude with alpha_D.
For the DOUBLE-mediator row the paper never closes that freedom -- its
bounds-satisfying set (7e-5, 1e-4, 0.5) has P = 3.5e-9, not the Table I 1.3e-7,
so the two are different points and no absolute statement is possible.

The SINGLE-mediator row is the exception. The paper gives
    (eps1, g'_1^2/4pi) ~= (6.0e-5, 1)
as bounds-satisfying, and with eps2 = eps1, g'_2 -> g'_1 (Table I caption) that is
    P = (6.0e-5)^2 * 1 = 3.6e-9,
EXACTLY the Table I single-mediator entry. Fit value and coupling set coincide,
so the predicted number of events is fully determined and can be compared with
the measured excess with no free parameter at all.

Model facts this relies on, all read from the paper rather than assumed:
  * BR(V1 -> 2 chi) : sum_f BR(V1 -> 2f) = 50% : 50%, fixed BY ASSUMPTION, not
    computed from couplings -- so neither branching ratio carries g' dependence
    and the rate scaling really is eps1^2 eps2^2 g'^2.
  * m_V1 < m_chi + m_chi', so V1 -> chi chi' is closed and V1 couples to chi chi
    diagonally for production, chi-chi' off-diagonally for the upscatter.
  * NUCLEUS (coherent) scattering for the single-mediator row -- the Table I
    caption assigns the nucleon limit to the double-mediator row only.

Env: NDEC (default 100), DK2NU_FILE
Out : stdout table + output/paper_single_check.npz
"""
import os, sys, math, importlib.util
import numpy as np

os.environ.setdefault("DK2NU_FILE", "/home/shubham/nubeamHighSample.dk2nu.root")
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
PKG = os.environ.setdefault(
    "SIREN_DNT_DIR",
    os.path.abspath(os.path.join(HERE, "..", "..", "processes", "DarkNewsTables")))
os.environ["UPS_REGIME"] = "coherent"          # nucleus limit -- the paper's choice here
os.environ.setdefault("VEC_M_CHI", "0.008")
os.environ.setdefault("VEC_M_CHI_PRIME", "0.040")
os.environ.setdefault("VEC_M_V1", "0.017")

import _vector_response as VR
import miniboone_data as MB

NDEC = int(os.environ.get("NDEC", "100"))
CFG  = os.path.join(HERE, "VectorPortal_MiniBooNE_fullchain.py")
EBINS = MB.EBINS
COS_EDGES = np.linspace(-1, 1, 16)
MV2 = np.array([0.017])                        # single-mediator: V2 = V1

BENCH = {"tableI_fit":   dict(eps1=7.637e-3, eps2=7.637e-3, alpha_D=2.2288e-3),
         "paper_single": dict(eps1=6.0e-5,   eps2=6.0e-5,   alpha_D=1.0)}


def rate_scale(b):
    """Rate ~ eps1^2 eps2^2 g'^2 with g'^2 = 4 pi alpha_D (BRs fixed by assumption)."""
    return b["eps1"] ** 2 * b["eps2"] ** 2 * 4.0 * math.pi * b["alpha_D"]


def run(name):
    os.environ["VECTOR_BENCHMARK"] = name
    for m in ("S_vec", "AnalyticRate"):
        sys.modules.pop(m, None)
    path = os.path.join("output", "paper_single_resp_%s_d%d.npz" % (name, NDEC))
    E, C = VR.load_or_build(path, MV2, EBINS, COS_EDGES, NDEC, (0.14, 0.30),
                            CFG, PKG, log=print)
    return float(E[0].sum())


print("NDEC=%d  regime=coherent  m_chi=8  m_chi'=40  m_V1=m_V2=17 MeV" % NDEC)
print("MiniBooNE measured excess (11 bins, 200-3000 MeV) = %.1f events" % MB.EXCESS.sum())
res = {}
for nm in BENCH:
    res[nm] = run(nm)
    b = BENCH[nm]
    print("\n%-13s eps1=%.4g eps2=%.4g alpha_D=%.4g -> P=%.4g"
          % (nm, b["eps1"], b["eps2"], b["alpha_D"], b["eps1"] * b["eps2"] * b["alpha_D"]))
    print("%-13s predicted %.4e events" % ("", res[nm]))

# Consistency of the assumed scaling: the two runs differ ONLY in couplings, so
# their ratio must equal rate_scale(a)/rate_scale(b) if the code really scales as
# eps1^2 eps2^2 g'^2. If it does not, the analytic degeneracy argument used
# everywhere in this directory is wrong and must be revisited.
pred = rate_scale(BENCH["paper_single"]) / rate_scale(BENCH["tableI_fit"])
got = res["paper_single"] / res["tableI_fit"]
print("\nscaling check  eps1^2 eps2^2 g'^2 predicts ratio %.4e, measured %.4e  (%.3fx)"
      % (pred, got, got / pred if pred else float("nan")))

ex = MB.EXCESS.sum()
print("\n%-13s %14s %14s" % ("benchmark", "events", "events/excess"))
for nm in BENCH:
    print("%-13s %14.4e %14.4e" % (nm, res[nm], res[nm] / ex))
n = res["paper_single"]
print("\nAt the paper's own single-mediator couplings our chain predicts %.4g events"
      % n)
print("against a measured excess of %.1f -- short by a factor %.4g in RATE,"
      % (ex, ex / n if n > 0 else float("nan")))
print("i.e. %.4g in the coupling product (rate ~ P^2 at fixed alpha_D)."
      % math.sqrt(ex / n) if n > 0 else "")
np.savez(os.path.join("output", "paper_single_check.npz"),
         excess=ex, ndec=NDEC, **{k: v for k, v in res.items()})
