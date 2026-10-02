"""
Coupling-stripped BNB response at SBND and ICARUS for ALL THREE portals --
the forward model for the SBND+ICARUS joint fits.

Generalises joint_scalar_response.py. PORTAL in {scalar, pseudo, vector}.

BOTH DETECTORS ON BNB. A near/far joint fit requires one shared beamline, since
the shared flux normalisation is the mechanism; sbn_backgrounds.py is also quoted
for BNB at 6.6e20 POT for both. (scan_reach_sbnd_icarus.py runs ICARUS on NuMI --
correct for a reach plot, wrong for a joint fit.)

TWO DIFFERENT MASS-SCAN STRATEGIES, because the portals differ:

  scalar / pseudo -- m_Zp enters ONLY through the Dark-Primakoff cross-section.
      So run the meson-decay + ray-trace MC ONCE, store G = w/sigma_ref per hit,
      and rescale by sigma(m_Zp). Cheap: the scan is seconds.

  vector -- the chain is meson -> V1 -> chi chi ; chi N -> chi' N (V2 exchange) ;
      chi' -> chi V1,sig ; V1,sig -> e+e-. m_V2 enters the UPSCATTERING step, and
      the outgoing chi' kinematics (hence the visible energy) depend on it through
      the differential cross-section, not just the total. Stripping a total sigma
      would be an uncontrolled approximation, so the full chain is re-run at every
      mass -- the same choice _vector_response.py makes by mutating S.M_V2.

Couplings enter every portal's rate as P^2 only, so R = N/P^2 is coupling-free:
  scalar/pseudo  P = g_mu * g_n * Lambda      [MeV^-1]
  vector         P = eps1 * eps2 * alpha_D    [dimensionless]
The reference benchmark cancels in R, so VECTOR_BENCHMARK's staleness is harmless
here (it is only a normalisation anchor).

Run (bbehera):
  export LD_LIBRARY_PATH=$HOME/siren_venv/lib/python3.12/site-packages/siren.libs:$LD_LIBRARY_PATH
  PORTAL=pseudo DK2NU_FILE=/home/bbehera/nubeam12M.dk2nu.root ~/siren_venv/bin/python joint_response.py
Out: output/joint/response_<portal>_{SBND,ICARUS}.npz
"""
import os, sys, math, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
PKG = os.environ.setdefault(
    "SIREN_DNT_DIR",
    os.path.abspath(os.path.join(HERE, "..", "..", "processes", "DarkNewsTables")))
os.environ.setdefault("DK2NU_FILE", "/home/shubham/nubeam12M.dk2nu.root")

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m
    spec.loader.exec_module(m); return m

SA = load(os.path.join(PKG, "AnalyticRate.py"), "AnalyticRate")
from sbn_exposures import SBND_POT, ICARUS_BNB_POT

PORTAL = os.environ.get("PORTAL", "scalar")
assert PORTAL in ("scalar", "pseudo", "vector"), PORTAL
IS_VEC = (PORTAL == "vector")
SINGLE_GAMMA_EFF = float(os.environ.get("SINGLE_GAMMA_EFF", "0.10"))
NDEC = int(os.environ.get("NDEC", "100" if IS_VEC else "300"))
N_M  = int(os.environ.get("N_M", "16" if IS_VEC else "24"))
MLO  = float(os.environ.get("M_LO", "0.010" if IS_VEC else "0.030"))
MHI  = float(os.environ.get("M_HI", "2.0"   if IS_VEC else "0.200"))
MGRID = _MFULL = np.geomspace(MLO, MHI, N_M)           # GeV
WIN = (0.200, 3.000)                                   # GeV, matches sbn_backgrounds
ONLY = os.environ.get("ONLY_DET", "")                  # run one detector (parallelism)
# M_SLICE="i0,i1" computes only MGRID[i0:i1] and tags the output file, so the
# expensive vector rebuild can be split across workers; merge_joint_slices.py
# stitches them. The full grid is still used to define the mass values, so every
# slice lands on the same axis.
M_SLICE = os.environ.get("M_SLICE", "")
_SL = tuple(int(x) for x in M_SLICE.split(",")) if M_SLICE else None
if _SL: MGRID = _MFULL[_SL[0]:_SL[1]]
ET_ENGINE = np.concatenate([np.linspace(0.001, 0.3, 120), np.linspace(0.31, 9, 160)])
ET_SCAN   = np.concatenate([np.linspace(0.05, 0.5, 80), np.linspace(0.52, 3.2, 60)])

_SP = {"scalar": "ScalarPortal_%s_multichannel.py",
       "pseudo": "PseudoscalarPortal_%s_multichannel.py"}
CFG = (lambda d: "VectorPortal_%s_fullchain.py" % d) if IS_VEC else \
      (lambda d: _SP[PORTAL] % d)
DETS = {"SBND": (None, SBND_POT), "ICARUS": ("ICARUS_MODULE_CENTERS_BNB", ICARUS_BNB_POT)}

def product_of(S):
    if IS_VEC:
        return S.EPSILON_1 * S.EPSILON_2 * (S.G_D ** 2 / (4.0 * math.pi))
    return S.G_MU_PROD * S.G_N * (S.LAMBDA * 1e-3)

def channels(S):
    """vector uses all channels (eps couples to e and mu alike); the
    (pseudo)scalar sets g_e = 0 in the paper, so only muon channels count."""
    return list(S.CHANNELS) if IS_VEC else [c for c in S.CHANNELS if "mu" in c]

def run_sp(S, centers, pot):
    """scalar/pseudo: MC once, strip sigma, then the m_Zp scan is arithmetic."""
    ref = S.M_ZP; Els, Gs, dp = [], [], None
    for ch in channels(S):
        pdg, m_M, m_l, lpdg, nupdg, gsm = S.CHANNELS[ch]
        dp = S.build_onshell_models(pdg, m_M, m_l, lpdg, nupdg)["models"]["primakoff"]._dp
        Ee, ww = [], []
        for ctr in (centers if centers else [None]):
            E2, w2 = SA.analytic_sp(S, ch, n_dec=NDEC, eff_mode="raw", det=ctr,
                                    pot=pot, meson_fn=SA._mesons_dk2nu)
            Ee.append(np.asarray(E2)); ww.append(np.asarray(w2) * SINGLE_GAMMA_EFF)
        El, w = np.concatenate(Ee), np.concatenate(ww)
        dp.m_Zp = ref
        sig = np.interp(El, ET_ENGINE, [dp.total_xsec(float(e)) for e in ET_ENGINE])
        ok = sig > 0
        Els.append(El[ok]); Gs.append(w[ok] / sig[ok])
        print("      %-6s %7d hits sum(w)=%.4g" % (ch, ok.sum(), w[ok].sum()), flush=True)
    El, G = np.concatenate(Els), np.concatenate(Gs)
    m = (El >= WIN[0]) & (El <= WIN[1]); Elw, Gw = El[m], G[m]
    out = np.empty_like(MGRID)
    for i, mz in enumerate(MGRID):
        dp.m_Zp = float(mz)
        st = np.array([dp.total_xsec(float(e)) for e in ET_SCAN])
        out[i] = float(np.sum(Gw * np.interp(Elw, ET_SCAN, st)))
    return out

def run_vec(S, centers, pot):
    """vector: re-run the full cascade at every m_V2."""
    out = np.empty_like(MGRID)
    for i, mv2 in enumerate(MGRID):
        S.M_V2 = float(mv2)
        tot = 0.0
        for ch in channels(S):
            for ctr in (centers if centers else [None]):
                E2, w2 = SA.analytic_vec(S, ch, n_dec=NDEC, eff_mode="raw", det=ctr,
                                         pot=pot, meson_fn=SA._mesons_dk2nu)
                E2, w2 = np.asarray(E2), np.asarray(w2) * SINGLE_GAMMA_EFF
                if E2.size:
                    k = (E2 >= WIN[0]) & (E2 <= WIN[1]); tot += float(w2[k].sum())
        out[i] = tot
        print("      m_V2=%8.1f MeV -> %.5g ev" % (mv2 * 1e3, tot), flush=True)
    return out

os.makedirs("output/joint", exist_ok=True)
print("%s BNB response  NDEC=%d  %d mass pts [%.3g, %.3g] GeV  eff=%.2f  win=%s"
      % (PORTAL.upper(), NDEC, N_M, MLO, MHI, SINGLE_GAMMA_EFF, WIN), flush=True)
for name, (centers_attr, pot) in DETS.items():
    if ONLY and name != ONLY: continue
    cfg = CFG(name)
    print("  [%s] %s  POT=%.3e" % (name, cfg, pot), flush=True)
    S = load(cfg, "S_%s_%s" % (PORTAL, name))
    centers = getattr(S, centers_attr) if centers_attr else None
    product = product_of(S)
    N = (run_vec if IS_VEC else run_sp)(S, centers, pot)
    R = N / product ** 2
    out = ("output/joint/response_%s_%s.npz" % (PORTAL, name) if not _SL else
           "output/joint/response_%s_%s_s%d_%d.npz" % ((PORTAL, name) + _SL))
    np.savez(out, mass_GeV=MGRID, rate_over_p2=R, product_ref=product,
             N_at_product_ref=N, pot=pot, eff=SINGLE_GAMMA_EFF,
             window_GeV=np.asarray(WIN), n_dec=NDEC, portal=PORTAL,
             slice_idx=np.asarray(_SL if _SL else (0, N_M)), n_full=N_M,
             mass_full=_MFULL)
    print("  [%s] P_ref=%.4e  N: %.4g (%.1f MeV) .. %.4g (%.1f MeV)  -> %s"
          % (name, product, N[0], MGRID[0]*1e3, N[-1], MGRID[-1]*1e3, out), flush=True)
print("RESPONSE DONE (%s)" % PORTAL, flush=True)
