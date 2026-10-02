"""
Coupling-stripped BNB response for the SCALAR Dark-Primakoff signal at SBND and
ICARUS -- the forward model for the SBND+ICARUS joint fit.

WHY THIS IS NOT scan_reach_sbnd_icarus.py: that script runs ICARUS on the NuMI
beam (numi_meson_fn, ICARUS_NUMI_POT). A joint near/far fit REQUIRES both
detectors on the SAME beamline, because the whole point is that the shared BNB
flux normalisation cancels between them. ICARUS also sits on the BNB at z=600 m
(ICARUS_MODULE_CENTERS_BNB), and sbn_backgrounds.py is quoted for BNB at
6.6e20 POT for BOTH detectors -- so BNB is the configuration the backgrounds
match. Here both detectors use the real dk2nu BNB flux and the BNB POT.

WHAT IS COMPUTED: the rate divided by the coupling product squared,
    R_d(m_Zp) = N_d(m_Zp) / P^2 ,     P = g_mu * g_n * Lambda   [MeV^-1]
because the Monte Carlo is coupling-INDEPENDENT (the couplings enter the rate
only as P^2, a pure normalisation) and m_Zp enters only through the Dark-
Primakoff cross-section. So the expensive meson-decay + ray-trace runs ONCE per
detector, and the m_Zp scan is a cheap re-evaluation of sigma -- the same trick
scan_fit_product.py uses.

m_phi is held at the config value (1 MeV, the paper's benchmark). Unlike m_Zp it
changes the meson-decay kinematics, so scanning it needs a fresh MC per point;
that is a later extension, not a free axis here.

Window: E_vis in [0.2, 3.0] GeV, chosen to match sbn_backgrounds.E_RANGE_MEV so
signal and background are counted over the same range.
CAVEAT: our E_vis is the photon energy while the SBN Proposal quotes background
versus RECONSTRUCTED NEUTRINO energy. Those are not the same variable; using one
window for both is an approximation that a binned fit would have to fix.

Run (bbehera):
  export LD_LIBRARY_PATH=$HOME/siren_venv/lib/python3.12/site-packages/siren.libs:$LD_LIBRARY_PATH
  DK2NU_FILE=/home/bbehera/nubeam12M.dk2nu.root ~/siren_venv/bin/python joint_scalar_response.py
Out: output/joint/response_scalar_{SBND,ICARUS}.npz
"""
import os, sys, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
# EXPORT (not just read): the portal configs resolve their process dir from this
# and silently fall back to the INSTALLED siren package when it is unset, which
# would pair this run with months-stale physics.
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

SINGLE_GAMMA_EFF = float(os.environ.get("SINGLE_GAMMA_EFF", "0.10"))
NDEC   = int(os.environ.get("NDEC", "300"))
N_MZP  = int(os.environ.get("N_MZP", "24"))
MZP_GRID = np.geomspace(0.030, 0.200, N_MZP)          # GeV
WIN = (0.200, 3.000)                                   # GeV, matches sbn_backgrounds
# cross-section evaluation grids: wide one for the reference, fine one for the scan
ET_ENGINE = np.concatenate([np.linspace(0.001, 0.3, 120), np.linspace(0.31, 9, 160)])
ET_SCAN   = np.concatenate([np.linspace(0.05, 0.5, 80), np.linspace(0.52, 3.2, 60)])

DETECTORS = {
    # name : (config file, box centers in BNB coords or None for the SBND default, POT)
    "SBND":   ("ScalarPortal_SBND_multichannel.py",   None, SBND_POT),
    "ICARUS": ("ScalarPortal_ICARUS_multichannel.py", "ICARUS_MODULE_CENTERS_BNB", ICARUS_BNB_POT),
}

def build(S, centers, pot, wscale):
    """(E_vis[], G[], dp, product) over the muon channels; G strips sigma."""
    product = S.G_MU_PROD * S.G_N * (S.LAMBDA * 1e-3)      # MeV^-1
    ref_mzp = S.M_ZP; Els, Gs, dp = [], [], None
    for ch in [c for c in S.CHANNELS if "mu" in c]:
        pdg, m_M, m_l, lpdg, nupdg, gsm = S.CHANNELS[ch]
        dp = S.build_onshell_models(pdg, m_M, m_l, lpdg, nupdg)["models"]["primakoff"]._dp
        Ee, ww = [], []
        for ctr in (centers if centers else [None]):
            E2, w2 = SA.analytic_sp(S, ch, n_dec=NDEC, eff_mode="raw", det=ctr,
                                    pot=pot, meson_fn=SA._mesons_dk2nu)
            Ee.append(np.asarray(E2)); ww.append(np.asarray(w2) * wscale)
        El, w = np.concatenate(Ee), np.concatenate(ww)
        dp.m_Zp = ref_mzp
        sig = np.interp(El, ET_ENGINE, [dp.total_xsec(float(e)) for e in ET_ENGINE])
        ok = sig > 0
        Els.append(El[ok]); Gs.append(w[ok] / sig[ok])
        print("    %-6s %6d hits, sum(w)=%.4g" % (ch, ok.sum(), w[ok].sum()), flush=True)
    return np.concatenate(Els), np.concatenate(Gs), dp, product

def rate_over_p2(El, G, dp, product):
    """N_in-window(m_Zp) / product^2 over MZP_GRID.

    The division by product^2 is what makes this a COUPLING-STRIPPED response:
    the MC weights were generated at the config's benchmark couplings, so
    sum(G*sigma) is the rate AT that benchmark. Dividing by product^2 leaves a
    quantity that multiplies by any P^2 to give that coupling's rate.
    """
    m = (El >= WIN[0]) & (El <= WIN[1]); Elw, Gw = El[m], G[m]
    out = np.empty_like(MZP_GRID)
    for i, mzp in enumerate(MZP_GRID):
        dp.m_Zp = float(mzp)
        st = np.array([dp.total_xsec(float(e)) for e in ET_SCAN])
        out[i] = float(np.sum(Gw * np.interp(Elw, ET_SCAN, st))) / product**2
    return out

os.makedirs("output/joint", exist_ok=True)
print("SCALAR BNB response  NDEC=%d  %d m_Zp points  eff=%.2f  window=%s GeV"
      % (NDEC, N_MZP, SINGLE_GAMMA_EFF, WIN), flush=True)
for name, (cfg, centers_attr, pot) in DETECTORS.items():
    print("  [%s] loading %s  POT=%.3e" % (name, cfg, pot), flush=True)
    S = load(cfg, "S_%s" % name)
    centers = getattr(S, centers_attr) if centers_attr else None
    El, G, dp, product = build(S, centers, pot, SINGLE_GAMMA_EFF)
    R = rate_over_p2(El, G, dp, product)
    N_bench = R * product**2
    out = "output/joint/response_scalar_%s.npz" % name
    np.savez(out, mzp_GeV=MZP_GRID, rate_over_p2=R, product_ref=product,
             N_at_product_ref=N_bench, pot=pot, eff=SINGLE_GAMMA_EFF,
             window_GeV=np.asarray(WIN), n_dec=NDEC, m_phi_GeV=S.M_PHI)
    print("  [%s] N at benchmark product %.3e : %.4g (30 MeV) .. %.4g (200 MeV)"
          % (name, product, N_bench[0], N_bench[-1]), flush=True)
    print("  [%s] wrote %s" % (name, out), flush=True)
print("RESPONSE DONE", flush=True)
