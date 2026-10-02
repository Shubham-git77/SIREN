"""
Shared m_V2 RESPONSE-GRID builder for the vector double-mediator MiniBooNE fit.

Two analyses need the same expensive object and must not drift apart:
  mcmc_fit_vector.py  -- Bayesian posterior over (m_V2, P)
  scan_vector_grid.py -- profile-likelihood Delta-chi2 grid over (m_V2, P)

The object: for each m_V2, (a) the calibrated E_vis histogram on the MiniBooNE
bins at the anchor coupling P0, and (b) the normalised in-window cos-theta shape.
Everything else in the fit is analytic, because the coupling product
P = eps1*eps2*g'^2/(4pi) enters the rate ONLY as (P/P0)^2 -- a pure normalisation
that leaves both shapes untouched.

WHY THIS MODULE EXISTS: the E_vis binning moved from an old 19-bin digitisation to
the corrected 11-bin HEPData set, but the cached response npz was guarded by a
check on the MASS axis only. The stale 19-bin cache kept loading and killed
mcmc_fit_vector.py with an opaque broadcast error (11 vs 19) -- the vector fit was
simply unrunnable. `load_or_build` validates EVERY axis and rebuilds on mismatch.

Beyond the axes it also validates the physics ENGINE (engine_tag) and the DETECTOR
config plus flux file (config_tag) -- neither of which changes any axis, so neither
could be caught by the filename or the shape check.
"""
import os, sys, hashlib, importlib.util
import numpy as np


def engine_tag(pkg_dir):
    """Fingerprint of the physics modules the response is simulated with.

    The cache guard used to validate the mass axis, the binning, the benchmark
    masses and the windows -- every AXIS of the grid -- but nothing about the
    ENGINE. That is the larger hazard: on 2026-08-29/30 analytic_vec_mb gained
    the measured e-like efficiency, the <10 deg pair cut and the nucleon-limit
    upscatter, each of which moves the predicted rate by a factor, and none of
    which changes any axis. A cache built before them would have loaded silently
    and returned the OLD coupling. Hashing AnalyticRate.py and VectorPortal.py
    plus the scattering regime makes any such change invalidate the cache.
    """
    h = hashlib.sha1()
    for fn in ("AnalyticRate.py", "VectorPortal.py"):
        p = os.path.join(pkg_dir, fn)
        if os.path.exists(p):
            h.update(open(p, "rb").read())
    h.update(os.environ.get("UPS_REGIME", "incoherent").encode())
    return h.hexdigest()[:16]


def config_tag(cfg_path):
    """Fingerprint of the DETECTOR the response was simulated for.

    engine_tag covers the shared physics modules, and every axis of the grid is
    validated separately -- but nothing identified the detector config itself.
    cfg_path was passed into build() and never recorded, and the cache filename
    carries only the mass grid and n_dec. So pointing CFG at
    VectorPortal_SBND_fullchain.py with the same mass grid would silently reuse a
    MiniBooNE response: different beam, different target (CH2 vs argon, so a
    different Z^2 and a different mass dependence), different geometry, POT and
    efficiency -- and not one of them changes an axis. Same silent-mismatch class
    as the 19-bin and engine-hash bugs above.

    Hashing the config's CONTENT rather than just its name also invalidates the
    cache when the detector config is edited in place (a POT or efficiency
    change moves the rate by a factor while every axis stays put).

    DK2NU_FILE is folded in for the same reason: the flux file is chosen by the
    environment, not by the config, so BNB and NuMI runs of the same config would
    otherwise collide. Its full path is hashed -- two flux files can share a
    basename.
    """
    h = hashlib.sha1()
    h.update(os.path.basename(cfg_path).encode())
    if os.path.exists(cfg_path):
        h.update(open(cfg_path, "rb").read())
    h.update(os.path.abspath(os.environ.get("DK2NU_FILE", "")).encode())
    return h.hexdigest()[:16]


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def build(mv2_grid, ebins, cos_edges, n_dec, win, cfg_path, pkg_dir, log=print,
          cos_win=None):
    """Simulate the response at every m_V2. Returns (EHIST, CHIST, CCNT).

    EHIST[a] = calibrated E_vis histogram (len(ebins)-1 bins) at benchmark couplings.
    CHIST[a] = in-window cos-theta shape, normalised to unit sum (0 if no events).
    CCNT[a]  = the SAME cos-theta histogram in EVENT COUNTS at the benchmark
               couplings, i.e. before the shape normalisation. Needed to fit the
               angle against MiniBooNE's measured counts rather than against a
               shape: the coupling enters as A = (P/P0)^2, so A * CCNT[a] is the
               predicted angular spectrum with no further freedom.

    cos_win: E_vis range the angular histogram is built over, DEFAULTING to `win`
             (the signal window) for backwards compatibility. For a comparison
             against FIG.8 of arXiv:2006.16883 it must instead be that figure's
             own range, [0.2, 1.25] GeV -- the angular data is integrated over
             those events, not over the signal window.
    """
    cwin = tuple(win) if cos_win is None else tuple(cos_win)
    SA = _load(os.path.join(pkg_dir, "AnalyticRate.py"), "AnalyticRate")
    S = _load(cfg_path, "S_vec")

    # Optional benchmark-mass overrides (GeV). Dutta-Kim Fig.3-LEFT shows TWO vector
    # benchmark sets: (m_chi=8, m_chi'=50, m_V1=17) MeV -- the config default -- and
    # (m_chi=4, m_chi'=100, m_V1=10) MeV. None of these is used to derive anything at
    # config import time (verified: every use is inside build_onshell_models, which
    # analytic_vec_mb calls fresh), so setting the module attribute here is safe --
    # the same reason mutating S.M_V2 per grid point works.
    for env, attr in (("VEC_M_CHI", "M_CHI"), ("VEC_M_CHI_PRIME", "M_CHI_PRIME"),
                      ("VEC_M_V1", "M_V1")):
        if os.environ.get(env):
            setattr(S, attr, float(os.environ[env]))
    build.last_bench = np.array([S.M_CHI, S.M_CHI_PRIME, S.M_V1], float)
    log("[resp] benchmark: m_chi=%.1f  m_chi'=%.1f  m_V1=%.1f MeV"
        % (S.M_CHI * 1e3, S.M_CHI_PRIME * 1e3, S.M_V1 * 1e3))
    if S.M_V1 <= 2 * S.M_CHI:
        log("[resp] WARNING: V1 -> chi chi is CLOSED (m_V1=%.1f <= 2*m_chi=%.1f MeV)"
            % (S.M_V1 * 1e3, 2 * S.M_CHI * 1e3))
    if S.M_CHI_PRIME <= S.M_CHI + S.M_V1:
        log("[resp] WARNING: chi' -> chi V1 is CLOSED (m_chi'=%.1f <= %.1f MeV)"
            % (S.M_CHI_PRIME * 1e3, (S.M_CHI + S.M_V1) * 1e3))

    chans = list(S.CHANNELS)              # vector portal is lepton-universal
    nE, nC = len(ebins) - 1, len(cos_edges) - 1
    EHIST = np.zeros((len(mv2_grid), nE))
    CHIST = np.zeros((len(mv2_grid), nC))
    CCNT = np.zeros((len(mv2_grid), nC))

    for a, mv2 in enumerate(mv2_grid):
        S.M_V2 = float(mv2)
        Eh = np.zeros(nE)
        cos_all, w_all = [], []
        for ch in chans:
            pdg, m_M, m_l, lp, nu, g = S.CHANNELS[ch]
            if (m_M - m_l) <= S.M_V1:     # channel closed for this mediator mass
                continue
            E, w, c = SA.analytic_vec_mb(S, ch, n_dec=n_dec, eff_mode="mb",
                                         return_cos=True, meson_fn=SA._mesons_dk2nu)
            E, w, c = np.asarray(E), np.asarray(w), np.asarray(c)
            if E.size == 0:
                continue
            Eh += np.histogram(E, bins=ebins, weights=w)[0]
            m = (E >= cwin[0]) & (E <= cwin[1])
            cos_all.append(c[m]); w_all.append(w[m])
        EHIST[a] = Eh
        if cos_all:
            cc = np.concatenate(cos_all); ww = np.concatenate(w_all)
            h, _ = np.histogram(cc, bins=cos_edges, weights=ww)
            CCNT[a] = h
            CHIST[a] = h / h.sum() if h.sum() > 0 else h
        log("  m_V2=%7.1f MeV  ->  E_vis total %8.2f ev, angular %8.2f ev"
            % (mv2 * 1e3, Eh.sum(), CCNT[a].sum()))
    return EHIST, CHIST, CCNT


def load_or_build(path, mv2_grid, ebins, cos_edges, n_dec, win,
                  cfg_path, pkg_dir, log=print, cos_win=None, with_counts=False):
    """Reuse `path` only if EVERY axis matches what the caller needs.

    Returns (EHIST, CHIST) by default -- unchanged for every existing caller --
    or (EHIST, CHIST, CCNT) with with_counts=True.
    """
    nE, nC = len(ebins) - 1, len(cos_edges) - 1
    want = ((len(mv2_grid), nE), (len(mv2_grid), nC))
    if os.path.exists(path):
        d = np.load(path)
        EHIST, CHIST = d["EHIST"], d["CHIST"]
        got = (EHIST.shape, CHIST.shape)
        same_masses = ("MV2_GRID" in d and len(d["MV2_GRID"]) == len(mv2_grid)
                       and np.allclose(d["MV2_GRID"], mv2_grid))
        # The PHYSICS the grid was simulated at must match too, not just its shape.
        # Shape-only validation is exactly what let a stale 19-bin cache load and
        # kill mcmc_fit_vector.py; benchmark masses and the cos window are the same
        # kind of silent-mismatch hazard, so check them here rather than relying on
        # callers to encode everything in the filename.
        want_bench = np.array([float(os.environ.get(e, "nan")) for e in
                               ("VEC_M_CHI", "VEC_M_CHI_PRIME", "VEC_M_V1")])
        same_bench = True
        if "BENCH" in d and np.isfinite(want_bench).any():
            got_b = np.asarray(d["BENCH"], float)
            m = np.isfinite(want_bench)
            same_bench = np.allclose(got_b[m], want_bench[m], rtol=1e-9)
        elif "BENCH" not in d and np.isfinite(want_bench).any():
            same_bench = False              # cache predates the tag; cannot verify
        same_win = ("WIN" not in d) or np.allclose(np.asarray(d["WIN"], float), win)
        # the angular window is a separate axis; a cache built over the signal
        # window cannot be reused for a fit against Fig.8's range
        want_cwin = np.asarray(win if cos_win is None else cos_win, float)
        same_cwin = (("CWIN" not in d and cos_win is None)
                     or ("CWIN" in d and np.allclose(np.asarray(d["CWIN"], float), want_cwin)))
        has_ccnt = ("CCNT" in d) or not with_counts
        want_engine = engine_tag(pkg_dir)
        same_engine = ("ENGINE" in d and str(d["ENGINE"]) == want_engine)
        if not same_engine:
            log("[resp] %s was built with engine %s, current is %s -> rebuilding"
                % (path, d["ENGINE"] if "ENGINE" in d else "unrecorded", want_engine))
        want_config = config_tag(cfg_path)
        same_config = ("CONFIG" in d and str(d["CONFIG"]) == want_config)
        if not same_config:
            log("[resp] %s was built for detector config %s (%s), current is %s (%s)"
                " -> rebuilding"
                % (path, d["CONFIG"] if "CONFIG" in d else "unrecorded",
                   d["CFGNAME"] if "CFGNAME" in d else "unrecorded",
                   want_config, os.path.basename(cfg_path)))
        if not same_cwin:
            log("[resp] %s used angular window %s, want %s -> rebuilding"
                % (path, d["CWIN"] if "CWIN" in d else "unrecorded", want_cwin))
        if not has_ccnt:
            log("[resp] %s predates the angular counts -> rebuilding" % path)
        if not same_bench:
            log("[resp] %s was built at a DIFFERENT benchmark %s (want %s) -> rebuilding"
                % (path, d["BENCH"] if "BENCH" in d else "unrecorded", want_bench))
        if not same_win:
            log("[resp] %s used cos window %s, want %s -> rebuilding"
                % (path, d["WIN"], win))
        if (got == want and same_masses and same_bench and same_win and same_cwin
                and has_ccnt and same_engine and same_config):
            log("[resp] reusing %s  EHIST%s" % (path, EHIST.shape))
            return (EHIST, CHIST, d["CCNT"]) if with_counts else (EHIST, CHIST)
        log("[resp] %s is STALE (have EHIST%s masses=%s, need EHIST%s matching grid)"
            " -> rebuilding" % (path, got[0], "ok" if same_masses else "differ", want[0]))
    log("[resp] building response over %d m_V2 points (n_dec=%d) ..." % (len(mv2_grid), n_dec))
    EHIST, CHIST, CCNT = build(mv2_grid, ebins, cos_edges, n_dec, win, cfg_path, pkg_dir,
                               log=log, cos_win=cos_win)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, EHIST=EHIST, CHIST=CHIST, CCNT=CCNT,
             MV2_GRID=np.asarray(mv2_grid), N_DEC=n_dec,
             BENCH=getattr(build, "last_bench", np.array([np.nan] * 3)),
             WIN=np.asarray(win),
             CWIN=np.asarray(win if cos_win is None else cos_win),
             ENGINE=engine_tag(pkg_dir),
             CONFIG=config_tag(cfg_path),
             CFGNAME=os.path.basename(cfg_path),
             FLUX=os.path.abspath(os.environ.get("DK2NU_FILE", "")),
             REGIME=os.environ.get("UPS_REGIME", "incoherent"))
    log("[resp] saved -> %s" % path)
    return (EHIST, CHIST, CCNT) if with_counts else (EHIST, CHIST)
