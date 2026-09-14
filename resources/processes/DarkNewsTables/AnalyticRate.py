"""
Validated analytic rate engine for the SBND meson-portal signals.

This is the AUTHORITATIVE rate calculator for the SBND scripts: a low-variance
sigma*N*chord ray-trace through the SBND liquid-argon TPC. It replaces the SIREN
directed importance sampler, which over-estimates these rates 60-400x via an
uncancelled production boost-Jacobian (validated against this estimator, the
MiniBooNE channel_hist cross-calibration, and a physical-ceiling argument).

Scalar / pseudoscalar : meson -> l nu phi ; phi N -> gamma N (single photon),
                        E_vis = E_gamma ~ E_phi.
Vector (double-med.)  : meson -> l nu V1 ; V1 -> chi chi ; chi N -> chi' N
                        (upscatter) ; chi' -> chi V1_sig ; V1_sig -> e+e-,
                        E_vis = E_{V1_sig} (full cascade, NOT the E_chi proxy).

Each routine returns per-hit (E_vis [GeV], weight [events at the given POT]).
"""
import math
import os
import numpy as np

# SBND geometry (BNB frame, metres) + liquid-argon target
DET  = np.array([0.7378, 0.0, 110.0])     # SBND center (G4BNB location)
N_AR = 2.1036e22                          # argon nuclei / cm^3 (rho=1.3954 g/cc)

# -----------------------------------------------------------------------------
# Detection efficiency models.  Three eff_mode options are supported downstream:
#   "raw"    : eff = 1 (bare sigma*N*chord yield; pending detector response)
#   "mb"     : MiniBooNE single-photon *selection* efficiency PLACEHOLDER (below).
#              NOT SBND -- a Cherenkov-oil selection curve; kept for back-compat.
#   "lartpc" : SBND-specific EM-shower efficiency (the physical one for SBND):
#                eff = P_convert&contain(SBND geometry) * reco_turnon_LAr(E).
# -----------------------------------------------------------------------------

# --- (mb) MiniBooNE single-photon (gamma/electron) selection efficiency ------
# CORRECTED 2026-08-10: this is the OFFICIAL MiniBooNE table (2012 nue/nuebar
# data release, eg_effs.csv -- efficiency vs GENERATED gamma/electron energy,
# cited by Wang/Alvarez-Ruso/Nieves arXiv:1407.6060 Fig.2 as ref [20], the same
# efficiency source the Dutta-Kim paper cites as ref [77]). Verified: the prior
# table matched this exactly up to 850 MeV (was NOT fabricated) but was
# truncated there and clamped flat above it via np.interp(right=_EF[-1]).
# The efficiency actually keeps falling sharply above ~900 MeV (0.102 -> 0.026
# by 2000 MeV, a 4x drop) which was completely missing. Since the fit's data
# now extends to a 2250 MeV overflow bin, this flat high-energy clamp was
# giving high-E events ~4x too much weight -- a strong candidate for biasing
# the fitted m_Zp upward.
_EE = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85,
                 0.95, 1.05, 1.20, 1.40, 1.60, 1.80, 2.00])
_EF = np.array([0.000, 0.089, 0.135, 0.139, 0.131, 0.123, 0.116, 0.106, 0.102,
                 0.095, 0.089, 0.082, 0.073, 0.067, 0.052, 0.026])
# The official table stops at 2 GeV, but the corrected E_vis binning has an
# overflow bin running to 3 GeV, so something has to be said about 2-3 GeV.
# Clamping at the last value (the previous behaviour, right=_EF[-1]) freezes
# the efficiency at 0.026 exactly where the measured curve is falling fastest
# -- it halves every 0.20 GeV over the last two tabulated points -- and that
# overstates 3 GeV acceptance by a factor ~32. It is the same mistake as the
# original clamp at 850 MeV, one bin further out.
#
# Instead continue the MEASURED trend: log-linear in E, with the slope taken
# from the last two tabulated points (d ln eff/dE = -3.466 /GeV). That is an
# extrapolation, not data, but it is derived from the curve's own behaviour
# rather than invented, and it goes the physically right way -- MiniBooNE's
# nu_e CCQE acceptance does not plateau at 3 GeV, where the BNB flux is
# essentially gone. Beyond the extrapolation range efficiency is zero.
_EFF_TAIL_SLOPE = np.log(_EF[-1] / _EF[-2]) / (_EE[-1] - _EE[-2])   # /GeV, negative
_EFF_TAIL_EMAX = 3.0                                                # GeV, data edge


def eff_vec(E):
    E = np.asarray(E, float)
    e = np.interp(E, _EE, _EF, left=0.0, right=np.nan)
    tail = _EF[-1] * np.exp(_EFF_TAIL_SLOPE * (E - _EE[-1]))
    e = np.where(np.isnan(e), np.where(E <= _EFF_TAIL_EMAX, tail, 0.0), e)
    return np.where(E >= 0.140, e, 0.0)

# --- (mb, vector e+e-) MiniBooNE electron-like (nu_e) efficiency --------------
# The vector signal is a collimated e+e- pair that MiniBooNE reconstructs as a
# SINGLE electron-like ring -- Dutta & Kim (2110.11944): "the two Cherenkov rings
# ... overlap and appear single-ring-like".
#
# CORRECTED 2026-08-29: this was a FLAT 0.20, self-flagged in its own comment as a
# "representative value ... refine with the Patterson/Wang energy-dependent curve".
# Dutta-Kim state they adopt "energy-dependent detection efficiencies [76, 77]",
# where [77] is Wang/Alvarez-Ruso/Nieves arXiv:1407.6060 -- whose Fig.2 efficiency
# is the SAME official MiniBooNE 2012 release table (eg_effs.csv) already tabulated
# above as _EE/_EF, and that table is efficiency vs generated GAMMA-OR-ELECTRON
# energy, so it applies to an electron-like ring exactly as it does to a photon.
# There is therefore no separate curve to invent: e-like uses the measured one.
# The flat 0.20 was also ~2x too high over 0.15-1 GeV, where the table runs
# 0.089-0.135.
#
# EFF_ELIKE_FLAT reproduces the old behaviour for back-comparison only.
EFF_ELIKE_FLAT = None        # set to 0.20 to restore the pre-2026-08-29 placeholder
def eff_elike(E):
    E = np.asarray(E, float)
    if EFF_ELIKE_FLAT is not None:
        return np.where(E >= 0.140, EFF_ELIKE_FLAT, 0.0)
    return eff_vec(E)        # measured gamma/electron curve, energy-dependent


# --- (mb) MiniBooNE DETECTOR RESOLUTION -------------------------------------
# Until 2026-09-13 no smearing was applied anywhere: truth-level E_vis and
# cos(theta) were compared directly against MiniBooNE's RECONSTRUCTED data.
# Dutta-Kim do not smear either (their entire detector treatment is one sentence:
# a 140 MeV threshold, a <10 deg pair cut, and cited efficiencies), so the
# comparison against their bands is consistent either way -- but the comparison
# against MEASURED data was not.
#
# SOURCE, and it is a real measurement rather than an assumption: Patterson,
# Laird, Liu, Meyers, Stancu & Tanaka, Nucl. Instrum. Meth. A 608, 206 (2009),
# arXiv:0902.2222 -- MiniBooNE's own extended-track reconstruction paper, which
# is reference [76] of Dutta-Kim arXiv:2110.11944 (v3 numbering). Section 7,
# "Typical performance numbers for nu_e CCQE events: 20 cm vertex resolution,
# 12% kinetic energy resolution, and 4 deg angular resolution."
#
# WHICH CURVE APPLIES TO WHICH SIGNAL:
#   vector        -> the e+e- pair is reconstructed as ONE electron-like ring, so
#                    the nu_e CCQE numbers above are the right ones.
#   scalar/pseudo -> a single photon. Patterson Fig. 18/21 show the photon
#                    direction error degrading at low energy (the NC pi0 curve
#                    runs to ~10-14 deg below a few hundred MeV) because a
#                    low-energy shower gives little directional information.
#                    PHOTON_THETA_LOWE captures that as a mild 1/sqrt(E) rise on
#                    the same 4 deg base; it is an interpolation of their figure,
#                    not a quoted number, and is flagged as such.
#
# Measured effect, so this is not taken on faith: an angular smearing of up to
# 10 deg moves the forward fraction by at most 8 points against a ~40 point
# discrepancy, and an energy resolution of up to 15%/sqrt(E) moves the fitted
# coupling by under 3%. Smearing is therefore a correctness improvement, not a
# rescue -- it does not close the angular gap.
MB_SMEAR      = os.environ.get("MB_SMEAR", "1") == "1"   # on by default
MB_E_RES      = float(os.environ.get("MB_E_RES", "0.12"))   # fractional, nu_e CCQE
MB_THETA_RES  = float(os.environ.get("MB_THETA_RES", "4.0"))  # deg, nu_e CCQE
PHOTON_THETA_LOWE = float(os.environ.get("MB_PHOTON_THETA_LOWE", "1.0"))
PHOTON_E_PIVOT    = 0.400   # GeV, where the photon angular term equals the base


def mb_theta_res_deg(E, kind="elike"):
    """Angular resolution [deg] vs energy for a MiniBooNE-reconstructed object."""
    E = np.asarray(E, float)
    if kind == "elike":
        return np.full_like(E, MB_THETA_RES)
    # photon: 4 deg base with a 1/sqrt(E) low-energy rise (Patterson Fig. 18/21)
    return MB_THETA_RES * (1.0 + PHOTON_THETA_LOWE *
                           (np.sqrt(PHOTON_E_PIVOT / np.maximum(E, 0.02)) - 1.0))


def mb_smear(E, cos_t, rng, kind="elike"):
    """Apply MiniBooNE energy and angular resolution to (E_vis, cos theta).

    The angle is smeared as a POLAR deflection about the particle's own axis with
    a uniform azimuth -- the correct way to blur a direction. Adding Gaussian
    noise to cos(theta) directly is wrong near cos = 1, where the Jacobian
    diverges and the forward peak lives.
    Returns (E_reco, cos_reco); energies are floored at zero.
    """
    E = np.asarray(E, float); cos_t = np.asarray(cos_t, float)
    if not MB_SMEAR or E.size == 0:
        return E, cos_t
    E_r = np.maximum(E * (1.0 + MB_E_RES * rng.standard_normal(E.shape)), 0.0)
    th = np.arccos(np.clip(cos_t, -1.0, 1.0))
    a = np.radians(mb_theta_res_deg(E, kind)) * rng.standard_normal(E.shape)
    ph = rng.uniform(0.0, 2.0 * math.pi, E.shape)
    c = (np.cos(th) * np.cos(a) + np.sin(th) * np.sin(a) * np.cos(ph))
    return E_r, np.clip(c, -1.0, 1.0)


# --- (mb, vector) e+e- pair angular separation --------------------------------
# Dutta-Kim adopt "a <10 deg angular separation for e+e- pairs" as part of the
# MiniBooNE selection: a wider pair resolves into two Cherenkov rings and fails the
# single-ring nu_e CCQE cut. This is a REAL cut with a real efficiency, not a
# formality -- for a two-body V1 -> e+e- decay the MINIMUM lab opening angle is
# 2*arctan(1/(gamma*beta)), which at E_V1 = 250 MeV and m_V1 = 17 MeV (gamma = 14.7)
# is already 7.8 deg. Asymmetric decays open much wider. So the cut selects a band
# of near-symmetric decays and its acceptance must be SIMULATED, which is what
# pair_separation does; the code previously assumed 100% acceptance while asserting
# an opening of "~3 deg".
PAIR_SEP_MAX_DEG = 10.0

def pair_separation(E_V1, dV1, m_V1, rng):
    """Simulate V1 -> e+e- and return (opening_angle_deg, reco_direction).

    Isotropic in the V1 rest frame, where each electron has E* = p* = m_V1/2
    (m_e is negligible at these energies). The reconstructed direction is the
    ENERGY-WEIGHTED sum of the two tracks -- what a merged Cherenkov ring gives.
    """
    E_V1 = np.asarray(E_V1, float)
    p_V1 = np.sqrt(np.maximum(E_V1 ** 2 - m_V1 ** 2, 0.0))
    xc, yc = basis(dV1)
    Es = 0.5 * m_V1
    c = rng.uniform(-1.0, 1.0, E_V1.shape)
    az = rng.uniform(0.0, 2.0 * math.pi, E_V1.shape)
    E1, d1 = boost(E_V1, p_V1, dV1, xc, yc, Es, Es, c, az)
    E2, d2 = boost(E_V1, p_V1, dV1, xc, yc, Es, Es, -c, az + math.pi)
    cosop = np.clip(np.sum(d1 * d2, axis=1), -1.0, 1.0)
    prec = E1[:, None] * d1 + E2[:, None] * d2
    n = np.linalg.norm(prec, axis=1)
    n = np.where(n > 0, n, 1.0)
    return np.degrees(np.arccos(cosop)), prec / n[:, None]

# --- (lartpc) SBND liquid-argon EM-shower efficiency -------------------------
# Two factors, kept separate and transparent:
#  (1) photon pair-conversion + shower containment INSIDE the SBND fiducial
#      volume -- computed from SBND's own geometry (the TPC box) by ray-tracing
#      each photon from its scatter vertex.  X0(LAr)=14 cm => pair-conversion
#      mean free path lambda = (9/7) X0 = 18 cm.  CONT_MARGIN insets each active
#      wall so the shower has room to develop/contain (~1.8 X0, rough EM
#      containment for 0.1-0.3 GeV showers).
#  (2) a GENERIC-LArTPC EM-shower reconstruction turn-on -- NOT SBND-specific
#      (the LAr medium + wire readout is common to SBND/MicroBooNE/ICARUS);
#      flagged as such and refinable the moment SBND publishes its own MC.
X0_LAR      = 14.0                    # cm, LAr radiation length
LAMBDA_CONV = (9.0 / 7.0) * X0_LAR    # cm, photon pair-conversion m.f.p. = 18.0 cm
EC_LAR      = 0.032                   # GeV, critical energy in argon, 610 MeV/(Z+1.24)
CONT_MARGIN = float(os.environ.get("LAR_CONT_MARGIN", "0.25"))   # m, inset per wall

# --- (lartpc) the reco turn-on is a DETECTOR PARAMETER, not a computed quantity --
# Everything above is physics we can compute: X0 and the conversion mean free path
# are properties of argon, and the containment inset is checked against the shower
# depth t_max = X0 ln(E/Ec), which at 200 MeV is 26 cm -- i.e. the 25 cm default is
# about right for our spectra, too tight only above ~1 GeV.
#
# The turn-on is different in kind. It encodes wire signal-to-noise, hit finding
# and shower clustering, and it cannot be derived from first principles here; it
# has to come from a detector MC or a published selection. The values below are a
# GENERIC-LAr placeholder, not an SBND or ICARUS measurement.
#
# WHY THIS MATTERS, measured 2026-09-13 rather than asserted: the SCALAR rate is
# dominated by it. Moving E50 from 50 to 150 MeV multiplies the SBND/ICARUS scalar
# rate by 0.35, because 67% of scalar events sit below 150 MeV. The pseudoscalar
# (10.7% below 150 MeV) moves by 0.89 and the vector by 0.74. So the scalar SBN
# prediction is currently a statement about this placeholder as much as about the
# model, and it must be quoted with a band -- see reco_turnon_band().
#
# All four are environment-overridable so the systematic can be scanned without
# editing code, and so a published curve can replace them when one is adopted.
RECO_PLATEAU = float(os.environ.get("LAR_RECO_PLATEAU", "0.90"))  # contained-shower plateau
RECO_E50     = float(os.environ.get("LAR_RECO_E50",     "0.050")) # GeV, 50% point
RECO_W       = float(os.environ.get("LAR_RECO_W",       "0.015")) # GeV, turn-on width
RECO_ETHR    = float(os.environ.get("LAR_RECO_ETHR",    "0.030")) # GeV, hard threshold

# Range to quote the systematic over. The low variant is an optimistic selection
# (threshold near the single-pair limit); the high variant is a conservative one in
# which showers are only reliably clustered above ~150 MeV. Neither is measured.
RECO_BAND = {
    "optimistic":  dict(plateau=0.95, e50=0.030, w=0.010, ethr=0.020),
    "default":     dict(plateau=RECO_PLATEAU, e50=RECO_E50, w=RECO_W, ethr=RECO_ETHR),
    "conservative":dict(plateau=0.70, e50=0.150, w=0.040, ethr=0.060),
}


def reco_turnon(E, plateau=None, e50=None, w=None, ethr=None):
    """Generic-LArTPC EM-shower reconstruction efficiency vs shower energy.

    Smooth threshold turn-on to a contained-shower plateau. Medium-driven (the
    same LAr and wire readout for SBND/MicroBooNE/ICARUS), NOT an SBND or ICARUS
    selection efficiency. Pass explicit parameters, or set the LAR_RECO_*
    environment variables, to vary it; see RECO_BAND for the quoted range.
    """
    E = np.asarray(E, float)
    plateau = RECO_PLATEAU if plateau is None else plateau
    e50     = RECO_E50     if e50     is None else e50
    w       = RECO_W       if w       is None else w
    ethr    = RECO_ETHR    if ethr    is None else ethr
    val = plateau / (1.0 + np.exp(-(E - e50) / w))
    return np.where(E >= ethr, val, 0.0)


def reco_turnon_band(E):
    """(optimistic, default, conservative) turn-on curves at the same energies.

    Use to propagate the LArTPC efficiency systematic: the ratio of the rates
    obtained with the three curves is the band that belongs on any SBN number.
    """
    return tuple(reco_turnon(E, **{k: v for k, v in p.items()})
                 for p in (RECO_BAND["optimistic"], RECO_BAND["default"],
                           RECO_BAND["conservative"]))


def shower_depth(E):
    """Longitudinal shower maximum t_max = X0 ln(E/Ec) [cm], floored at one X0.

    Diagnostic for whether CONT_MARGIN is adequate: 16 cm at 100 MeV, 26 cm at
    200 MeV, 48 cm at 1 GeV against the 25 cm default inset.
    """
    E = np.asarray(E, float)
    return X0_LAR * np.maximum(np.log(np.maximum(E, EC_LAR) / EC_LAR), 1.0)


def ray_box_enter_exit(v, d, center, half):
    """Enter/exit ray parameters (t) for an axis-aligned box; hit mask."""
    lo = center - half; hi = center + half
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d; t1 = (lo - v) * inv; t2 = (hi - v) * inv
    tenter = np.nanmax(np.minimum(t1, t2), axis=1)
    texit = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = (tenter < texit) & (texit > 0)
    return tenter, texit, hit

def ray_sphere_chord(v, d, center, R):
    """Forward chord length through a sphere (radius R at center) for rays (v,d)."""
    oc = v - center
    b = np.sum(oc * d, axis=1)
    c = np.sum(oc * oc, axis=1) - R * R
    disc = b * b - c
    hit = disc > 0.0
    sq = np.sqrt(np.maximum(disc, 0.0))
    tenter = np.clip(-b - sq, 0.0, None); texit = -b + sq
    return np.where(hit & (texit > 0.0), texit - tenter, 0.0)

# MiniBooNE anchor geometry/target (for the same-engine SBND/MiniBooNE ratio).
# Carbon (C12) in mineral oil; n_C=3.63e22/cm^3 (validated vs truth 3.7e22; the
# 2 H per C are Z=1 -> negligible for coherent Primakoff).  Detector center in BNB
# coords and R_OIL / MINIBOONE_POT are read from the loaded MiniBooNE script.
N_C = 3.63e22                              # carbon nuclei / cm^3 in oil

def _upscatter_angles(ups):
    """The module that defines `ups`, if it provides the deflection sampler.

    VectorPortal.py is loaded through siren's load_module machinery under a name
    AnalyticRate cannot import directly, so it is reached through the object.
    Returns None on an older VectorPortal, leaving the chain un-rotated.
    """
    import sys as _sys
    m = _sys.modules.get(type(ups).__module__)
    return m if (m is not None and hasattr(m, "sample_upscatter_cos")) else None


def analytic_sp_mb(SMB, name, n_dec=200, seed=7, eff_mode="mb", return_cos=False, meson_fn=None):
    """MiniBooNE single-photon analog of analytic_sp (sphere geometry, carbon,
    MINIBOONE_POT, MiniBooNE selection eff).  Same production/scatter physics as
    SBND so coupling/production/flux cancel in the SBND/MiniBooNE ratio.
    Returns (E_vis[GeV], weight[ev]); with return_cos, also the mediator-direction
    cos(theta) wrt beam (smear by the Primakoff angle downstream for the photon)."""
    pdg, m_M, m_l, lpdg, nupdg, gsm = SMB.CHANNELS[name]
    if (m_M - m_l) <= SMB.M_PHI:
        return (np.array([]),) * (3 if return_cos else 2)
    ch = SMB.build_onshell_models(pdg, m_M, m_l, lpdg, nupdg)
    md = ch["meson_decay"]._decay; dp = ch["models"]["primakoff"]._dp
    m_phi = md.m_phi; br = ch["meson_decay"]._total_width / gsm
    E, pmag, dirK, v, w = (_mesons if meson_fn is None else meson_fn)(SMB, pdg); nK = len(E)
    DETc = np.asarray(SMB._BNB.DET_CENTER, float); R = SMB.R_OIL; POT = SMB.MINIBOONE_POT
    Emax = (m_M**2 + m_phi**2 - m_l**2) / (2 * m_M)
    Eg = np.linspace(m_phi + 1e-5, Emax - 1e-5, 400)
    dN = np.array([max(md.differential_decay_rate([e])[0], 0.0) for e in Eg])
    dN = np.where(np.isfinite(dN) & (dN > 0), dN, 0.0); cdf = np.cumsum(dN); cdf /= cdf[-1]
    Et = np.concatenate([np.linspace(0.001, 0.3, 120), np.linspace(0.31, 9, 160)])
    st = np.array([dp.total_xsec(float(e)) for e in Et])
    xc, yc = basis(dirK); prefm = w * POT * br
    rng = np.random.default_rng(seed); Eh, Wh, Ch = [], [], []
    _srng = np.random.default_rng(seed + 5000)   # detector resolution only
    for _ in range(n_dec):
        u = rng.random(nK); Es = np.interp(u, cdf, Eg); ps = np.sqrt(np.maximum(Es**2 - m_phi**2, 0))
        c = rng.uniform(-1, 1, nK); az = rng.uniform(0, 2 * math.pi, nK)
        El, dph = boost(E, pmag, dirK, xc, yc, Es, ps, c, az)
        chord = ray_sphere_chord(v, dph, DETc, R) * 100.0
        eff = np.ones_like(El) if eff_mode == "raw" else eff_vec(El)   # 'mb' = MiniBooNE sel.
        wd = prefm * np.interp(El, Et, st) * N_C * chord * eff / n_dec
        m = wd > 0
        # Efficiency is applied at TRUE energy (the released curve is vs generated
        # gamma/electron energy); the detector resolution is folded in AFTER, which
        # is the correct forward-fold order R * eps. The private rng leaves the
        # weight stream bit-identical to the unsmeared chain.
        E_out, c_out = mb_smear(El[m], dph[m, 2], _srng, kind="photon")
        Eh.append(E_out); Wh.append(wd[m]); Ch.append(c_out)
    if return_cos:
        return np.concatenate(Eh), np.concatenate(Wh), np.concatenate(Ch)
    return np.concatenate(Eh), np.concatenate(Wh)

def analytic_vec_mb(SMB, name, n_dec=200, seed=7, eff_mode="mb", return_cos=False, meson_fn=None):
    """MiniBooNE analog of analytic_vec (sphere geometry, carbon, MINIBOONE_POT).
    Full vector cascade meson -> l nu V1 ; V1 -> chi chi ; chi N -> chi' N
    (upscatter) ; chi' -> chi V1_sig ; V1_sig -> e+e- ; E_vis = E_{V1_sig}.

    EFFICIENCY CHOICE ('mb'): the MiniBooNE Cherenkov detector cannot separate a
    boosted/collimated e+e- pair from a single electron-like ring, so the vector
    e+e- signal populates the SAME electron-like sub-GeV excess as the scalar/
    pseudo single photon.  Following Dutta & Kim (2110.11944) -- who treat the pair
    as single-ring-like with a <10 deg opening acceptance and apply MiniBooNE's
    energy-dependent electron-like (nu_e) efficiency (Patterson 2009; Wang 2015) --
    we weight by the ELECTRON-LIKE efficiency eff_elike (~0.20), NOT the single-
    photon curve eff_vec used by analytic_sp_mb for the genuine single photon.
    Returns (E_vis[GeV], weight[ev])."""
    pdg, m_M, m_l, lpdg, nupdg, gsm = SMB.CHANNELS[name]
    if (m_M - m_l) <= SMB.M_V1:
        return (np.array([]),) * (3 if return_cos else 2)
    ch = SMB.build_onshell_models(pdg, m_M, m_l, lpdg, nupdg)
    md = ch["meson_decay"]._decay; ups = ch["models"]["upscatter"]._ups
    m_V1 = SMB.M_V1; m_chi = SMB.M_CHI; m_cp = SMB.M_CHI_PRIME
    br = ch["meson_decay"]._total_width * SMB.CALIB_VECTOR / gsm
    E, pmag, dirK, v, w = (_mesons if meson_fn is None else meson_fn)(SMB, pdg); nK = len(E)
    DETc = np.asarray(SMB._BNB.DET_CENTER, float); R = SMB.R_OIL; POT = SMB.MINIBOONE_POT
    Emax = (m_M**2 + m_V1**2 - m_l**2) / (2 * m_M)
    Eg = np.linspace(m_V1 + 1e-5, Emax - 1e-5, 400)
    dN = np.array([max(md.differential_decay_rate([e])[0], 0.0) for e in Eg])
    dN = np.where(np.isfinite(dN) & (dN > 0), dN, 0.0); cdf = np.cumsum(dN); cdf /= cdf[-1]
    Et = np.linspace(ups.Ethreshold, 9.0, 300); st = np.array([ups.total_xsec(float(e)) for e in Et])
    Echi_s = m_V1 / 2.0; pchi_s = math.sqrt(max(Echi_s**2 - m_chi**2, 0))
    E_Vs = (m_cp**2 + m_V1**2 - m_chi**2) / (2 * m_cp); p_Vs = math.sqrt(max(E_Vs**2 - m_V1**2, 0))
    xcK, ycK = basis(dirK); prefm = w * POT * br
    rng = np.random.default_rng(seed); Eh, Wh, Ch = [], [], []
    _arng = np.random.default_rng(seed + 1000)   # angles only; see dcp below
    _prng = np.random.default_rng(seed + 2000)   # e+e- pair decay; see sep below
    _srng = np.random.default_rng(seed + 5000)   # detector resolution only
    for _ in range(n_dec):
        u = rng.random(nK); EsV = np.interp(u, cdf, Eg); psV = np.sqrt(np.maximum(EsV**2 - m_V1**2, 0))
        cV = rng.uniform(-1, 1, nK); azV = rng.uniform(0, 2 * math.pi, nK)
        EV1, dV1 = boost(E, pmag, dirK, xcK, ycK, EsV, psV, cV, azV)
        xcV, ycV = basis(dV1); pV1 = np.sqrt(np.maximum(EV1**2 - m_V1**2, 0))
        cc = rng.uniform(-1, 1, nK); azc = rng.uniform(0, 2 * math.pi, nK)
        for sgn in (1.0, -1.0):
            Ech, dch = boost(EV1, pV1, dV1, xcV, ycV, Echi_s, pchi_s, sgn * cc, azc)
            chord = ray_sphere_chord(v, dch, DETc, R) * 100.0
            sig = np.where(Ech >= ups.Ethreshold, np.interp(Ech, Et, st, left=0, right=st[-1]), 0.0)
            # true e+e- system direction via the chi'->chi V1_sig decay (E_vis
            # bit-identical to gp*(E_Vs+bp*p_Vs*cstar); see analytic_vec).
            E_cp = np.maximum(Ech, m_cp); p_cp = np.sqrt(np.maximum(E_cp**2 - m_cp**2, 0.0))
            cstar = rng.uniform(-1, 1, nK); azstar = rng.uniform(0, 2 * math.pi, nK)
            # The chi' leaves the upscatter DEFLECTED from the incoming chi, by an
            # angle drawn from dsigma/dQ2 (median 21-34 deg at E_chi = 0.15-0.25
            # GeV). Propagating it along dch instead collapses the whole e+e-
            # angular distribution onto the beam axis. The draw uses a PRIVATE rng
            # placed after cstar/azstar, so weights and E_vis stay bit-identical to
            # the un-rotated chain -- E_vis depends only on E_cp and cstar, never
            # on the direction.
            dcp = dch
            _VP = _upscatter_angles(ups) if return_cos else None
            if _VP is not None:
                dcp = _VP.rotate_by(dch, _VP.sample_upscatter_cos(ups, Ech, _arng), _arng)
            xcp, ycp = basis(dcp)
            E_vis, dVis = boost(E_cp, p_cp, dcp, xcp, ycp, E_Vs, p_Vs, cstar, azstar)
            eff = np.ones_like(E_vis) if eff_mode == "raw" else eff_elike(E_vis)  # 'mb' = MiniBooNE nu_e (e+e-)
            # Simulate V1_sig -> e+e- and APPLY Dutta-Kim's <10 deg pair-separation
            # requirement, instead of assuming it is always satisfied. The observed
            # direction is the energy-weighted pair direction (the merged ring), not
            # the V1 direction. Private rng so the E_vis stream is untouched.
            sep, dReco = pair_separation(E_vis, dVis, m_V1, _prng)
            pair_ok = np.ones_like(E_vis) if eff_mode == "raw" else (
                sep <= PAIR_SEP_MAX_DEG).astype(float)
            wd = prefm * sig * N_C * chord * eff * pair_ok / n_dec
            m = wd > 0
            # the pair reconstructs as ONE electron-like ring -> nu_e CCQE resolution
            E_out, c_out = mb_smear(E_vis[m], dReco[m, 2], _srng, kind="elike")
            Eh.append(E_out); Wh.append(wd[m]); Ch.append(c_out)
    if return_cos:
        return np.concatenate(Eh), np.concatenate(Wh), np.concatenate(Ch)
    return np.concatenate(Eh), np.concatenate(Wh)


def _half(S):
    return np.array([S._TPC_BOX_X, S._TPC_BOX_Y, S._TPC_BOX_Z]) / 2.0

def basis(dirv):
    arb = np.tile(np.array([0., 1., 0.]), (len(dirv), 1))
    arb[np.abs(dirv[:, 1]) > 0.9] = np.array([1., 0., 0.])
    xc = np.cross(dirv, arb); xc /= np.linalg.norm(xc, axis=1)[:, None]
    return xc, np.cross(dirv, xc)

def boost(E_par, p_par, dirp, xc, yc, Estar, pstar, c, az):
    g = E_par / np.sqrt(np.maximum(E_par**2 - p_par**2, 1e-18)); b = p_par / E_par
    s = np.sqrt(np.maximum(1 - c**2, 0))
    El = g * (Estar + b * pstar * c); pll = g * (pstar * c + b * Estar); ptt = pstar * s
    plab = pll[:, None] * dirp + (ptt * np.cos(az))[:, None] * xc + (ptt * np.sin(az))[:, None] * yc
    return El, plab / np.linalg.norm(plab, axis=1)[:, None]

def ray_box_chord(v, d, center, half):
    lo = center - half; hi = center + half
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d; t1 = (lo - v) * inv; t2 = (hi - v) * inv
    tenter = np.nanmax(np.minimum(t1, t2), axis=1)
    texit = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = (tenter < texit) & (texit > 0)
    return np.where(hit, texit - np.clip(tenter, 0.0, None), 0.0)

def _mesons(S, pdg):
    d = S._BNB.generate_bnb_sample(n_per_species=50000, seed=42)
    isp = d["ptype"] == pdg
    p = np.stack([d["px"][isp], d["py"][isp], d["pz"][isp]], axis=1)
    v = np.stack([d["vx"][isp], d["vy"][isp], d["vz"][isp]], axis=1) / 100.0
    E = d["E"][isp]; w = d["nimpwt"][isp]; pmag = np.linalg.norm(p, axis=1)
    return E, pmag, p / pmag[:, None], v, w


# --- real-flux (dk2nu) meson source, for the ICARUS/high-stat BNB path --------
# Same (E,pmag,dir,v,w) contract as _mesons, but the parents come from a REAL
# dk2nu file (e.g. nubeam12M.dk2nu.root) instead of the synthetic BNBFlux.  The
# per-meson weight uses the standard dk2nu convention  w = nimpwt / pot_total  so
# that  sum(w) = mesons-of-species per POT  (matches the engine's  prefm=w*POT).
# The file is read ONCE and cached; each species is sub-sampled to n_max parents
# (with an unbiased  M/n  weight rescale) so the n_dec loop stays fast.
_DK2NU_CACHE = {}
def _mesons_dk2nu(S, pdg, n_max=120000, seed=42):
    path = S.DK2NU_FILE                                 # read once, cache, reuse
    if path not in _DK2NU_CACHE:
        _DK2NU_CACHE[path] = S._DK.read_dk2nu(path)     # _DK = DuttaKim_Dk2nuReader
    d = _DK2NU_CACHE[path]; pot_tot = float(d["pot"])
    isp = d["ptype"] == pdg
    E = d["E"][isp]; px = d["px"][isp]; py = d["py"][isp]; pz = d["pz"][isp]
    vx = d["vx"][isp]; vy = d["vy"][isp]; vz = d["vz"][isp]; nimp = d["nimpwt"][isp]
    M = len(E); w = nimp / pot_tot                      # mesons/POT per parent
    if M > n_max:                                       # unbiased sub-sample
        idx = np.random.default_rng(seed).choice(M, n_max, replace=False)
        E, px, py, pz, vx, vy, vz = (a[idx] for a in (E, px, py, pz, vx, vy, vz))
        w = w[idx] * (M / n_max)
    p = np.stack([px, py, pz], axis=1); pmag = np.linalg.norm(p, axis=1)
    v = np.stack([vx, vy, vz], axis=1) / 100.0
    ok = (pmag > 0) & np.isfinite(E)                    # drop pathological p=0 parents
    return E[ok], pmag[ok], p[ok] / pmag[ok, None], v[ok], w[ok]


def analytic_sp(S, name, n_dec=400, seed=7, return_cos=False, eff_mode="mb",
                det=None, pot=None, meson_fn=None):
    """Scalar / pseudoscalar single-photon. Returns (E_vis[GeV], weight[ev]),
    or (E_vis, weight, cos_theta_beam) of the outgoing photon if return_cos.
    eff_mode in {'raw','mb','lartpc'} -- see the module efficiency section.
    det/pot/meson_fn default to SBND (DET, S.SBND_POT, synthetic BNBFlux); pass
    the ICARUS box center, ICARUS_POT and _mesons_dk2nu for the ICARUS path."""
    pdg, m_M, m_l, lpdg, nupdg, gsm = S.CHANNELS[name]
    if (m_M - m_l) <= S.M_PHI:
        return (np.array([]),) * (3 if return_cos else 2)
    DETc = DET if det is None else np.asarray(det, float)
    mf = _mesons if meson_fn is None else meson_fn
    ch = S.build_onshell_models(pdg, m_M, m_l, lpdg, nupdg)
    md = ch["meson_decay"]._decay; dp = ch["models"]["primakoff"]._dp
    m_phi = md.m_phi; br = ch["meson_decay"]._total_width / gsm
    E, pmag, dirK, v, w = mf(S, pdg); nK = len(E); HALF = _half(S)
    POT = S.SBND_POT if pot is None else pot
    HALF_FID = HALF - CONT_MARGIN                       # fiducial (inset) box half-extents
    Emax = (m_M**2 + m_phi**2 - m_l**2) / (2 * m_M)
    Eg = np.linspace(m_phi + 1e-5, Emax - 1e-5, 400)
    dN = np.array([max(md.differential_decay_rate([e])[0], 0.0) for e in Eg])
    dN = np.where(np.isfinite(dN) & (dN > 0), dN, 0.0); cdf = np.cumsum(dN); cdf /= cdf[-1]
    Et = np.concatenate([np.linspace(0.001, 0.3, 120), np.linspace(0.31, 9, 160)])
    st = np.array([dp.total_xsec(float(e)) for e in Et])
    xc, yc = basis(dirK); gK = E / m_M; bK = pmag / E; prefm = w * POT * br
    rng = np.random.default_rng(seed); Eh, Wh, Ch = [], [], []
    for _ in range(n_dec):
        u = rng.random(nK); Es = np.interp(u, cdf, Eg); ps = np.sqrt(np.maximum(Es**2 - m_phi**2, 0))
        c = rng.uniform(-1, 1, nK); az = rng.uniform(0, 2 * math.pi, nK)
        El, dph = boost(E, pmag, dirK, xc, yc, Es, ps, c, az)
        tent, texit, hitb = ray_box_enter_exit(v, dph, DETc, HALF)
        chord_m = np.where(hitb, texit - np.clip(tent, 0.0, None), 0.0)
        chord = chord_m * 100.0
        if eff_mode == "lartpc":
            # scatter vertex uniform along the active chord (thin target); the
            # photon (~collinear with phi) then ray-traces through the fiducial
            # box -- convert within its fiducial path length, times reco turn-on.
            us = rng.random(nK)
            Ps = v + (np.clip(tent, 0.0, None) + us * chord_m)[:, None] * dph
            Lfid = ray_box_chord(Ps, dph, DETc, HALF_FID) * 100.0   # cm inside fiducial
            eff = (1.0 - np.exp(-Lfid / LAMBDA_CONV)) * reco_turnon(El)
        elif eff_mode == "raw":
            eff = 1.0
        else:  # "mb" placeholder
            eff = eff_vec(El)
        wd = prefm * np.interp(El, Et, st) * N_AR * chord * eff / n_dec
        m = wd > 0; Eh.append(El[m]); Wh.append(wd[m]); Ch.append(dph[m, 2])
    if return_cos:
        return np.concatenate(Eh), np.concatenate(Wh), np.concatenate(Ch)
    return np.concatenate(Eh), np.concatenate(Wh)


def analytic_vec(S, name, n_dec=400, seed=7, return_cos=False, eff_mode="mb",
                 det=None, pot=None, meson_fn=None):
    """Vector double-mediator e+e- via the full cascade. Returns (E_vis[GeV], weight),
    or (E_vis, weight, cos_theta_beam) of the upscattered visible system if return_cos.
    eff_mode in {'raw','mb','lartpc'}. For the e+e- final state 'lartpc' uses
    containment x reco (no photon-conversion term -- e+e- are charged/prompt).

    NOTE: Dutta-Kim's "<10 deg angular separation for e+e- pairs", which
    analytic_vec_mb applies, is DELIBERATELY NOT applied here. That cut exists
    because MiniBooNE's Cherenkov ring imaging only accepts the pair when the two
    rings merge into one electron-like ring. A LArTPC resolves the two tracks and
    separates 1 vs 2 MIP by dE/dx, so a wide pair is signal there, not a veto.
    Imposing it on SBND/ICARUS would throw away real events (it is a hard cut
    below E_V1 = m_V1/tan(5 deg) ~ 194 MeV).
    det/pot/meson_fn default to SBND; pass ICARUS box center, ICARUS_POT and
    _mesons_dk2nu for the ICARUS path."""
    pdg, m_M, m_l, lpdg, nupdg, gsm = S.CHANNELS[name]
    if (m_M - m_l) <= S.M_V1:
        return (np.array([]),) * (3 if return_cos else 2)
    DETc = DET if det is None else np.asarray(det, float)
    mf = _mesons if meson_fn is None else meson_fn
    ch = S.build_onshell_models(pdg, m_M, m_l, lpdg, nupdg)
    md = ch["meson_decay"]._decay; ups = ch["models"]["upscatter"]._ups
    m_V1 = S.M_V1; m_chi = S.M_CHI; m_cp = S.M_CHI_PRIME
    br = ch["meson_decay"]._total_width * S.CALIB_VECTOR / gsm
    E, pmag, dirK, v, w = mf(S, pdg); nK = len(E); HALF = _half(S)
    POT = S.SBND_POT if pot is None else pot
    HALF_FID = HALF - CONT_MARGIN
    Emax = (m_M**2 + m_V1**2 - m_l**2) / (2 * m_M)
    Eg = np.linspace(m_V1 + 1e-5, Emax - 1e-5, 400)
    dN = np.array([max(md.differential_decay_rate([e])[0], 0.0) for e in Eg])
    dN = np.where(np.isfinite(dN) & (dN > 0), dN, 0.0); cdf = np.cumsum(dN); cdf /= cdf[-1]
    Et = np.linspace(ups.Ethreshold, 9.0, 300); st = np.array([ups.total_xsec(float(e)) for e in Et])
    Echi_s = m_V1 / 2.0; pchi_s = math.sqrt(max(Echi_s**2 - m_chi**2, 0))
    E_Vs = (m_cp**2 + m_V1**2 - m_chi**2) / (2 * m_cp); p_Vs = math.sqrt(max(E_Vs**2 - m_V1**2, 0))
    xcK, ycK = basis(dirK); prefm = w * POT * br
    rng = np.random.default_rng(seed); Eh, Wh, Ch = [], [], []
    _arng = np.random.default_rng(seed + 1000)   # angles only; see dcp below
    for _ in range(n_dec):
        u = rng.random(nK); EsV = np.interp(u, cdf, Eg); psV = np.sqrt(np.maximum(EsV**2 - m_V1**2, 0))
        cV = rng.uniform(-1, 1, nK); azV = rng.uniform(0, 2 * math.pi, nK)
        EV1, dV1 = boost(E, pmag, dirK, xcK, ycK, EsV, psV, cV, azV)
        xcV, ycV = basis(dV1); pV1 = np.sqrt(np.maximum(EV1**2 - m_V1**2, 0))
        cc = rng.uniform(-1, 1, nK); azc = rng.uniform(0, 2 * math.pi, nK)
        for sgn in (1.0, -1.0):
            Ech, dch = boost(EV1, pV1, dV1, xcV, ycV, Echi_s, pchi_s, sgn * cc, azc)
            tent, texit, hitb = ray_box_enter_exit(v, dch, DETc, HALF)
            chord_m = np.where(hitb, texit - np.clip(tent, 0.0, None), 0.0)
            chord = chord_m * 100.0
            sig = np.where(Ech >= ups.Ethreshold, np.interp(Ech, Et, st, left=0, right=st[-1]), 0.0)
            # chi' inherits the incoming-chi ENERGY (nuclear recoil is a sub-MeV
            # correction) but NOT its direction: it leaves the upscatter deflected
            # by an angle drawn from dsigma/dQ2. The old comment here called that
            # deflection "sub-dominant to the decay smearing" -- measured 2026-08-30,
            # it is the LARGER of the two (median 21 deg in the nucleon limit against
            # ~8 deg for the chi'->chi V1 decay opening), and neglecting it is what
            # collapsed the MiniBooNE angular distribution onto the beam axis.
            # Its 2-body decay chi'->chi V1_sig is isotropic in the chi' rest frame;
            # boosting V1_sig to the lab gives both E_vis and the visible e+e-
            # direction. E_vis is unchanged by the rotation -- it depends only on
            # E_cp and cstar -- so only the direction moves, and the private rng
            # placed after cstar/azstar keeps the E_vis stream bit-identical.
            E_cp = np.maximum(Ech, m_cp); p_cp = np.sqrt(np.maximum(E_cp**2 - m_cp**2, 0.0))
            cstar = rng.uniform(-1, 1, nK); azstar = rng.uniform(0, 2 * math.pi, nK)
            dcp = dch
            _VP = _upscatter_angles(ups) if return_cos else None
            if _VP is not None:
                dcp = _VP.rotate_by(dch, _VP.sample_upscatter_cos(ups, Ech, _arng), _arng)
            xcp, ycp = basis(dcp)
            E_vis, dVis = boost(E_cp, p_cp, dcp, xcp, ycp, E_Vs, p_Vs, cstar, azstar)
            if eff_mode == "lartpc":
                # e+e- prompt & charged -> no conversion term; require the
                # upscatter vertex in the fiducial box, times reco turn-on.
                us = rng.random(nK)
                Ps = v + (np.clip(tent, 0.0, None) + us * chord_m)[:, None] * dch
                in_fid = np.all(np.abs(Ps - DETc) <= HALF_FID, axis=1)
                eff = in_fid.astype(float) * reco_turnon(E_vis)
            elif eff_mode == "raw":
                eff = 1.0
            else:  # "mb" placeholder
                eff = eff_vec(E_vis)
            wd = prefm * sig * N_AR * chord * eff / n_dec
            m = wd > 0; Eh.append(E_vis[m]); Wh.append(wd[m]); Ch.append(dVis[m, 2])
    if return_cos:
        return np.concatenate(Eh), np.concatenate(Wh), np.concatenate(Ch)
    return np.concatenate(Eh), np.concatenate(Wh)


def _primakoff_angles(dp):
    """The module that defines `dp`, if it provides the photon-angle smearing.

    Same reach-through-the-object trick as _upscatter_angles: DarkPrimakoff.py is
    loaded by siren's load_module machinery under a name AnalyticRate cannot
    import directly. Returns None on an older DarkPrimakoff, in which case the
    mediator direction is reported unsmeared (and flagged by the caller).
    """
    import sys as _sys
    m = _sys.modules.get(type(dp).__module__)
    return m if (m is not None and hasattr(m, "smear_photon_beam")) else None


def channel_list(S, mode="all"):
    """Channel names for a portal config under a given coupling benchmark.

    'all'  -- every channel in S.CHANNELS (K_e, K_mu, pi_e, pi_mu).
    'muon' -- muon channels only. This is the Dutta-Kim benchmark for the
              SCALAR and PSEUDOSCALAR portals: they set g_e = 0, so K_e / pi_e
              produce nothing and including them inflates the rate. fig2_costheta
              and the MiniBooNE fits have always selected on 'mu' in the name;
              report_detector used to loop over S.CHANNELS unconditionally, which
              is why its scalar/pseudo totals did not match the fits' own. The
              VECTOR benchmark keeps all four channels (it couples through the
              V1, not through a charged lepton Yukawa).
    """
    if mode in (None, "all"):
        return list(S.CHANNELS)
    if mode == "muon":
        return [c for c in S.CHANNELS if "mu" in c]
    raise ValueError("channels must be 'all' or 'muon'; got %r" % (mode,))


def report_detector(S, label, detector, vector=False, n_dec=400, eff_mode=None,
                    meson_fn=None, return_cos=False, channels=None, seed=7):
    """Authoritative analytic rate for ANY of the three detectors.

    report() above only ever handled SBND: it calls analytic_sp/analytic_vec,
    whose defaults are the SBND box, S.SBND_POT and the synthetic BNB flux. That
    left MiniBooNE and ICARUS with no analytic path at all, so their scripts
    could only run the directed sampler -- which over-estimates 60-400x. That is
    why their plots showed 1e4-1e7 events where the physical answer is ~5e2.

    detector:
      "miniboone" -> sphere/carbon geometry, MINIBOONE_POT, analytic_*_mb
      "sbnd"      -> box/argon, SBND_POT (the historical report() behaviour)
      "icarus"    -> box/argon, ICARUS_POT, summed over the TWO cryostat
                     centres in S.ICARUS_MODULE_CENTERS_BNB

    eff_mode defaults per detector: "mb" for MiniBooNE (its own Cherenkov
    selection curve) and "lartpc" for SBND/ICARUS (EM-shower efficiency), rather
    than silently applying the MiniBooNE curve to liquid argon.

    return_cos (added 2026-08-30) returns {channel: (E_vis, weight, cos_theta)}
    with cos_theta the direction of the OBSERVED particle wrt the beam, at EVERY
    detector -- previously only the MiniBooNE analytic_*_mb entry points could
    produce an angle at all, so SBND and ICARUS had no cos(theta) prediction and
    fig2_costheta.py had to smear the mediator direction itself, outside the
    engine. The two corrections that made the MiniBooNE angle physical are both
    applied here for SBND/ICARUS as well:

      scalar/pseudo : analytic_sp* returns the MEDIATOR direction, which is NOT
                      what the detector sees. It is rotated by the sampled
                      Dark-Primakoff opening angle (t drawn from dsigma/dt) to
                      give the outgoing PHOTON -- DarkPrimakoff.smear_photon_beam,
                      per channel because each channel carries its own dp.
      vector        : the chi' deflection at the upscatter (drawn from
                      dsigma/dQ2) is already applied inside analytic_vec* when
                      return_cos is set, and the reported direction is the
                      visible e+e- system. Without it the whole angular
                      distribution collapses onto the beam axis.

    channels: 'all' or 'muon' -- see channel_list(). Defaults to 'all' for the
    vector and 'muon' for scalar/pseudo, matching the fits' own benchmark
    (g_e = 0) instead of silently summing channels the benchmark switches off.
    """
    det = detector.lower()
    if eff_mode is None:
        eff_mode = "mb" if det == "miniboone" else "lartpc"
    if channels is None:
        channels = "all" if vector else "muon"
    names = channel_list(S, channels)

    # Use the REAL dk2nu flux, not the synthetic BNBFlux sample. analytic_*'s
    # meson_fn=None falls back to _mesons (synthetic), and that is a 13x
    # difference in absolute rate at MiniBooNE -- the synthetic sample is a
    # convenience for shape work, not a normalisation. Every fit in this
    # directory (scan_brute_grid, mcmc_fit) passes _mesons_dk2nu explicitly, so
    # anything meant to be comparable with them must do the same.
    if meson_fn is None:
        meson_fn = _mesons_dk2nu

    kw = dict(n_dec=n_dec, eff_mode=eff_mode, meson_fn=meson_fn,
              return_cos=return_cos, seed=seed)
    if det == "miniboone":
        fn = analytic_vec_mb if vector else analytic_sp_mb
        pot = S.MINIBOONE_POT
        call = lambda nm: fn(S, nm, **kw)
    elif det == "sbnd":
        fn = analytic_vec if vector else analytic_sp
        pot = S.SBND_POT
        call = lambda nm: fn(S, nm, **kw)
    elif det == "icarus":
        fn = analytic_vec if vector else analytic_sp
        pot = S.ICARUS_POT
        centres = S.ICARUS_MODULE_CENTERS_BNB          # both cryostats

        def call(nm):
            # The two cryostats are separate active volumes at the same z; a ray
            # crossing one does not cross the other, so their yields ADD. Each is
            # given its own seed so the two are independent samples rather than
            # the same decay stream traced twice.
            parts = None
            for i, c in enumerate(centres):
                out = fn(S, nm, det=np.asarray(c, float), pot=pot,
                         **dict(kw, seed=seed + 100 * i))
                parts = [[a] for a in out] if parts is None else \
                        [acc + [a] for acc, a in zip(parts, out)]
            return tuple(np.concatenate(a) for a in parts)
    else:
        raise ValueError("detector must be miniboone, sbnd or icarus; got %r" % detector)

    print("\n" + "=" * 66)
    print("  AUTHORITATIVE ANALYTIC RATE  --  %s  (POT=%.3e, eff=%s, chans=%s)"
          % (label, pot, eff_mode, ",".join(names)))
    print("  (validated sigma*N*chord; the SIREN directed sampler OVER-estimates)")
    print("=" * 66)
    rng = np.random.default_rng(seed + 31337)          # photon smearing only
    res = {}; grand = 0.0
    for nm in names:
        out = call(nm)
        if return_cos:
            E, w, c = out
            if not vector and E.size:
                # mediator direction -> photon direction, per channel (own dp)
                pdg, m_M, m_l, lp, nu, _g = S.CHANNELS[nm]
                dp = S.build_onshell_models(pdg, m_M, m_l, lp, nu)["models"]["primakoff"]._dp
                DP = _primakoff_angles(dp)
                if DP is None:
                    print("  WARNING: DarkPrimakoff has no smear_photon_beam; "
                          "reporting the UNSMEARED mediator direction for %s" % nm)
                else:
                    c = DP.smear_photon_beam(c, E, dp, rng)
            res[nm] = (E, w, c)
        else:
            E, w = out
            res[nm] = (E, w)
        grand += w.sum()
        ev = (E * w).sum() / w.sum() if w.sum() > 0 else 0.0
        print("  %-7s : %.4e events   <E_vis>=%.0f MeV" % (nm, w.sum(), ev * 1e3))
    print("  " + "-" * 50)
    print("  %-7s : %.4e events" % ("TOTAL", grand))
    print("=" * 66)
    return res


def report(S, label, vector=False, n_dec=400, eff_mode="mb"):
    """Compute & print the authoritative analytic rate for all channels of S.
    Returns {channel: (E_vis[GeV], weight)}.  eff_mode in {'raw','mb','lartpc'}."""
    fn = analytic_vec if vector else analytic_sp
    print("\n" + "=" * 66)
    print("  AUTHORITATIVE ANALYTIC RATE  --  %s  (POT=%.3e, eff=%s)" % (label, S.SBND_POT, eff_mode))
    print("  (validated sigma*N*chord; the SIREN directed sampler OVER-estimates)")
    print("=" * 66)
    res = {}; grand = 0.0
    for nm in S.CHANNELS:
        E, w = fn(S, nm, n_dec=n_dec, eff_mode=eff_mode)
        res[nm] = (E, w); grand += w.sum()
        ev = (E * w).sum() / w.sum() if w.sum() > 0 else 0.0
        print("  %-7s : %.4e events   <E_vis>=%.0f MeV" % (nm, w.sum(), ev * 1e3))
    print("  " + "-" * 50)
    print("  %-7s : %.4e events" % ("TOTAL", grand))
    print("=" * 66)
    return res
