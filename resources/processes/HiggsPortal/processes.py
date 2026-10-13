"""
Higgs portal scalar: kaon production and visible decays.

Implements the minimal Higgs portal model of Batell, Berger and Ismail,
"Probing the Higgs Portal at the Fermilab Short-Baseline Neutrino
Experiments", Phys. Rev. D 100, 115039 (2019) [arXiv:1909.11670]. A
singlet scalar S of mass m_S mixes with the Higgs through an angle theta
and inherits the Higgs couplings scaled by sin(theta),

    L  >  sin(theta) S (2 m_W^2/v W+W- + m_Z^2/v ZZ - sum_f m_f/v fbar f).

Provides

    KaonToPiScalarDecay     K+- -> pi+- S,  K0_L -> pi0 S        (Eq. 5)
    KaonStandardModelDecay  the kaon's Standard Model width (a spectator
                            channel that fixes the branching fraction)
    ScalarDecay             S -> e+e-, mu+mu-, pi+pi-, pi0pi0   (Eqs. 3, 4)

and the bookkeeping around them: the widths and branching ratios as plain
functions, the proper decay length, a HiggsPortalModel bundle that builds
every model for one (m_S, theta), and kaon_rows, which turns the
one-row-per-neutrino dk2nu record into one row per kaon decay. All models
are built on the siren.DecayModel authoring base; the module depends on
siren and numpy only.

Width semantics: every model's total_width() is the PARTIAL width of its
own final state, as the engine's decay-channel selection expects. List
KaonToPiScalarDecay together with KaonStandardModelDecay on the kaon
vertex and select the scalar channel with decay_channels: the engine then
applies BR(K -> pi S) once. List all open ScalarDecay channels on the S
vertex, so the flight length uses the full width, and select the visible
channel of interest the same way.

Approximations, following the paper unless noted:

  * Production keeps only the W-top penguin, with
    Gamma(K0_L -> pi0 S) = Gamma(K+- -> pi+- S). K0_S and every non-kaon
    source are neglected.
  * S -> gamma gamma is neglected.
  * The pion form factor G_pi(s) defaults to leading-order chiral
    perturbation theory, G_pi = (2/9) s + (11/9) m_pi^2. The paper uses a
    numerical dispersive form factor instead, which is larger above the
    two-pion threshold; pass form_factor= (a callable of s in GeV^2
    returning |G_pi| in GeV^2) to use one. The choice matters only for
    2 m_pi < m_S < m_K - m_pi, where it moves the pion branching fractions
    and the lifetime; below the two-pion threshold it has no effect.
"""

_SIREN_RESOURCE_MODULE_ONLY = True

import math

import numpy as np

import siren
from siren import particles
from siren.dataclasses import Particle

HBAR = 6.582119569e-25       # GeV s
HBARC = 1.973269804e-16      # GeV m
VEV = 246.22                 # GeV
M_TOP = 172.7                # GeV, as used in arXiv:1909.11670
VTD_VTS = 3.57e-4            # |V_td* V_ts|, the value reproducing BR = 1.9e-3 theta^2
M_E = 0.51099895e-3          # GeV
M_MU = 0.1056583755          # GeV
M_PI = 0.13957039            # GeV
M_PI0 = 0.1349768            # GeV
M_K = 0.493677               # GeV
M_K0 = 0.497611              # GeV
TAU_K = 1.2380e-8            # s
TAU_KL = 5.116e-8            # s

PDG_SCALAR = 5925            # SIREN-local code for the Higgs portal scalar

# Parent kaon -> (mass, lifetime, daughter pion pdg, daughter pion mass).
_KAONS = {
    321: (M_K, TAU_K, 211, M_PI),
    -321: (M_K, TAU_K, -211, M_PI),
    130: (M_K0, TAU_KL, 111, M_PI0),
}

# Scalar decay channel -> (daughter pdgs, daughter mass).
_CHANNELS = {
    "ee": ((11, -11), M_E),
    "mumu": ((13, -13), M_MU),
    "pipi": ((211, -211), M_PI),
    "pi0pi0": ((111, 111), M_PI0),
}
CHANNELS = tuple(_CHANNELS)

# dk2nu decay-mode codes (bsim::dkproc_t) that count each kaon decay once,
# with the branching fraction of the recorded mode: dividing the importance
# weight by it converts recorded neutrinos into kaon decays.
#   K+-:  5/8  K -> mu nu            (one neutrino per decay)
#   K0_L: 1-4  K0_L -> pi l nu       (the four charge/flavor states together)
KAON_COUNTING_MODES = {
    321: ((5,), 0.6356),
    -321: ((8,), 0.6356),
    130: ((1, 2, 3, 4), 0.4055 + 0.2704),
}


def kallen(a, b, c):
    """Kallen triangle function lambda(a, b, c)."""
    return a * a + b * b + c * c - 2.0 * (a * b + a * c + b * c)


def pion_form_factor_chpt(s):
    """Leading-order chiral |G_pi(s)| [GeV^2], s in GeV^2."""
    return 2.0 / 9.0 * s + 11.0 / 9.0 * M_PI ** 2


def tabulated_form_factor(s_nodes, g_nodes):
    """Form factor callable from a table of (s [GeV^2], |G_pi| [GeV^2])."""
    s_nodes = np.asarray(s_nodes, dtype=float)
    g_nodes = np.asarray(g_nodes, dtype=float)
    if (s_nodes.ndim != 1 or s_nodes.shape != g_nodes.shape or len(s_nodes) < 2
            or np.any(np.diff(s_nodes) <= 0)
            or not np.all(np.isfinite(g_nodes)) or np.any(g_nodes < 0)):
        raise ValueError(
            "tabulated_form_factor needs matching, strictly increasing s nodes "
            "and finite non-negative |G_pi| values")

    def form_factor(s):
        if s < s_nodes[0] or s > s_nodes[-1]:
            raise ValueError(
                "s = %g GeV^2 is outside the tabulated form factor range "
                "[%g, %g]" % (s, s_nodes[0], s_nodes[-1]))
        return float(np.interp(s, s_nodes, g_nodes))

    return form_factor


def _check_parameters(m_S, theta):
    m_S = float(m_S)
    theta = float(theta)
    if not math.isfinite(m_S) or m_S <= 0:
        raise ValueError("m_S must be a positive mass in GeV, got %r" % m_S)
    if not math.isfinite(theta) or theta < 0:
        raise ValueError("theta must be finite and non-negative, got %r" % theta)
    return m_S, theta


def kaon_partial_width(m_S, theta, pdgid_kaon=321):
    """Gamma(K -> pi S) [GeV], Eq. (5); zero above threshold."""
    m_S, theta = _check_parameters(m_S, theta)
    if pdgid_kaon not in _KAONS:
        raise ValueError(
            "K -> pi S is implemented for K+-, K0_L (pdg +-321, 130), got %r"
            % pdgid_kaon)
    m_K, _, _, m_pi = _KAONS[pdgid_kaon]
    if m_S >= m_K - m_pi:
        return 0.0
    amplitude = 3.0 * VTD_VTS * M_TOP ** 2 * m_K ** 2 / (32.0 * math.pi ** 2 * VEV ** 3)
    lam = kallen(1.0, (m_S / m_K) ** 2, (m_pi / m_K) ** 2)
    return theta ** 2 / (16.0 * math.pi * m_K) * amplitude ** 2 * math.sqrt(lam)


def kaon_sm_width(pdgid_kaon=321):
    """Standard Model kaon width hbar/tau [GeV]."""
    return HBAR / _KAONS[pdgid_kaon][1]


def kaon_branching_ratio(m_S, theta, pdgid_kaon=321):
    """BR(K -> pi S)."""
    partial = kaon_partial_width(m_S, theta, pdgid_kaon)
    return partial / (kaon_sm_width(pdgid_kaon) + partial)


def scalar_partial_width(m_S, theta, channel, form_factor=None):
    """Gamma(S -> channel) [GeV], Eqs. (3) and (4); zero below threshold.

    channel is one of "ee", "mumu", "pipi" (pi+ pi-), "pi0pi0". Eq. (4) is
    the sum of the two pion channels; it is split 2:1 between pi+ pi- and
    pi0 pi0, each with its own phase-space factor.
    """
    m_S, theta = _check_parameters(m_S, theta)
    if channel not in _CHANNELS:
        raise ValueError("unknown scalar decay channel %r; expected one of %r"
                         % (channel, CHANNELS))
    m_d = _CHANNELS[channel][1]
    if m_S <= 2.0 * m_d:
        return 0.0
    beta_sq = 1.0 - 4.0 * m_d ** 2 / m_S ** 2
    if channel in ("ee", "mumu"):
        return (theta ** 2 * m_d ** 2 * m_S / (8.0 * math.pi * VEV ** 2)
                * beta_sq ** 1.5)
    g_pi = (form_factor or pion_form_factor_chpt)(m_S ** 2)
    if not math.isfinite(g_pi) or g_pi < 0:
        raise ValueError("form_factor returned %r at s = %g GeV^2"
                         % (g_pi, m_S ** 2))
    total = (theta ** 2 * 3.0 * g_pi ** 2 / (32.0 * math.pi * VEV ** 2 * m_S)
             * math.sqrt(beta_sq))
    return total * (2.0 / 3.0 if channel == "pipi" else 1.0 / 3.0)


def scalar_widths(m_S, theta, form_factor=None):
    """Partial widths [GeV] of every channel, as a dict."""
    return {channel: scalar_partial_width(m_S, theta, channel, form_factor)
            for channel in CHANNELS}


def scalar_total_width(m_S, theta, form_factor=None):
    """Total width of S [GeV]."""
    return sum(scalar_widths(m_S, theta, form_factor).values())


def scalar_branching_ratios(m_S, form_factor=None):
    """Branching ratios of every channel (independent of theta)."""
    widths = scalar_widths(m_S, 1.0, form_factor)
    total = sum(widths.values())
    if total <= 0:
        return {channel: 0.0 for channel in CHANNELS}
    return {channel: width / total for channel, width in widths.items()}


def scalar_ctau(m_S, theta, form_factor=None):
    """Proper decay length c tau [m]; infinite when nothing is open."""
    total = scalar_total_width(m_S, theta, form_factor)
    return HBARC / total if total > 0 else math.inf


def define_scalar(m_S, name="S_higgs", pdg=PDG_SCALAR):
    """Register the scalar by name with siren.particles (optional).

    The models here take their masses from their own parameters and work
    without it. siren.particles keeps one mass per code, so register only
    in a process that uses a single m_S.
    """
    return particles.define(name, pdg, float(m_S))


class KaonToPiScalarDecay(siren.DecayModel):
    """K -> pi S through the W-top penguin, Eq. (5).

    The kaon is spin zero, so the decay is isotropic in its rest frame and
    sample_isotropic implements the normalized 1/(4 pi) density of the
    declared SolidAngleRest measure. total_width() is the partial width of
    this channel; pair the model with KaonStandardModelDecay so the engine
    forms the branching fraction.
    """

    measure = siren.Measure.SolidAngleRest()
    daughter_index = 1  # the scalar

    def __init__(self, pdgid_kaon, m_S, theta, pdgid_scalar=PDG_SCALAR):
        siren.DecayModel.__init__(self)
        self.m_S, self.theta = _check_parameters(m_S, theta)
        if pdgid_kaon not in _KAONS:
            raise ValueError(
                "KaonToPiScalarDecay supports K+-, K0_L (pdg +-321, 130), "
                "got %r" % pdgid_kaon)
        self.pdgid_kaon = pdgid_kaon
        self.pdgid_scalar = pdgid_scalar
        self.m_kaon, _, self.pdgid_pion, self.m_pion = _KAONS[pdgid_kaon]
        self.parent = Particle.ParticleType(pdgid_kaon)
        self.daughters = (Particle.ParticleType(self.pdgid_pion),
                          Particle.ParticleType(pdgid_scalar))
        self._width = kaon_partial_width(self.m_S, self.theta, pdgid_kaon)

    def total_width(self):
        return self._width

    def differential_width(self, record):
        if int(record.signature.primary_type) != self.pdgid_kaon:
            return 0.0
        return self._width / (4.0 * math.pi)

    def sample(self, record, random):
        self.sample_isotropic(record, random)

    def density_variables(self):
        return ["cos_theta", "phi"]

    def SecondaryMasses(self, secondary_types):
        return [self.m_pion, self.m_S]

    def SecondaryHelicities(self, record):
        return [0.0, 0.0]

    def branching_ratio(self):
        return self._width / (kaon_sm_width(self.pdgid_kaon) + self._width)

    def equal(self, other):
        return (type(other) is type(self)
                and (other.pdgid_kaon, other.pdgid_scalar, other.m_S, other.theta)
                == (self.pdgid_kaon, self.pdgid_scalar, self.m_S, self.theta))


class KaonStandardModelDecay(siren.DecayModel):
    """The kaon's Standard Model width, as a spectator decay channel.

    A dk2nu kaon row is weighted in Fixed mode, where the only physics the
    kaon vertex contributes is the probability of the selected channel,
    Gamma(K -> pi S) / Gamma_K. This model supplies the rest of Gamma_K,
    hbar/tau, so that ratio is the branching fraction. It is never selected
    for generation (decay_channels names the scalar channel), and it stands
    for every Standard Model final state at once: the signature it carries,
    K+- -> pi+- pi0 or K0_L -> pi+ pi-, is a label that keeps it distinct
    from the scalar channel, not a statement about the kaon's decay modes.
    """

    measure = siren.Measure.SolidAngleRest()

    _LABEL = {321: (211, 111), -321: (-211, 111), 130: (211, -211)}

    def __init__(self, pdgid_kaon):
        siren.DecayModel.__init__(self)
        if pdgid_kaon not in _KAONS:
            raise ValueError(
                "KaonStandardModelDecay supports K+-, K0_L (pdg +-321, 130), "
                "got %r" % pdgid_kaon)
        self.pdgid_kaon = pdgid_kaon
        self.parent = Particle.ParticleType(pdgid_kaon)
        self.daughters = tuple(Particle.ParticleType(p)
                               for p in self._LABEL[pdgid_kaon])
        self._masses = [M_PI0 if abs(p) == 111 else M_PI
                        for p in self._LABEL[pdgid_kaon]]
        self._width = kaon_sm_width(pdgid_kaon)

    def total_width(self):
        return self._width

    def differential_width(self, record):
        if int(record.signature.primary_type) != self.pdgid_kaon:
            return 0.0
        return self._width / (4.0 * math.pi)

    def sample(self, record, random):
        self.sample_isotropic(record, random)

    def SecondaryMasses(self, secondary_types):
        return list(self._masses)

    def SecondaryHelicities(self, record):
        return [0.0, 0.0]

    def equal(self, other):
        return type(other) is type(self) and other.pdgid_kaon == self.pdgid_kaon


class ScalarDecay(siren.DecayModel):
    """S -> e+e-, mu+mu-, pi+pi- or pi0pi0, Eqs. (3) and (4).

    One instance per channel. S is spin zero, so each decay is isotropic in
    the scalar rest frame. total_width() is the channel's partial width;
    keep every open channel on the S vertex so the flight length uses the
    full width.
    """

    measure = siren.Measure.SolidAngleRest()

    def __init__(self, m_S, theta, channel, pdgid_scalar=PDG_SCALAR,
                 form_factor=None):
        siren.DecayModel.__init__(self)
        self.m_S, self.theta = _check_parameters(m_S, theta)
        if channel not in _CHANNELS:
            raise ValueError("unknown scalar decay channel %r; expected one of %r"
                             % (channel, CHANNELS))
        self.channel = channel
        self.pdgid_scalar = pdgid_scalar
        self.form_factor = form_factor
        pdgs, self.m_daughter = _CHANNELS[channel]
        self.parent = Particle.ParticleType(pdgid_scalar)
        self.daughters = tuple(Particle.ParticleType(p) for p in pdgs)
        self._width = scalar_partial_width(self.m_S, self.theta, channel,
                                           form_factor)

    def total_width(self):
        return self._width

    def differential_width(self, record):
        if int(record.signature.primary_type) != self.pdgid_scalar:
            return 0.0
        return self._width / (4.0 * math.pi)

    def sample(self, record, random):
        self.sample_isotropic(record, random)

    def density_variables(self):
        return ["cos_theta", "phi"]

    def SecondaryMasses(self, secondary_types):
        return [self.m_daughter, self.m_daughter]

    def SecondaryHelicities(self, record):
        # A scalar decays to a fermion pair of equal helicities; the sign is
        # not tracked (both occur equally), and pions carry none.
        return [0.0, 0.0]

    def equal(self, other):
        return (type(other) is type(self)
                and (other.channel, other.pdgid_scalar, other.m_S, other.theta)
                == (self.channel, self.pdgid_scalar, self.m_S, self.theta)
                and other.form_factor is self.form_factor)


class HiggsPortalModel:
    """All models and derived quantities for one (m_S, theta).

        model = HiggsPortalModel(0.150, 3e-4)
        model.kaon_decay(321)            K+ -> pi+ S
        model.kaon_interactions(321)     [K+ -> pi+ S, K+ SM width]
        model.scalar_decays              every open S decay channel
        model.scalar_decay("ee")         one channel

    with_theta(theta) returns the same mass at another mixing angle, for
    reweighting a generated sample across a coupling scan: the kinematics
    depend on m_S only, while theta sets the production rate and lifetime.
    """

    def __init__(self, m_S, theta, pdgid_scalar=PDG_SCALAR, form_factor=None):
        self.m_S, self.theta = _check_parameters(m_S, theta)
        self.pdgid_scalar = pdgid_scalar
        self.form_factor = form_factor
        # The ParticleType to use for the S vertex. It is not registered
        # with siren.particles, so one process can scan m_S.
        self.scalar = Particle.ParticleType(pdgid_scalar)
        self._kaon_decays = {}
        self._kaon_sm = {}
        self.scalar_decays = [
            ScalarDecay(self.m_S, self.theta, channel, pdgid_scalar, form_factor)
            for channel in CHANNELS
            if scalar_partial_width(self.m_S, 1.0, channel, form_factor) > 0]

    def with_theta(self, theta):
        return HiggsPortalModel(self.m_S, theta, self.pdgid_scalar,
                                self.form_factor)

    def kaon_decay(self, pdgid_kaon):
        if pdgid_kaon not in self._kaon_decays:
            self._kaon_decays[pdgid_kaon] = KaonToPiScalarDecay(
                pdgid_kaon, self.m_S, self.theta, self.pdgid_scalar)
        return self._kaon_decays[pdgid_kaon]

    def kaon_sm_decay(self, pdgid_kaon):
        if pdgid_kaon not in self._kaon_sm:
            self._kaon_sm[pdgid_kaon] = KaonStandardModelDecay(pdgid_kaon)
        return self._kaon_sm[pdgid_kaon]

    def kaon_interactions(self, pdgid_kaon):
        """The kaon vertex's full model list (scalar channel first)."""
        return [self.kaon_decay(pdgid_kaon), self.kaon_sm_decay(pdgid_kaon)]

    def scalar_decay(self, channel):
        for decay in self.scalar_decays:
            if decay.channel == channel:
                return decay
        raise ValueError("S -> %s is closed at m_S = %g GeV" % (channel, self.m_S))

    @property
    def open_channels(self):
        return [decay.channel for decay in self.scalar_decays]

    def kaon_branching_ratio(self, pdgid_kaon=321):
        return kaon_branching_ratio(self.m_S, self.theta, pdgid_kaon)

    def branching_ratios(self):
        return scalar_branching_ratios(self.m_S, self.form_factor)

    def total_width(self):
        return scalar_total_width(self.m_S, self.theta, self.form_factor)

    def ctau(self):
        return scalar_ctau(self.m_S, self.theta, self.form_factor)


def kaon_rows(dk2nu_data, pdgid_kaon):
    """One row per kaon decay, from the one-row-per-neutrino dk2nu record.

    A dk2nu file records neutrinos: a kaon appears once for each neutrino
    its decay produced, and not at all when it decayed without one. To
    count kaons, keep the rows of a reference decay mode that yields
    exactly one neutrino and divide each importance weight by that mode's
    branching fraction (KAON_COUNTING_MODES). This is the
    BR(K -> pi S)/BR(K -> nu X) normalization of arXiv:1909.11670, with
    BR(K -> pi S) left to the decay models.

    Returns a copy of dk2nu_data restricted to those rows, with nimpwt
    rescaled, ready for siren.dk2nu.dk2nu_to_primary_distribution.
    """
    if pdgid_kaon not in KAON_COUNTING_MODES:
        raise ValueError("no kaon-counting mode for pdg %r" % pdgid_kaon)
    modes, branching = KAON_COUNTING_MODES[pdgid_kaon]
    ptype = np.asarray(dk2nu_data["ptype"])
    mask = (ptype == pdgid_kaon) & np.isin(np.asarray(dk2nu_data["ndecay"]), modes)
    rows = {}
    for key, values in dk2nu_data.items():
        if key == "pot":
            rows[key] = values
            continue
        values = np.asarray(values)
        rows[key] = values[mask] if values.shape[:1] == mask.shape else values
    rows["nimpwt"] = np.asarray(rows["nimpwt"], dtype=float) / branching
    return rows
