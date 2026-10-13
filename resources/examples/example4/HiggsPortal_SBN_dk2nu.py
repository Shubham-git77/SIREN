r"""Higgs portal scalar at the SBN detectors, driven by dk2nu kaons.

Two-vertex chain, one run per kaon species:

    K+- -> pi+- S   or   K0_L -> pi0 S;      S -> e+e- / mu+mu- / pi pi

following Batell, Berger and Ismail, Phys. Rev. D 100, 115039 (2019)
[arXiv:1909.11670]. The physics lives in the HiggsPortal process resource.

The kaon vertex takes its kinematics from the dk2nu record (decay point,
decay momentum, decay time and per-POT weight). A dk2nu file holds one row
per neutrino, so HiggsPortal.kaon_rows first reduces it to one row per kaon
decay. The vertex is weighted in Fixed mode: the kaon is already known to
have decayed there, and the only physics it adds is BR(K -> pi S), which the
engine forms from the scalar channel and the Standard Model width listed
beside it. The scalar is aimed at the detector by a directed channel mixed
with the physical one.

The scalar vertex is confined to the detector's active box and weighted in
PropagatedFromCreation mode, so the weight carries the survival from the
kaon decay point to the box and the decay probability inside it,

    exp(-L_in / (gamma beta c tau)) - exp(-L_out / (gamma beta c tau)),

integrated over the box as it is. Every open decay channel is listed, so
the lifetime is the full one; decay_channels picks the visible final state
and contributes its branching fraction.

Event weights are events per proton on target. The printed rates carry no
detector efficiency and no selection; --selection applies the truth-level
e+e- requirements of the reference (both leptons above 30 MeV kinetic
energy, opening angle above 10 degrees).

G4BNB files are in the frame of the SBN geometry and need no transform. For
G4NuMI files pass --beam-frame NuMI. The standard g4numi production stops
tracking below 50 MeV kinetic energy and so holds no kaon decays at rest,
which dominate the NuMI signal at ICARUS: supply a decay-at-rest production
through --dar-files.

Reading a large dk2nu file takes minutes; --cache stores the kaon rows in an
npz file and reuses it.

Examples::

    python HiggsPortal_SBN_dk2nu.py '/data/g4bnb/*dk2nu*.root' \
        --detector SBND --m-s 0.10 --theta 3e-4 --channel ee --pot 1.3e21

    python HiggsPortal_SBN_dk2nu.py /data/g4numi_dif.dk2nu.root \
        --dar-files /data/g4numi_dar.dk2nu.root --beam-frame NuMI \
        --detector ICARUS --m-s 0.25 --theta 3e-4 --channel mumu --pot 3e21
"""

import argparse
import glob
import math
import os

import numpy as np

import siren
from siren import _util, channels, dk2nu, expand
from siren.Injector import Injector
from siren.Weighter import Weighter

HP = _util.load_module(
    "HiggsPortal",
    os.path.join(_util.resource_package_dir(), "processes", "HiggsPortal",
                 "processes.py"))

KAONS = {"K+": 321, "K-": -321, "K0L": 130}

# Active liquid-argon boxes in each detector's local frame, in meters. The
# ICARUS box spans both cryostats and so includes the gap between them.
FIDUCIALS = {
    "SBND": {"center": (0.0, 0.59, -0.415), "widths": (4.026, 4.074645, 5.01)},
    "MicroBooNE": {"center": (0.0, 0.0, 0.0), "widths": (2.56, 2.33, 10.37)},
    "ICARUS": {"center": (0.0, 0.0, 0.0), "widths": (7.20, 3.16, 17.95)},
}

# Truth-level e+e- selection of arXiv:1909.11670.
KINETIC_THRESHOLD = 0.030                    # GeV
MIN_OPENING_ANGLE = math.radians(10.0)

_KAON_MASS = {321: 0.493677, -321: 0.493677, 130: 0.497611}


def expand_paths(values):
    """Expand quoted globs while also accepting shell-expanded filenames."""
    paths = []
    for value in values or ():
        matches = sorted(glob.glob(value))
        if matches:
            paths.extend(matches)
        elif os.path.isfile(value):
            paths.append(value)
    return list(dict.fromkeys(os.path.abspath(path) for path in paths))


def _decay_kinetic_energy(data):
    """Kaon kinetic energy at the decay point [GeV].

    Built from the decay momentum: the dk2nu "E" column is the energy at
    production, which says nothing about whether the kaon stopped.
    """
    p_sq = data["px"] ** 2 + data["py"] ** 2 + data["pz"] ** 2
    mass = np.array([_KAON_MASS[int(p)] for p in data["ptype"]])
    return np.sqrt(p_sq + mass ** 2) - mass


def merge_dif_dar(dif, dar, kinetic_energy_cut=0.05):
    """Merge a decay-in-flight and a decay-at-rest production.

    Decay-in-flight rows are kept at or above the kinetic-energy cut (taken
    at the decay point), decay-at-rest rows below it, and the latter are
    rescaled by the POT ratio so the merged set is normalized to the
    decay-in-flight POT.
    """
    if not (dif["pot"] > 0 and dar["pot"] > 0):
        raise ValueError("both productions need a positive POT")
    keep_dif = _decay_kinetic_energy(dif) >= kinetic_energy_cut
    keep_dar = _decay_kinetic_energy(dar) < kinetic_energy_cut
    merged = {}
    for key, values in dif.items():
        if key == "pot" or key not in dar:
            continue
        merged[key] = np.concatenate([values[keep_dif], dar[key][keep_dar]])
    merged["nimpwt"] = np.concatenate([
        np.asarray(dif["nimpwt"], dtype=float)[keep_dif],
        np.asarray(dar["nimpwt"], dtype=float)[keep_dar] * (dif["pot"] / dar["pot"])])
    merged["pot"] = float(dif["pot"])
    return merged


def load_kaons(files, dar_files=None, cache=None, entry_stop=None,
               dar_ke_cut=0.05):
    """Kaon rows of one or two dk2nu productions, optionally cached."""
    if cache and os.path.isfile(cache):
        print("Loading cached kaon rows from %s" % cache)
        data = dict(np.load(cache))
        data["pot"] = float(data["pot"])
        return data
    kwargs = dict(parent_pdg=sorted(KAONS.values()), read_polarization=False,
                  entry_stop=entry_stop)
    print("Reading %d dk2nu file(s) ..." % len(files))
    data = dk2nu.read_dk2nu(files, **kwargs)
    if dar_files:
        print("Reading %d decay-at-rest dk2nu file(s) ..." % len(dar_files))
        dar = dk2nu.read_dk2nu(dar_files, **kwargs)
        common = [k for k in data if k in dar]
        data = merge_dif_dar({k: data[k] for k in common},
                             {k: dar[k] for k in common}, dar_ke_cut)
    if cache:
        os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
        np.savez_compressed(cache, **data)
        print("Cached kaon rows in %s" % cache)
    return data


def kaon_distribution(data, pdgid_kaon, detector_model, frame=None,
                      max_rows=None, seed=0):
    """PrimaryExternalDistribution of one kaon species, one row per decay.

    max_rows draws a uniform random subset and scales the weights by the
    inverse sampling fraction, which keeps the rate unbiased while bounding
    the table size. Returns (distribution, kaons_per_pot, n_rows); the
    distribution is None when the files hold no such kaon.
    """
    rows = HP.kaon_rows(data, pdgid_kaon)
    weights = np.asarray(rows["nimpwt"], dtype=float)
    good = np.isfinite(weights) & (weights > 0)
    n_rows = int(np.count_nonzero(good))
    if n_rows == 0:
        return None, 0.0, 0
    kaons_per_pot = float(weights[good].sum() / rows["pot"])
    scale = 1.0
    if max_rows is not None and n_rows > max_rows:
        keep = np.random.default_rng(seed).choice(
            np.flatnonzero(good), int(max_rows), replace=False)
        scale = n_rows / float(max_rows)
    else:
        keep = np.flatnonzero(good)
    rows = {key: (values[keep] if np.shape(values) == good.shape else values)
            for key, values in rows.items()}
    rows["nimpwt"] = rows["nimpwt"] * scale
    # Draw rows in proportion to their importance weight: every sampled
    # kaon then carries the same weight, whatever the spread of nimpwt.
    external = dk2nu.dk2nu_to_primary_distribution(
        rows, detector_model, frame=frame, sampling_bias=rows["nimpwt"])
    return external, kaons_per_pot, n_rows


def build_vertices(model, pdgid_kaon, external, fiducial, channel,
                   toward_fraction=0.95):
    """The K -> pi S and S -> visible vertices for one kaon species."""
    kaon = siren.Vertex(
        siren.dataclasses.ParticleType(pdgid_kaon),
        # The scalar channel and the Standard Model width; their ratio is
        # BR(K -> pi S), applied once by the engine.
        model.kaon_interactions(pdgid_kaon),
        decay_channels=model.kaon_decay(pdgid_kaon),
        distributions=[external],
        physical=[external],
        # The dk2nu row records a decay that happened at this point.
        weighting=siren.Fixed(),
        # daughter 1 is the scalar
        kinematics=(toward_fraction * channels.toward(1, fiducial)
                    + (1.0 - toward_fraction) * channels.physical()),
        expand=(expand.child(model.scalar),),
    )
    scalar = siren.Vertex(
        model.scalar,
        # every open channel, so the flight length uses the full width
        model.scalar_decays,
        decay_channels=model.scalar_decay(channel),
        position=siren.dist.BoundedVertex(fiducial, np.inf),
        # charge the survival from the kaon decay point to the active box
        weighting=siren.PropagatedFromCreation(),
        expand=(expand.depth_below(0),),
    )
    return kaon, (scalar,)


def _vanishing_survival(error):
    """Whether a weight error only reports a survival too small for a double."""
    text = str(error)
    return any(marker in text for marker in (
        "CreationSurvival", "inverse weight overflow", "underflowed to zero"))


def event_weights(weighter, events):
    """Per-POT weights, with unrepresentably small survivals set to zero.

    A scalar that would have to cross hundreds of decay lengths to reach
    the detector has a survival below the smallest normal double; the
    weighter reports that as an error. Physically the event contributes
    nothing.
    """
    try:
        return np.asarray(weighter.weight_all(events), dtype=float)
    except siren.utilities.WeightCalculationError as error:
        if not _vanishing_survival(error):
            raise
    weights = np.zeros(len(events))
    for i, event in enumerate(events):
        try:
            weights[i] = weighter(event)
        except siren.utilities.WeightCalculationError as error:
            if not _vanishing_survival(error):
                raise
    return weights


def generate(model, pdgid_kaon, external, detector_model, fiducial, channel,
             events, seed, toward_fraction=0.95):
    """Generate and weight one kaon species. Returns (results, injector, weighter)."""
    kaon, secondaries = build_vertices(
        model, pdgid_kaon, external, fiducial, channel, toward_fraction)
    injector = Injector(detector=detector_model, primary=kaon,
                        secondaries=secondaries, events=events, seed=seed)
    weighter = Weighter(injector, primary_physical=kaon.physical)
    trees = list(injector.generate(events, on_shortfall="warn"))
    weights = event_weights(weighter, trees)
    results = siren.Results(trees, list(weights), [0.0] * len(trees), weighter,
                            injector, requested=events)
    return results, injector, weighter


def reweight(injector, external, model, pdgid_kaon, events):
    """Weights of generated events at another mixing angle, from the engine.

    The kinematics depend on m_S alone, so a sample generated at one theta
    is reweighted to any other by replacing the physical models: theta^2 in
    the production rate, and the lifetime in the flight factors. model must
    have the mass the events were generated with.
    """
    weighter = Weighter(
        injector, primary_physical=[external],
        overrides={
            "primary_interactions": model.kaon_interactions(pdgid_kaon),
            "secondary_interactions": {model.scalar: list(model.scalar_decays)},
        })
    return event_weights(weighter, events)


def reweight_theta(columns, model, theta):
    """Weights at another mixing angle, in closed form.

    Equivalent to reweight() for this chain and much faster. With the
    kinematics fixed, theta enters the weight through the production rate,
    proportional to theta^2, and through the probability density of
    decaying after a flight d, exp(-d / L) / L with the decay length L
    proportional to 1 / theta^2:

        w(theta) = w_ref r^2 exp(-(r - 1) d / L_ref),   r = (theta / theta_ref)^2

    columns are the event_columns of a sample generated with `model`.
    Generate at the longest lifetime of interest: an event whose weight
    underflowed to zero at the reference angle cannot be reweighted.
    """
    ratio = (float(theta) / model.theta) ** 2
    momentum = np.sqrt(np.maximum(columns["scalar_energy"] ** 2 - model.m_S ** 2, 0.0))
    # the engine's own hbar c (197.3 MeV fm), so both routes agree exactly
    length = (momentum / model.m_S
              * float(siren.utilities.Constants.hbarc) / model.total_width())
    exponent = -(ratio - 1.0) * columns["flight_length"] / length
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        weights = columns["weight"] * ratio ** 2 * np.exp(exponent)
    # A weight that underflowed to zero at the reference angle stays zero;
    # generate at a longer lifetime to reweight such events upward.
    return np.where(columns["weight"] > 0, weights, 0.0)


def event_columns(results, model, pdgid_kaon):
    """Plot-ready truth arrays, one entry per event."""
    scalar_code = int(model.scalar)
    names = ("weight", "kaon_pdg", "kaon_energy", "kaon_decay_time",
             "scalar_energy", "flight_length",
             "decay_x", "decay_y", "decay_z", "decay_time",
             "d1_pdg", "d1_E", "d1_px", "d1_py", "d1_pz",
             "d2_pdg", "d2_E", "d2_px", "d2_py", "d2_pz", "opening_angle")
    columns = {name: [] for name in names}
    for event, weight in results:
        root = event.tree[0].record
        decay = None
        for datum in event.tree:
            if int(datum.record.signature.primary_type) == scalar_code:
                decay = datum.record
                break
        if decay is None:
            continue
        types = [int(t) for t in decay.signature.secondary_types]
        p1, p2 = (np.asarray(p, dtype=float) for p in decay.secondary_momenta)
        cos_open = np.dot(p1[1:], p2[1:]) / (
            np.linalg.norm(p1[1:]) * np.linalg.norm(p2[1:]))
        flight = np.linalg.norm(np.asarray(decay.interaction_vertex, dtype=float)
                                - np.asarray(root.interaction_vertex, dtype=float))
        row = (weight, pdgid_kaon, root.primary_momentum[0],
               root.interaction_time, decay.primary_momentum[0], flight,
               *decay.interaction_vertex, decay.interaction_time,
               types[0], *p1, types[1], *p2,
               math.acos(min(1.0, max(-1.0, cos_open))))
        for name, value in zip(names, row):
            columns[name].append(float(value))
    return {name: np.asarray(values) for name, values in columns.items()}


def selection(columns, daughter_mass):
    """Truth-level e+e- selection: thresholds and opening angle."""
    return ((columns["d1_E"] - daughter_mass > KINETIC_THRESHOLD)
            & (columns["d2_E"] - daughter_mass > KINETIC_THRESHOLD)
            & (columns["opening_angle"] > MIN_OPENING_ANGLE))


def rate(weights):
    """Sum of per-POT weights and its Monte Carlo standard error."""
    weights = np.asarray(weights, dtype=float)
    return float(weights.sum()), float(math.sqrt(np.sum(weights ** 2)))


def beam_frame_transform(beam_frame):
    """Map the file frame into the SBN model's BNB geometry frame."""
    if beam_frame == "BNB":
        return None
    return siren.resources.detectors.SBN.geo.transform(beam_frame, "BNB")


def add_beam_arguments(parser):
    parser.add_argument("dk2nu_files", nargs="*",
                        help="G4BNB/G4NuMI dk2nu ROOT files or quoted glob(s)")
    parser.add_argument("--dar-files", nargs="+",
                        help="decay-at-rest dk2nu production merged with the "
                             "positional (decay-in-flight) files")
    parser.add_argument("--dar-ke-cut", type=float, default=0.05,
                        help="kaon kinetic energy at decay separating the two "
                             "productions, GeV (default: 0.05)")
    parser.add_argument("--beam-frame", choices=("BNB", "NuMI"), default="BNB",
                        help="coordinate frame of the dk2nu files")
    parser.add_argument("--cache",
                        help="npz file holding the kaon rows; written on the "
                             "first run and read afterwards")
    parser.add_argument("--entry-stop", type=int,
                        help="read at most this many rows per ROOT file")
    parser.add_argument("--detector", choices=sorted(FIDUCIALS), default="SBND")
    parser.add_argument("--kaons", nargs="+", choices=sorted(KAONS),
                        default=["K+", "K-", "K0L"])
    parser.add_argument("--max-rows", type=int, default=50000,
                        help="kaon rows kept per species (default: 50000)")
    parser.add_argument("--events", type=int, default=2000,
                        help="events generated per kaon species")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pot", type=float, default=1.3e21,
                        help="protons on target for the printed event counts")


def load_inputs(args, parser):
    """Kaon rows, detector model, frame and active box from parsed arguments."""
    files = expand_paths(args.dk2nu_files)
    if not files and not (args.cache and os.path.isfile(args.cache)):
        parser.error("no dk2nu file matched, and no --cache file to read")
    data = load_kaons(files, expand_paths(args.dar_files), args.cache,
                      args.entry_stop, args.dar_ke_cut)
    detector_model = siren.load_detector("SBN", detector=args.detector)
    spec = FIDUCIALS[args.detector]
    fiducial = siren.geometry.Box(widths=spec["widths"], center=spec["center"])
    return data, detector_model, beam_frame_transform(args.beam_frame), fiducial


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_beam_arguments(parser)
    parser.add_argument("--m-s", type=float, default=0.10,
                        help="scalar mass in GeV (default: 0.10)")
    parser.add_argument("--theta", type=float, default=3e-4,
                        help="scalar-Higgs mixing angle (default: 3e-4)")
    parser.add_argument("--channel", choices=HP.CHANNELS, default="ee")
    parser.add_argument("--selection", action="store_true",
                        help="also apply the truth-level e+e- selection")
    parser.add_argument("--output", help="npz file for the per-event truth arrays")
    args = parser.parse_args(argv)

    model = HP.HiggsPortalModel(args.m_s, args.theta)
    if args.channel not in model.open_channels:
        parser.error("S -> %s is closed at m_S = %g GeV" % (args.channel, args.m_s))
    print("Higgs portal scalar: m_S = %g GeV, theta = %g" % (args.m_s, args.theta))
    print("  c tau = %.4g m" % model.ctau())
    for name, value in model.branching_ratios().items():
        print("  BR(S -> %-6s) = %.4g" % (name, value))
    for name in args.kaons:
        print("  BR(%-3s -> pi S) = %.4g" % (name, model.kaon_branching_ratio(KAONS[name])))

    data, detector_model, frame, fiducial = load_inputs(args, parser)

    daughter_mass = model.scalar_decay(args.channel).m_daughter
    total = total_var = selected = selected_var = 0.0
    pieces = []
    for name in args.kaons:
        pdg = KAONS[name]
        if HP.kaon_partial_width(args.m_s, 1.0, pdg) <= 0:
            print("%s: K -> pi S is closed at this mass" % name)
            continue
        external, kaons_per_pot, n_rows = kaon_distribution(
            data, pdg, detector_model, frame, args.max_rows, args.seed)
        if external is None:
            print("%s: no rows in the dk2nu input" % name)
            continue
        results, injector, _ = generate(
            model, pdg, external, detector_model, fiducial, args.channel,
            args.events, args.seed)
        columns = event_columns(results, model, pdg)
        value, error = rate(columns["weight"])
        print("%-3s: %d rows, %.4g decays/POT -> %.4g +- %.2g events/POT "
              "(%.4g events, ESS %.0f, efficiency %.0f%%)"
              % (name, n_rows, kaons_per_pot, value, error, value * args.pot,
                 results.ess(), 100.0 * len(results.events) / max(results.attempts, 1)))
        total += value
        total_var += error ** 2
        if args.selection:
            value, error = rate(columns["weight"] * selection(columns, daughter_mass))
            selected += value
            selected_var += error ** 2
        pieces.append(columns)

    print("Total: %.4g +- %.2g events/POT = %.4g +- %.2g events in %.3g POT"
          % (total, math.sqrt(total_var), total * args.pot,
             math.sqrt(total_var) * args.pot, args.pot))
    if args.selection:
        print("After the truth-level selection: %.4g +- %.2g events"
              % (selected * args.pot, math.sqrt(selected_var) * args.pot))
    if args.output and pieces:
        merged = {key: np.concatenate([piece[key] for piece in pieces])
                  for key in pieces[0]}
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        np.savez_compressed(args.output, m_S=args.m_s, theta=args.theta,
                            pot=args.pot, **merged)
        print("Wrote %s" % args.output)


if __name__ == "__main__":
    main()
