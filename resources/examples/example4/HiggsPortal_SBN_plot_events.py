r"""Higgs portal scalar: event spectrum compared with arXiv:1909.11670 Fig. 5.

Reads the per-event file written by HiggsPortal_SBN_dk2nu.py --output and
draws the energy of the scalars that decay in the detector, per parent kaon,
over the histograms of the reference's Fig. 5. The reference values were
read off the published figure by eye and are good to about 10%.

The two benchmarks of Fig. 5 are

    sbnd     SBND on the BNB,     m_S = 100 MeV, theta = 2e-4, 1.3e21 POT
    icarus   ICARUS on the NuMI,  m_S = 240 MeV, theta = 1e-5, 3e21 POT

both summed over the decay channels at 100% efficiency, in the reference's
fiducial volumes. Generate the matching sample with, for example::

    python HiggsPortal_SBN_dk2nu.py '/data/g4bnb/*dk2nu*.root' \
        --detector SBND --pot 1.3e21 --m-s 0.10 --theta 2e-4 --channel ee \
        --fiducial-widths 3.67 3.70 4.05 --output output/sbnd_ee.npz

    python HiggsPortal_SBN_plot_events.py sbnd output/sbnd_ee.npz

Several event files (one per decay channel) may be given; they are summed.
"""

import argparse

import numpy as np

KAON_NAMES = {321: "K+", 130: "K0L", -321: "K-"}
KAON_COLORS = {321: "C0", 130: "C1", -321: "C2"}

# Events per bin of scalar energy, by parent kaon, read off Fig. 5.
REFERENCE = {
    "sbnd": dict(
        title=r"SBND / BNB, $m_S$ = 100 MeV, $\theta = 2\times10^{-4}$",
        m_S=0.100, theta=2e-4, bins=np.linspace(0.0, 5.0, 16),
        events={
            321: [5.8, 1.3, 1.25, 1.05, 0.9, 0.7, 0.57, 0.45, 0.37, 0.27,
                  0.18, 0.125, 0.077, 0.047, 0.027],
            130: [0.43, 0.62, 0.43, 0.21, 0.165, 0.14, 0.10, 0.083, 0.072,
                  0.038, 0.024, 0.017, 0.0115, 0.008, 0.0042],
            -321: [0.026, 0.13, 0.078, 0.052, 0.035, 0.0095, 0.0057, 0.0085,
                   0.0024, 0, 0, 0, 0, 0, 0],
        }),
    "icarus": dict(
        title=r"ICARUS / NuMI, $m_S$ = 240 MeV, $\theta = 1\times10^{-5}$",
        m_S=0.240, theta=1e-5, bins=np.linspace(0.0, 5.0, 21),
        events={
            321: [0.063, 4.7, 0.85, 0.55, 0.52, 0.41, 0.31, 0.22, 0.155,
                  0.10, 0.053, 0.036, 0.028, 0.028, 0.017, 0.012, 0.009,
                  0.006, 0.0052, 0.0038],
            130: [0.036, 2.0, 0.56, 0.45, 0.30, 0.25, 0.15, 0.145, 0.09,
                  0.08, 0.05, 0.036, 0.026, 0.023, 0.019, 0.0135, 0.009,
                  0.0095, 0.0055, 0.0075],
            -321: [0, 0.42, 0.32, 0.26, 0.22, 0.125, 0.115, 0.095, 0.068,
                   0.041, 0.033, 0.026, 0.02, 0.02, 0.015, 0.011, 0.008,
                   0.0095, 0.006, 0.008],
        }),
}


def load_events(paths, benchmark):
    """Scalar energy, kaon code and events per row, summed over the files."""
    energy, kaon, events = [], [], []
    for path in paths:
        data = np.load(path)
        for key in ("m_S", "theta"):
            if not np.isclose(float(data[key]), benchmark[key], rtol=1e-6):
                print("Warning: %s has %s = %g, the benchmark uses %g"
                      % (path, key, float(data[key]), benchmark[key]))
        energy.append(data["scalar_energy"])
        kaon.append(data["kaon_pdg"])
        events.append(data["weight"] * float(data["pot"]))
    return np.concatenate(energy), np.concatenate(kaon), np.concatenate(events)


def spectra(energy, kaon, events, bins):
    """{kaon code: (events per bin, statistical error per bin)}."""
    out = {}
    for pdg in KAON_NAMES:
        chosen = kaon == pdg
        value, _ = np.histogram(energy[chosen], bins=bins, weights=events[chosen])
        variance, _ = np.histogram(energy[chosen], bins=bins,
                                   weights=events[chosen] ** 2)
        out[pdg] = (value, np.sqrt(variance))
    return out


def print_table(benchmark, simulated):
    print("kaon   reference   SIREN        ratio")
    for pdg, name in KAON_NAMES.items():
        reference = float(np.sum(benchmark["events"][pdg]))
        value, error = simulated[pdg]
        total, total_error = value.sum(), math_sqrt_sum(error)
        print("%-4s %10.2f   %6.2f +- %-5.2f %5.2f"
              % (name, reference, total, total_error, total / reference))


def math_sqrt_sum(errors):
    return float(np.sqrt(np.sum(np.asarray(errors) ** 2)))


def plot(benchmark, simulated, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = benchmark["bins"]
    centers = 0.5 * (bins[1:] + bins[:-1])
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(6.4, 6.0), sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})
    for pdg, name in KAON_NAMES.items():
        color = KAON_COLORS[pdg]
        reference = np.asarray(benchmark["events"][pdg], dtype=float)
        value, error = simulated[pdg]
        top.stairs(reference, bins, color=color, linestyle="--", linewidth=1.3,
                   label="%s, reference" % name)
        top.stairs(value, bins, color=color, linewidth=2.0,
                   label="%s, SIREN" % name)
        top.errorbar(centers, value, yerr=error, fmt="none", ecolor=color,
                     linewidth=1.0)
        filled = reference > 0
        bottom.errorbar(centers[filled], value[filled] / reference[filled],
                        yerr=error[filled] / reference[filled], fmt="o",
                        markersize=3, color=color, linewidth=1.0)
    top.set_yscale("log")
    top.set_ylim(1e-3, 30.0)
    top.set_ylabel("Events / bin")
    top.set_title(benchmark["title"])
    top.legend(fontsize=8, ncol=3)
    bottom.axhline(1.0, color="gray", linewidth=0.8)
    bottom.set_yscale("log")
    bottom.set_ylim(0.2, 5.0)
    bottom.set_ylabel("SIREN / reference")
    bottom.set_xlabel(r"$E_S$ [GeV]")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("benchmark", choices=sorted(REFERENCE))
    parser.add_argument("event_files", nargs="+",
                        help="npz files from HiggsPortal_SBN_dk2nu.py --output")
    parser.add_argument("--output", help="figure path (default: "
                        "higgs_portal_events_<benchmark>.png)")
    args = parser.parse_args(argv)

    benchmark = REFERENCE[args.benchmark]
    energy, kaon, events = load_events(args.event_files, benchmark)
    simulated = spectra(energy, kaon, events, benchmark["bins"])
    print_table(benchmark, simulated)
    path = args.output or "higgs_portal_events_%s.png" % args.benchmark
    plot(benchmark, simulated, path)
    print("Wrote %s" % path)


if __name__ == "__main__":
    main()
