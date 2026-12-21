"""fig2_nodecay.py results in the style of fig2_spectra.py, layers in the PAPER's order (grey, salmon, green, blue on top).
18_fig2_no_decay_in_osc_<ker>.png : every layer without decay factors in the oscillation (total too high in hf)
20_fig2_paper_split_<ker>.png     : total WITH the decay factors (Eq. 10); green/salmon drawn without them, blue = total - rest, as the paper's figure appears to do (diag_hf_split.py)"""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
E = {"MB": np.array([.2, .3, .375, .475, .55, .675, .8, .95, 1.1, 1.25, 1.5]), "uB": np.linspace(0, 2.5, 26)}; COL = ["#cfcfcf", "#fa9284", "#4cae4c", "#4189bf"]
LAB = {"MB": ["misID bkg", r"$\nu_e$ disappearance", r"$\nu_\mu\to\nu_e$ appearance (osc)", r"$\nu_\mu\to\nu_e$ appearance (decay)"], "uB": [r"Non-$\nu_e$ bkg", r"$\nu_e$ disappearance", r"$\nu_e$ appearance (osc)", r"$\nu_e$ appearance (decay)"]}
for num, tag, note in ((18, "no_decay_in_osc", "no decay in osc"), (20, "paper_split", "paper's layer split")):
    for K in ("hc", "hf"):
        z = np.load(f"out_paper/fig2_nodecay_{K}.npz"); fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
        for a, q in zip(ax, ("MB", "uB")):
            e, v = E[q], z[q]; w = np.diff(e) * 1e3; T = np.cumsum(v[:4], axis=0)
            if num == 20: T[3] = z[q + "0"][:4].sum(0)
            a.step(e, np.r_[v[4], v[4][-1]], where="post", color="k", ls="--", label="unoscillated total bkg", zorder=5)
            for i in (3, 2, 1, 0): a.stairs(T[i], e, fill=True, color=COL[i], label=LAB[q][i], zorder=4 - i)
            a.errorbar(.5 * (e[1:] + e[:-1]), v[5], np.sqrt(np.maximum(v[5], 0) * w) / w, fmt="ko", ms=4, label="data", zorder=6)
            a.set_xlim(e[0], e[-1]); a.set_ylim(0, 8.5 if q == "MB" else .5); a.set_ylabel("Events/MeV"); a.set_xlabel(r"Reconstructed $E_\nu^{QE}$ (GeV)" if q == "MB" else r"Reconstructed $E_\nu$ (GeV)")
            h, l = a.get_legend_handles_labels(); o = [l.index(t) for t in ["unoscillated total bkg", *LAB[q], "data"]]; a.legend([h[i] for i in o], [l[i] for i in o], fontsize=8)
            a.set_title(("MiniBooNE FHC 2020" if q == "MB" else "MicroBooNE WC FC") + rf" | $g_\phi$=1, $m_4$=1 keV, $|U_{{e4}}|^2$={'0.05' if q == 'MB' else '0.10'}, $|U_{{\mu4}}|^2$=0.003 [{K}, {note}]", fontsize=8.5)
        fig.tight_layout(); fig.savefig(f"out_figures/{num}_fig2_{tag}_{K}.png", dpi=130); plt.close(fig)
