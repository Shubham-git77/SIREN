"""Paper (bars read from the v1 vector figure) next to ours (fig2_nodecay.py), both painted in the PAPER's layer order -> out_figures/19_paper_vs_ours_<ker>.png"""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
Z = np.load("out_paper/fig2_check.npz"); E = {"MB": np.array([.2, .3, .375, .475, .55, .675, .8, .95, 1.1, 1.25, 1.5]), "uB": np.linspace(0, 2.5, 26)}; np.set_printoptions(linewidth=230, suppress=True, precision=3)
COL = ["#cfcfcf", "#fa9284", "#4cae4c", "#4189bf"]; LAB = ["background", r"$\nu_e$ disappearance", "appearance (osc)", "appearance (decay)"]
for K in ("hc", "hf"):
    z = np.load(f"out_paper/fig2_nodecay_{K}.npz"); fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    for r, q in enumerate(("MB", "uB")):
        e = E[q]; w = np.diff(e) * 1e3; p, v = Z[f"paper|{K}|{q}"], z[q]
        for c, (n, h, ns) in enumerate((("PAPER", p[:4], p[5]), ("OURS", v[:4], v[4]))):
            a = ax[r, c]; T = np.cumsum(h, axis=0)
            for i in (3, 2, 1, 0): a.stairs(T[i], e, fill=True, color=COL[i], label=LAB[i])
            a.step(e, np.r_[ns, ns[-1]], where="post", color="k", ls="--", label="unoscillated total bkg"); a.errorbar(.5 * (e[1:] + e[:-1]), v[5], np.sqrt(np.maximum(v[5], 0) * w) / w, fmt="ko", ms=4, label="data")
            a.set_xlim(e[0], e[-1]); a.set_ylim(0, 8.5 if q == "MB" else .5); a.set_ylabel("Events/MeV"); a.set_xlabel("Reconstructed energy (GeV)"); a.legend(fontsize=8.5); a.set_title(f"{n}: {'MiniBooNE' if q == 'MB' else 'MicroBooNE'} [{K}]   green = {(h[2] * w).sum():.0f} events", fontsize=11)
        print(K, q, "\n green paper", p[2], "\n green ours ", v[2], "\n blue paper", p[3], "\n blue ours ", v[3], "\n events: green %.1f %.1f | blue %.1f %.1f | visible paper blue %.1f" % tuple((x * w).sum() for x in (p[2], v[2], p[3], v[3], np.maximum(p[3], 0))))
    fig.tight_layout(); fig.savefig(f"out_figures/19_paper_vs_ours_{K}.png", dpi=125); plt.close(fig)
