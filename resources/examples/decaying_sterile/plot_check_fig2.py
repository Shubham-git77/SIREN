"""-> out_figures/16_check_against_paper.png: our spectra on top of the bars read from arXiv:2406.04401v1 (check_fig2.py)"""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 12, "legend.fontsize": 10.5, "legend.frameon": False, "xtick.direction": "in", "ytick.direction": "in"})
z = np.load("out_paper/fig2_check.npz"); E = {"MB": np.array([.2, .3, .375, .475, .55, .675, .8, .95, 1.1, 1.25, 1.5]), "uB": np.linspace(0, 2.5, 26)}
f, ax = plt.subplots(4, 2, figsize=(16, 16), gridspec_kw=dict(height_ratios=[3, 1.1, 3, 1.1], hspace=.28))
for r, (k, n) in enumerate((("hc", "Fig. 2 (helicity conserving)"), ("hf", "helicity-flipping figure"))):
    for c, q in enumerate(("MB", "uB")):
        a, b = ax[2 * r, c], ax[2 * r + 1, c]; e = E[q]; p = z[f"paper|{k}|{q}"]; s = z[f"strict|{k}|{q}"]; l = z[f"clip|{k}|{q}"]; m = .5 * (e[1:] + e[:-1]); w = np.diff(e) * 1e3
        a.stairs(p[4], e, fill=True, color="#cfe0f3", label="paper: total"); a.stairs(p[0] + p[1], e, fill=True, color="#f8d9c4", label="paper: background + remaining $\\nu_e$")
        a.stairs(s[4], e, color="#c0392b", lw=2.4, label="ours: total (your image)")
        if q == "MB": a.stairs(l[4], e, color="#1f5fa8", lw=2.2, ls="--", label="ours: total (setting used in figures 1-15)")
        a.stairs(p[5], e, color="#888888", lw=1.6, label="paper: no sterile"); a.plot(m, s[5], "_", color="k", ms=9, label="ours: no sterile"); a.errorbar(m, p[6], np.sqrt(p[6] * w) / w, fmt="ko", ms=4.5, label="data (same in both)")
        a.set_title(("MiniBooNE" if q == "MB" else "MicroBooNE") + ", " + n); a.set_ylim(0, 8.6 if q == "MB" else .42); a.set_ylabel("events / MeV"); a.legend(loc="upper right")
        for v, co, ls in ((s, "#c0392b", "-"), (l, "#1f5fa8", "--"))[:2 if q == "MB" else 1]: t = np.where(p[4] > .01, 100 * (v[4] / np.where(p[4] > .01, p[4], 1) - 1), np.nan); b.stairs(t, e, color=co, ls=ls, lw=2.2, baseline=None)
        b.axhline(0, color="#555555", lw=1); b.axhspan(-5, 5, color="#e6efe0", zorder=0); b.set_ylim(-32, 12); b.set_ylabel("ours vs paper [%]"); b.set_xlabel("reconstructed energy [GeV]")
        for t in (a, b): t.set_xlim(e[0], e[-1])
f.suptitle("Bin-by-bin check against arXiv:2406.04401v1 (green band: within 5%)", weight="bold", fontsize=16, y=.92); f.savefig("out_figures/16_check_against_paper.png", dpi=120, bbox_inches="tight")
