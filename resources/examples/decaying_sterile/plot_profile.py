"""Allowed regions with |Ue4|^2 fitted at every point (cubes from scan_profile.py). -> out_figures/6_regions_Ue4_fitted.png
MiniBooNE: chi2 minimised over |Ue4|^2.  MicroBooNE / SBN: a point counts as excluded / testable only if EVERY |Ue4|^2 that lets the
model explain MiniBooNE there (within 2 sigma of the best fit) is excluded, i.e. the lowest chi2 among those values is > 11.83.
The test is therefore drawn inside the 2 sigma region only."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11, "legend.fontsize": 9, "legend.frameon": False, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
BLUE, LIGHT, GREY, PINK, DARK = "#2f78c4", "#b5d3f2", "#8f8f8f", "#f28cc4", "#b3127a"
L2, L3 = 6.18, 11.83; S = [("osc", "3+1 oscillation"), ("I", "Model I, $g=2.5$"), ("II", "Model II, $g_e=10^{-3}$")]
f, ax = plt.subplots(2, 3, figsize=(16, 12), sharex=True); l, r = plt.Line2D, plt.Rectangle; ub = {}
for c, (n, t) in enumerate(S):
    z = np.load(f"out_profile/cube_{n}.npz"); K = list(z["keys"]); q = {k: z["chi2"][:, :, i].astype(float) for i, k in enumerate(K)}; x, y, u = z["x"], z["y"], z["u"]; null = dict(zip(K, z["nulls"]))
    q["MB"] -= q["MB"].min(); q["uB"] -= min(q["uB"].min(), null["uB"]); m = q["MB"].min(2); ok = q["MB"] < L3
    b = np.unravel_index(q["MB"].argmin(), q["MB"].shape)
    print(f"\n{t}: MB best dchi2 {z['chi2'][:, :, 0].min() - null['MB']:.1f} at dm2 {y[b[0]]:.3g} Um2 {x[b[1]]:.3g} Ue2 {u[b[2]]:.3g}")
    con = {k: np.where(q["MB"] < L2, q[k], np.inf).min(2) for k in K[1:]}; R = m < L2; uu = u[np.where(np.where(R[:, :, None], q["MB"], np.inf).min((0, 1)) < L2)[0]]
    print("2 sigma region:", R.sum(), f"points, Ue2 {uu.min():.2g}-{uu.max():.2g}, excluded/testable at 3 sigma:", {k: f"{100 * (con[k][R] > L3).mean():.0f}%" for k in con})
    left = R & (con["uB"] < L3); print("not excluded by uB:", left.sum(), "SBN3 tests", f"{100 * (con['SBN3'][left] > L3).mean():.0f}%, with 5% errors {100 * (con['SBN3_5pc'][left] > L3).mean():.0f}%")
    from scipy.ndimage import distance_transform_edt as edt
    idx = edt(~R, return_distances=False, return_indices=True); g = lambda k: np.minimum(con[k][tuple(idx)], 1e3)      # extend past the edge; covered again below
    for row in (0, 1):
        a = ax[row, c]; a.set_facecolor("w"); a.contourf(x, y, m, [0, 1e9], colors=[BLUE])
        for k, col in ((("uB", GREY),) if row == 0 else (("SBN3", PINK), ("SBN3_5pc", DARK))): a.contourf(x, y, g(k), [L3, 1e9], colors=[col])
        a.contourf(x, y, m, [L2, L3], colors=[LIGHT]); a.contourf(x, y, m, [L3, 1e9], colors=["w"]); a.contour(x, y, m, [L2], colors="k", linewidths=1)
        a.plot(x[b[1]], y[b[0]], "*", ms=16, mfc="#ffd84d", mec="k", clip_on=False, zorder=9); a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(x[0], x[-1]); a.set_ylim(y[0], y[-1])
    ax[0, c].set_title(t); ax[1, c].set_xlabel(r"$|U_{\mu4}|^2$")
h = lambda c: r((0, 0), 1, 1, fc=c, ec="k", lw=.6)
star = l([], [], marker="*", ls="", ms=14, mfc="#ffd84d", mec="k")
ax[0, 0].legend([h(LIGHT), h(BLUE), h(GREY), star], ["explains MiniBooNE at 3σ", "explains MiniBooNE at 2σ, still alive", "explains MiniBooNE at 2σ, but\nexcluded by MicroBooNE at 3σ", "MiniBooNE best fit"], loc="upper left")
ax[1, 0].legend([h(BLUE), h(PINK), h(DARK)], ["not testable at 3σ", "testable with 2% per-bin error", "testable even with 5% error"], loc="upper left")
for a in ax[:, 0]: a.set_ylabel(r"$\Delta m^2_{41}$ [eV$^2$]")
f.suptitle(r"Where each model explains MiniBooNE, with $|U_{e4}|^2$ fitted at every point", weight="bold", fontsize=15); f.tight_layout(h_pad=4.5, rect=(0, 0, 1, .975))
for q, t in ((0, "Existing data: what MicroBooNE has already excluded"), (1, "Forecast: what SBND, MicroBooNE and ICARUS could exclude, fitted together")):
    f.text(.5, ax[q, 0].get_position().y1 + (.028 if q == 0 else .012), t, ha="center", weight="bold", fontsize=12.5)
f.savefig("out_figures/6_regions_Ue4_fitted.png", dpi=150, bbox_inches="tight")
