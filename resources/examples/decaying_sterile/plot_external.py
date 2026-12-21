"""MiniBooNE regions with limits from OTHER experiments (external_limits/). -> out_figures/7_external_limits.png
|Ue4|^2 is fitted at each point but kept below the solar limit; delta chi2 is measured from the unconstrained best fit."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11.5, "legend.fontsize": 9.5, "legend.frameon": False, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
L2, L3, SOL, SK = 6.18, 11.83, .0446, .054; C = lambda n: np.loadtxt(f"external_limits/{n}.csv", delimiter=",")
BLUE, LIGHT, GREY = "#2f78c4", "#b5d3f2", "#9a9a9a"; MC, IC, KC = "#d95f02", "#1b8a3a", "#7b3fb5"
S = [("osc", "3+1 oscillation", "minos_99_3p1", "99%", "icecube_99_3p1"), ("I", "Model I, $g=2.5$", "minos_99_modelI_g2.5", "99%", "icecube_99_modelI_g2.5"), ("II", "Model II, $g_e=10^{-3}$", "minos_90_modelII", "90%", None)]


def lim(a, y, hold):                                       # largest |Umu4|^2 on the curve at each dm2 (weakest reading if it folds)
    o = np.full(len(y), np.inf); l = np.log(a)
    for i, d in enumerate(np.log(y)):
        k = np.flatnonzero((l[:-1, 1] - d) * (l[1:, 1] - d) <= 0); k = k[l[k, 1] != l[k + 1, 1]]
        if len(k): o[i] = np.exp(max(l[j, 0] + (d - l[j, 1]) / (l[j + 1, 1] - l[j, 1]) * (l[j + 1, 0] - l[j, 0]) for j in k))
        elif hold and d > l[:, 1].max(): o[i] = a[np.argmax(a[:, 1]), 0]
        elif hold: o[i] = a[np.argmin(a[:, 1]), 0]
    return o


f, ax = plt.subplots(1, 3, figsize=(17, 7.6)); ln, r = plt.Line2D, plt.Rectangle
for c, (n, t, mi, cl, ic) in enumerate(S):
    z = np.load(f"out_profile/cube_{n}.npz"); K = list(z["keys"]); Q = z["chi2"].astype(float); x, y, u = z["x"], z["y"], z["u"]; null = z["nulls"]; q = {k: Q[:, :, i] for i, k in enumerate(K)}
    M0 = q["MB"].min(); MB = q["MB"] - M0; uB = q["uB"] - q["uB"].min(); s = u <= SOL; full = MB.min(2); m = MB[..., s].min(2)
    lims = {"MINOS+": lim(C(mi), y, True), "IceCube": lim(C(ic), y, False) if ic else np.full(len(y), np.inf), "Super-K": np.where(y > .1, SK, np.inf)}
    ok = {k: x[None] < v[:, None] for k, v in lims.items()}; allok = np.all(list(ok.values()), 0); noM = ok["IceCube"] & ok["Super-K"]
    print(f"\n== {t}: MiniBooNE improvement, no limits {null[0] - M0:.1f}; solar only {null[0] - M0 - m.min():.1f}; "
          + "; ".join(f"solar+{k} {null[0] - M0 - m[v].min():.1f}" for k, v in ok.items()) + f"; all but MINOS+ {null[0] - M0 - m[noM].min():.1f}; ALL {null[0] - M0 - m[allok].min():.1f}")
    j = np.unravel_index(np.where(allok, m, np.inf).argmin(), m.shape); print(f"best allowed point dm2 {y[j[0]]:.3g} Um2 {x[j[1]]:.3g} Ue2 {u[MB[j[0], j[1], s].argmin()]:.3g}")
    for L, lab in ((L2, "2s"), (L3, "3s")):
        R0, R = full < L, m < L; con = {k: np.where(MB[..., s] < L, (uB if k == "uB" else q[k])[..., s], np.inf).min(2) for k in K[1:]}; al = R & allok; both = al & (con["uB"] < L3)
        print(lab, f"region {R0.sum()} pts; keeps after solar {100 * R.sum() / R0.sum():.0f}%", *(f"+{k} {100 * (R & v).sum() / R0.sum():.0f}%" for k, v in ok.items()), f"all but MINOS+ {100 * (R & noM).sum() / R0.sum():.0f}%", f"all {100 * al.sum() / R0.sum():.0f}%", f"all + uB data {100 * both.sum() / R0.sum():.0f}%",
              f"| survivors testable by SBN: {100 * (con['SBN3'][both] > L3).mean() if both.any() else float('nan'):.0f}% (5%: {100 * (con['SBN3_5pc'][both] > L3).mean() if both.any() else float('nan'):.0f}%)")
    if n == "osc":
        a = C("dayabay_bugey_90_3p1"); s22 = lim(a, y, False); ue = np.where(np.isfinite(s22), (1 - np.sqrt(np.clip(1 - np.minimum(s22, 1), 0, 1))) / 2, SOL); mr = np.where(u[None, None] <= np.minimum(ue, SOL)[:, None, None], MB, np.inf).min(2)
        print(f"3+1 with reactor 90% as well: improvement {null[0] - M0 - mr[allok].min():.1f}; 2s kept {100 * ((mr < L2) & allok).sum() / (full < L2).sum():.0f}%, 3s {100 * ((mr < L3) & allok).sum() / (full < L3).sum():.0f}%")
    a = ax[c]; a.contourf(x, y, m, [0, L2, L3], colors=[BLUE, LIGHT]); a.contour(x, y, full, [L2], colors="k", linewidths=1.3, linestyles="--")
    tot = np.min(list(lims.values()), 0); yy = np.r_[y[0], y, y[-1]]; a.fill_betweenx(y, np.minimum(tot, x[-1]), x[-1], color="w", alpha=.62, lw=0, zorder=3); a.fill_betweenx(y, np.minimum(tot, x[-1]), x[-1], facecolor="none", edgecolor="#777777", hatch="///", lw=0, alpha=.45, zorder=3)
    for k, col, ls in (("MINOS+", MC, "-"), ("IceCube", IC, "-"), ("Super-K", KC, "-.")):
        v = lims[k]; g = np.isfinite(v) & (v < 2)
        if g.any(): a.plot(v[g], y[g], color=col, ls=ls, lw=2.6, zorder=4)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(x[0], x[-1]); a.set_ylim(y[0], y[-1]); a.set_title(t, fontsize=13); a.set_xlabel(r"$|U_{\mu4}|^2$")
    if cl == "90%": a.text(.012, 2.2e8, "MINOS+ is 90% CL\nin this panel", color=MC, ha="right", fontsize=9.5, zorder=5)
ax[0].set_ylabel(r"$\Delta m^2_{41}$ [eV$^2$]"); p = lambda q: r((0, 0), 1, 1, fc=q, ec="k", lw=.5)
f.legend([p(BLUE), p(LIGHT), ln([], [], color="k", ls="--"), r((0, 0), 1, 1, fc="w", ec="#777777", hatch="///"), ln([], [], color=MC, lw=2.6), ln([], [], color=IC, lw=2.6), ln([], [], color=KC, lw=2.6, ls="-.")],
         ["explains MiniBooNE, 2σ (|Ue4|² below the solar limit)", "explains MiniBooNE, 3σ (same)", "2σ region without the solar limit", "excluded by the νμ limits", "MINOS/MINOS+ (99% CL; 90% for Model II)", "IceCube (99% CL)", "Super-Kamiokande (99% CL)"], loc="lower center", ncol=4)
f.suptitle("MiniBooNE regions compared with limits from other experiments", weight="bold", fontsize=15); f.tight_layout(rect=(0, .09, 1, 1)); f.savefig("out_figures/7_external_limits.png", dpi=150, bbox_inches="tight")
