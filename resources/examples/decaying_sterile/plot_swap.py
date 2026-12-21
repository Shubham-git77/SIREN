"""Figures of swap_test.py -> out_figures/8_swap_table.png, 9_swap_likelihood.png, 10_swap_spectra.png.  usage: python plot_swap.py"""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11.5, "legend.fontsize": 10, "legend.frameon": False, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
R = json.load(open("out_swap/swap.json")); F, T, NUL = R["fits"], R["truths"], R["null"]; M = ["osc", "I", "II"]
NAME = {"osc": "3+1", "I": "Model I", "II": "Model II"}; COL = {"osc": "#d95f02", "I": "#2f78c4", "II": "#1b8a3a"}; STY = {"osc": "-", "I": "--", "II": "-."}
sig = lambda t, u, m, k="SBN3", c="lim": max(F[f"min|MB|{t}|{u}|{k}|{m}|{c}"][0], 0) ** .5

f, ax = plt.subplots(1, 2, figsize=(14, 5.6))
for a, u, t in zip(ax, (.02, .05), ("2% uncertainty per bin", "5% uncertainty per bin (cautious)")):
    V = np.array([[sig(i, u, m) for m in M] + [NUL[f"MB|{i}|{u}|SBN3"] ** .5] for i in M]); a.imshow(V, cmap="Blues", vmin=0, vmax=6, aspect="auto")
    for (i, j), v in np.ndenumerate(V):
        a.text(j, i, f"{v:.1f}σ", ha="center", va="center", fontsize=19, weight="bold", color="w" if v > 3.6 else "#222222")
        if (i, j) == (0, 2): a.text(j, i + .3, f"due to MINOS+ limit\n(without: {sig('osc', u, 'II', c='free'):.1f}σ)", ha="center", va="center", fontsize=9.5, color="w")
        if (i, j) == (0, 1): a.text(j, i + .3, "Model I at g = 0", ha="center", fontsize=9.5, color="#555555")
        if i == j: a.text(j, i + .3, "same model", ha="center", fontsize=9.5, color="#555555")
    a.set_xticks(range(4), [NAME[m] for m in M] + ["no sterile"]); a.set_yticks(range(3), [NAME[m] for m in M]); a.set_xlabel("model fitted to it"); a.set_title(t, fontsize=12.5); a.tick_params(length=0); a.axvline(2.5, color="w", lw=6)
ax[0].set_ylabel("model that is really true"); f.suptitle("Swap test: how well SBND + MicroBooNE + ICARUS reject the wrong model", weight="bold", fontsize=14.5); f.tight_layout(); f.savefig("out_figures/8_swap_table.png", dpi=150); plt.close(f)


def prof(kind, t, m, u=.02):
    p = f"{kind}|MB|{t}|{u}|SBN3|{m}|"; q = sorted((float(k[len(p):]), v[0]) for k, v in F.items() if k.startswith(p))
    b = F[f"min|MB|{t}|{u}|SBN3|{m}|lim"]; q = sorted(q + [(b[3 if kind == "um" else 4], b[0])]); return np.array(q).T


f, ax = plt.subplots(1, 4, figsize=(20, 5.6))
for i, t in enumerate(M):
    a = ax[i]
    for m in M:
        x, y = prof("um", t, m); a.plot(x, y, color=COL[m], ls=STY[m], lw=2.6, label=f"fit {NAME[m]}")
    a.axvline(T[f"MB|{t}"]["Um2"], color="#777777", ls=":", lw=1.6); a.set_xscale("log"); a.set_xlim(5e-4, .06); a.set_title(f"{NAME[t]} is true", fontsize=13); a.set_xlabel(r"$|U_{\mu4}|^2$ in the fitted model"); a.legend(loc="upper left" if t == "osc" else "upper right", frameon=True, framealpha=.95, edgecolor="none")
a = ax[3]
for t in M:
    x, y = prof("g", t, "I"); a.plot(x, y, color=COL[t], ls=STY[t], lw=2.6, label=f"{NAME[t]} is true")
a.axvline(T["MB|I"]["g"], color="#777777", ls=":", lw=1.6); a.set_xlim(0, 3.5); a.set_title("Model I fitted: how much decay?", fontsize=13); a.set_xlabel("decay coupling $g$ in the fit (0 = 3+1)"); a.legend(loc="upper right", frameon=True, framealpha=.95, edgecolor="none")
for a in ax:
    a.set_ylim(0, 25)
    for n in (1, 2, 3): a.axhline(n * n, color="#aaaaaa", lw=1, zorder=0); a.text(.015, n * n + .25, f"{n}σ", transform=a.get_yaxis_transform(), color="#666666", fontsize=10)
ax[0].set_ylabel(r"$\Delta\chi^2$ (0 = perfect imitation)"); f.suptitle("Likelihood curves, SBND + MicroBooNE + ICARUS, 2% per bin (dotted: true value)", weight="bold", fontsize=14.5); f.tight_layout(); f.savefig("out_figures/9_swap_likelihood.png", dpi=150); plt.close(f)

z = np.load("out_swap/swap_spectra.npz"); e = z["ebins"]; n = len(e) - 1; c = .5 * (e[1:] + e[:-1]); N0 = z["N0"]; w = np.diff(e)
f, ax = plt.subplots(3, 4, figsize=(19, 12), sharex=True)
for i, t in enumerate(M):
    for j, (d, o, nu) in enumerate((("SBND", 0, 0), ("SBND", 0, 1), ("ICARUS", 4 * n, 0), ("ICARUS", 4 * n, 1))):
        a = ax[i, j]; s = slice(o + nu * n, o + (nu + 1) * n); q = (lambda v: v[s] / N0[s]); y = q(z[f"true|MB|{t}"])
        a.errorbar(c, y, np.sqrt(z[f"true|MB|{t}"][s]) / N0[s], fmt="ko", ms=5, label="fake data (statistical error)", zorder=5)
        for m in M:
            if m != t: v = q(z[f"fit|MB|{t}|{m}"]); a.stairs(v, e, color=COL[m], ls=STY[m], lw=2.4, label=f"best {NAME[m]} imitation", baseline=None)
        a.axhline(1, color="#888888", lw=1); a.set_xlim(e[0], e[-1]); a.set_ylim((.89, 1.02) if nu else (.85, 1.5))
        if i == 0: a.set_title(f"{d}: " + (r"$\nu_\mu$ events" if nu else r"$\nu_e$-like events"), fontsize=13)
        if i == 2: a.set_xlabel("reconstructed energy [GeV]")
    ax[i, 0].set_ylabel(f"{NAME[t]} is true\nevents / no-sterile prediction"); ax[i, 0].legend(loc="upper right", fontsize=9.5)
f.suptitle("Fake data and the best imitation by the other models", weight="bold", fontsize=15); f.tight_layout(); f.savefig("out_figures/10_swap_spectra.png", dpi=130)

print("params of best fits (2%, SBN3): dm2, Ue2, Um2, g")
for n in ("MB", "joint"):
    for t in M:
        for m in M:
            for k in ("lim", "free"): b = F[f"min|{n}|{t}|0.02|SBN3|{m}|{k}"]; print(f"{n:5s} true {t:3s} fit {m:3s} {k:4s} D {b[0]:6.2f}", *("%.3g" % v for v in b[1:]))
for u in (.02, .05):
    for k in ("SBND", "ICARUS_BNB", "SBN3", "ALL"): print(u, k, {f"{t}->{m}": round(sig(t, u, m, k), 2) for t in M for m in M if m != t})
    for t in M: print("  g profile", u, t, np.round(prof("g", t, "I", u), 2).tolist())
