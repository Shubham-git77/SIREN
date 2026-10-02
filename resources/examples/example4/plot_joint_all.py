"""
Three-portal summary of the SBND+ICARUS joint sensitivity (BNB, 6.6e20 POT),
each panel overlaid with the MiniBooNE-preferred region from our own fit.

Reads output/joint/joint_<portal>_limits.npz and, for the MiniBooNE band,
  scalar/pseudo : output/fig4_quad_evisonly/brute_<portal>_chi2cube.npz
  vector        : output/fig4_quad_evisonly/vector_chi2grid.npz
Out: output/joint/joint_all_sensitivity.png
"""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
PORTALS = [
    ("scalar", r"Scalar ($\phi$ Dark Primakoff)", r"$m_{Z'}$ [MeV]",
     r"$g_\mu g_n \Lambda$  [MeV$^{-1}$]", (49.0, 2.2e-8)),
    ("pseudo", r"Pseudoscalar ($a$ Dark Primakoff)", r"$m_{Z'}$ [MeV]",
     r"$g_\mu g_n \Lambda$  [MeV$^{-1}$]", (85.0, 5.9e-7)),
    ("vector", r"Vector (double mediator)", r"$m_{V_2}$ [MeV]",
     r"$P=\epsilon_1\epsilon_2\alpha_D$", (200.0, 1.3e-7)),
]
fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))
for ax, (p, title, xlab, ylab, bench) in zip(axes, PORTALS):
    f = "output/joint/joint_%s_limits.npz" % p
    if not os.path.exists(f):
        ax.text(0.5, 0.5, "%s\nnot yet available" % p, ha="center", va="center",
                transform=ax.transAxes, fontsize=12, color="gray"); ax.set_title(title)
        continue
    L = np.load(f); m = L["mzp_MeV"]
    # MiniBooNE preferred region
    try:
        if p == "vector":
            z = np.load("output/fig4_quad_evisonly/vector_chi2grid.npz")
            mm = z["mv2_grid"] * 1e3; pp = 10.0 ** z["lgP_grid"]
            d = z["chi2"] - np.nanmin(z["chi2"])
        else:
            z = np.load("output/fig4_quad_evisonly/brute_%s_chi2cube.npz" % p)
            mm, pp = z["mzp_MeV"], z["prod"]
            d = z["prof_mZp_prod"] - np.nanmin(z["prof_mZp_prod"])
        ax.contourf(mm, pp, d.T, levels=[0, 2.30], colors=["#2E7D32"], alpha=0.45)
        ax.contourf(mm, pp, d.T, levels=[2.30, 5.99], colors=["#2E7D32"], alpha=0.18)
        ax.plot([], [], color="#2E7D32", lw=8, alpha=0.45, label="MiniBooNE 68% / 95%")
    except Exception as e:
        print("%s band unavailable: %s" % (p, e))
    for key, col, ls, lab in [("SBND_only", "#1565C0", "--", "SBND only"),
                              ("ICARUS_only", "#C62828", "-.", "ICARUS only"),
                              ("joint_shared_f", "#000000", "-", "SBND+ICARUS joint")]:
        if key in L.files:
            ax.plot(m, L[key], color=col, ls=ls, lw=2.2, label=lab + " (90% CL)")
    ax.plot(bench[0], bench[1], marker="*", ms=15, color="crimson", ls="none",
            label="Dutta-Kim Table I")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(xlab); ax.set_ylabel(ylab); ax.set_title(title, fontsize=11)
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8, loc="upper left")
    i = int(np.argmin(abs(m - bench[0])))
    print("%-7s at %.0f MeV: joint 90%% CL = %.3e | paper %.2e -> %s"
          % (p, m[i], L["joint_shared_f"][i], bench[1],
             "EXCLUDED" if bench[1] > L["joint_shared_f"][i] else "allowed"))
fig.suptitle("SBND + ICARUS joint sensitivity, BNB $6.6\\times10^{20}$ POT "
             "(Asimov; excluded above each curve)", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig("output/joint/joint_all_sensitivity.png", dpi=130)
print("wrote output/joint/joint_all_sensitivity.png")
