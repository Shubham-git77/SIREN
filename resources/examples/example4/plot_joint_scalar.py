"""
SBND + ICARUS joint-fit sensitivity to the scalar Dark Primakoff, against the
MiniBooNE-preferred region.

Reads  output/joint/joint_scalar_limits.npz          (joint_fit_scalar.py)
       output/fig4_quad_evisonly/brute_scalar_chi2cube.npz  (MiniBooNE fit,
                                                     quad errors, E_vis only)
Out    output/joint/joint_scalar_sensitivity.png
"""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
L = np.load("output/joint/joint_scalar_limits.npz")
m = L["mzp_MeV"]

fig, ax = plt.subplots(figsize=(7.6, 5.6))

# --- MiniBooNE preferred band (68%/95%, profiled over m_phi) -----------------
try:
    z = np.load("output/fig4_quad_evisonly/brute_scalar_chi2cube.npz")
    mm, pp = z["mzp_MeV"], z["prod"]
    prof = z["prof_mZp_prod"]
    d = prof - np.nanmin(prof)
    ax.contourf(mm, pp, d.T, levels=[0, 2.30], colors=["#2E7D32"], alpha=0.45)
    ax.contourf(mm, pp, d.T, levels=[2.30, 5.99], colors=["#2E7D32"], alpha=0.20)
    ax.plot([], [], color="#2E7D32", lw=8, alpha=0.45, label="MiniBooNE 68% / 95%")
except Exception as e:
    print("MiniBooNE band unavailable:", e)

# --- SBN sensitivity curves --------------------------------------------------
sty = [("SBND_only",        "#1565C0", "--", "SBND only"),
       ("ICARUS_only",      "#C62828", "-.", "ICARUS only"),
       ("joint_shared_f",   "#000000", "-",  "SBND + ICARUS joint")]
for key, col, ls, lab in sty:
    if key in L.files:
        ax.plot(m, L[key], color=col, ls=ls, lw=2.2, label=lab + " (90% CL)")
if "joint_uncorr_f" in L.files:
    ax.plot(m, L["joint_uncorr_f"], color="gray", ls=":", lw=1.6,
            label="joint, correlation ignored (too strong)")

ax.plot(49.0, 2.2e-8, marker="*", ms=16, color="crimson", ls="none",
        label="Dutta-Kim Table I (49 MeV, 2.2e-8)")

ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"$m_{Z'}$ [MeV]")
ax.set_ylabel(r"$g_\mu g_n \Lambda$  [MeV$^{-1}$]")
ax.set_title("Scalar Dark Primakoff: SBND+ICARUS joint sensitivity (BNB, $6.6\\times10^{20}$ POT)\n"
             "excluded above each curve", fontsize=11)
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8.5, loc="upper left")
fig.tight_layout()
fig.savefig("output/joint/joint_scalar_sensitivity.png", dpi=130)
print("wrote output/joint/joint_scalar_sensitivity.png")

# --- the headline question ---------------------------------------------------
i49 = int(np.argmin(abs(m - 49.0)))
print("\nAt the Dutta-Kim benchmark m_Z' = %.1f MeV:" % m[i49])
print("  paper coupling                 = 2.200e-08")
for key, _, _, lab in sty:
    if key in L.files:
        print("  %-22s 90%% CL  = %.3e   -> paper point %s"
              % (lab, L[key][i49],
                 "EXCLUDED" if 2.2e-8 > L[key][i49] else "allowed"))
