"""
Build a CONSISTENT fig4 input set: quad errors, E_vis only, all three portals.

WHY: fig4_exclusion.py reads `chi2` (vector) and `prof_mZp_prod` (brute), and
both are written by their scans under ERR_MODE=stat with the cos-theta template
INCLUDED. Three panels built from different likelihoods cannot be shown side by
side, and the template is circular besides -- it is a pixel-extracted shape of
the DUTTA-KIM paper's own Fig. 2 signal band carrying an invented error, worth
257 chi2 units of spread against 29 from the real E_vis data on the vector grid
(145 vs 61 on the brute grid).

NOTHING IS RE-SIMULATED. The E_vis chi2 is exactly quadratic in x=(P/P_ref)^2,
    chi2(x) = sum_b (e_b - x h_b)^2 / sig_b^2        (e = excess, h = Ehist)
so with the per-bin predictions h stored in every cube, any error model is a
closed-form re-evaluation. Same argument as rederive_regions.py, which does this
for the brute cubes but emits only a PNG, not a cube fig4 can read.

Errors: miniboone_data.errors("quad") = stat + MiniBooNE background systematics
in quadrature, which is what Dutta-Kim state they did (arXiv:2110.11944 p.3).

Writes output/fig4_quad_evisonly/{vector_chi2grid,brute_scalar_chi2cube,
brute_pseudo_chi2cube}.npz with the SAME key names the scans use, so fig4 reads
them unchanged via SCAN_OUT.

Run:  /home/shubham/siren_venv/bin/python build_fig4_inputs.py
      SCAN_OUT=output/fig4_quad_evisonly /home/shubham/siren_venv/bin/python fig4_exclusion.py
"""
import os, importlib.util, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
DEST = os.environ.get("DEST", "output/fig4_quad_evisonly")
BRUTE_SRC = os.environ.get("BRUTE_SRC", "output/brute_2026-09-20")
VEC_SRC = os.environ.get("VEC_SRC", "output/vector_chi2grid.npz")
os.makedirs(DEST, exist_ok=True)

_s = importlib.util.spec_from_file_location("mb", "miniboone_data.py")
MB = importlib.util.module_from_spec(_s); sys.modules["mb"] = MB; _s.loader.exec_module(MB)
SIG = MB.errors("quad"); W = 1.0 / SIG ** 2
EXCESS = MB.EXCESS

def chi2_from_hist(h, x):
    """chi2 over the last axis of h, for scale factors x. h[..., nbins], x[nP]."""
    pred = h[..., None, :] * x[:, None]          # [..., nP, nbins]
    return np.sum((EXCESS - pred) ** 2 * W, axis=-1)

# ---- vector: chi2 over (m_V2, log10 P), E_vis only ----
z = np.load(VEC_SRC)
A = (10.0 ** z["lgP_grid"] / float(z["P0"])) ** 2
chi2_v = chi2_from_hist(z["EHIST"], A)
out = {k: z[k] for k in z.files}
out["chi2"] = chi2_v
out["chi2_cos"] = np.zeros_like(z["chi2_cos"])
out["err_mode"] = "quad"; out["cos_weight"] = "off"
np.savez(os.path.join(DEST, "vector_chi2grid.npz"), **out)
i = np.unravel_index(np.argmin(chi2_v), chi2_v.shape)
print("vector: chi2_min=%.2f at m_V2=%.1f MeV, P=%.3e"
      % (chi2_v[i], z["mv2_grid"][i[0]] * 1e3, 10 ** z["lgP_grid"][i[1]]))

# ---- brute: chi2 cube over (m_phi, m_Zp, product), E_vis only ----
for portal in ("scalar", "pseudo"):
    f = os.path.join(BRUTE_SRC, "brute_%s_chi2cube.npz" % portal)
    z = np.load(f)
    x = (z["prod"] / float(z["P_ref"])) ** 2
    cube = chi2_from_hist(z["Ehist"], x)          # (m_phi, m_Zp, nP)
    prof = np.nanmin(cube, axis=0)
    out = {k: z[k] for k in z.files}
    out["chi2"] = cube; out["prof_mZp_prod"] = prof
    np.savez(os.path.join(DEST, "brute_%s_chi2cube.npz" % portal), **out)
    k = np.unravel_index(np.nanargmin(cube), cube.shape)
    edge = ""
    if k[1] in (0, cube.shape[1] - 1): edge += "  [m_Zp ON EDGE]"
    if k[0] in (0, cube.shape[0] - 1): edge += "  [m_phi ON EDGE]"
    print("%s: chi2_min=%.2f at m_phi=%.0f MeV, m_Zp=%.0f MeV, product=%.3e%s"
          % (portal, cube[k], z["mphi_MeV"][k[0]], z["mzp_MeV"][k[1]], z["prod"][k[2]], edge))
print("wrote -> %s" % DEST)
