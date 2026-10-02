"""
Stitch the per-row cubes written by `MPHI_ONLY=<i> scan_brute_grid.py` back into
a single file with exactly the layout a serial run produces, so every existing
consumer (fig4_exclusion.py, the region plots) reads it unchanged.

Row files are output/brute_<portal>_row<NN>_chi2cube.npz, each holding a cube
with a length-1 m_phi axis. A missing row is left as NaN rather than silently
shrinking the grid -- np.nanmin over the m_phi axis then just profiles over the
rows that finished, and the row count is reported so a partial merge is obvious.

Run:  PORTAL=scalar /path/to/python merge_brute_rows.py
"""
import os, glob, re, sys
import numpy as np

PORTAL = os.environ.get("PORTAL", "scalar")
OUT = os.environ.get("SCAN_OUT", "output")
N_MPHI_FULL = int(os.environ.get("N_MPHI", "15"))

rows = sorted(glob.glob(os.path.join(OUT, "brute_%s_row*_chi2cube.npz" % PORTAL)))
if not rows:
    sys.exit("no row files matching brute_%s_row*_chi2cube.npz in %s" % (PORTAL, OUT))

# Take the grid axes and all m_phi-independent metadata from the first row; they
# are identical across rows by construction (same env, same script).
z0 = np.load(rows[0], allow_pickle=True)
mzp, prod = z0["mzp_MeV"], z0["prod"]
full_mphi = np.linspace(1e-3, 100e-3, N_MPHI_FULL) * 1e3   # MeV, the unsplit axis

CUBE = np.full((N_MPHI_FULL, len(mzp), len(prod)), np.nan)
EH = np.full((N_MPHI_FULL,) + z0["Ehist"].shape[1:], np.nan)
CS = np.full((N_MPHI_FULL,) + z0["cosshape"].shape[1:], np.nan)
C20 = np.full((N_MPHI_FULL,) + z0["cos20"].shape[1:], np.nan)

found = []
for f in rows:
    i = int(re.search(r"_row(\d+)_", os.path.basename(f)).group(1))
    z = np.load(f, allow_pickle=True)
    # Guard against a stale row file from a differently-shaped earlier run
    # quietly poisoning the merged cube.
    if z["chi2"].shape[1:] != CUBE.shape[1:]:
        print("  SKIP row %02d: shape %s != %s" % (i, z["chi2"].shape[1:], CUBE.shape[1:]))
        continue
    CUBE[i] = z["chi2"][0]; EH[i] = z["Ehist"][0]
    CS[i] = z["cosshape"][0]; C20[i] = z["cos20"][0]
    found.append(i)

prof = np.nanmin(CUBE, axis=0)
dest = os.path.join(OUT, "brute_%s_chi2cube.npz" % PORTAL)
np.savez(dest, chi2=CUBE, prof_mZp_prod=prof, Ehist=EH, cosshape=CS,
         cos20=C20, cos20_edges=z0["cos20_edges"], cos20_win=z0["cos20_win"],
         Ebins_GeV=z0["Ebins_GeV"], cos_edges=z0["cos_edges"],
         excess=z0["excess"], data_err=z0["data_err"], P_ref=z0["P_ref"],
         mphi_MeV=full_mphi, mzp_MeV=mzp, prod=prod)

print("merged %d/%d rows (%s) -> %s" % (len(found), N_MPHI_FULL, found, dest))
if np.all(np.isnan(CUBE)):
    sys.exit("ERROR: every cell is NaN")
k = np.unravel_index(np.nanargmin(CUBE), CUBE.shape)
print("BEST FIT: chi2=%.2f at m_phi=%.0f MeV, m_Zp=%.0f MeV, product=%.3e"
      % (CUBE[k], full_mphi[k[0]], mzp[k[1]], prod[k[2]]))
