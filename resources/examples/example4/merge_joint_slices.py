"""Stitch M_SLICE response files into one full-grid response.

Each slice file holds rate_over_p2 for MGRID[i0:i1] plus slice_idx and the full
mass axis, so the merged file is reconstructed on the common axis. A missing
slice is left NaN rather than silently shrinking the grid.

Run: PORTAL=vector DET=ICARUS python merge_joint_slices.py
"""
import os, glob, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
P = os.environ.get("PORTAL", "vector"); D = os.environ.get("DET", "ICARUS")
fs = sorted(glob.glob("output/joint/response_%s_%s_s*_*.npz" % (P, D)))
if not fs: sys.exit("no slice files for %s %s" % (P, D))
z0 = np.load(fs[0]); full = z0["mass_full"]; n = int(z0["n_full"])
R = np.full(n, np.nan); N = np.full(n, np.nan); got = []
for f in fs:
    z = np.load(f); i0, i1 = (int(x) for x in z["slice_idx"])
    R[i0:i1] = z["rate_over_p2"]; N[i0:i1] = z["N_at_product_ref"]
    got += list(range(i0, i1))
miss = [i for i in range(n) if i not in got]
out = "output/joint/response_%s_%s.npz" % (P, D)
np.savez(out, mass_GeV=full, rate_over_p2=R, N_at_product_ref=N,
         product_ref=z0["product_ref"], pot=z0["pot"], eff=z0["eff"],
         window_GeV=z0["window_GeV"], n_dec=z0["n_dec"], portal=P)
print("merged %d/%d masses from %d slices -> %s" % (n - len(miss), n, len(fs), out))
if miss: print("  MISSING indices:", miss)
