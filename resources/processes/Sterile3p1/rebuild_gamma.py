"""Rebuild ONLY the LAr nc_gamma / numu_gamma responses (after a misID-cut change) and merge them into an existing
response file; every other tensor is copied unchanged.
Usage: python rebuild_gamma.py <genie lib dir> <old response npz> <new response npz>   (NPROC env)"""
import glob
import os
import sys
import multiprocessing as mp
import numpy as np
import genie_response as G

SEL = ("nc_gamma", "numu_gamma")


def one(a):
    flav, fn, seed = a
    rng = np.random.default_rng(seed)
    Ev, o = G._process(fn, flav, rng)
    res = {"N": np.histogram(Ev, G.E_EDGES)[0].astype(float)}
    for s in SEL:
        w, em, hd = o[s]
        sig = np.sqrt((0.15 ** 2) * np.maximum(em, 1e-3) + (0.30 ** 2) * np.maximum(hd, 0))
        Er = np.maximum(em + hd + rng.normal(size=len(em)) * sig, 0.0)
        res[s] = np.histogram2d(Ev, Er, bins=(G.E_EDGES, G.E_EDGES), weights=w)[0]
        res[s + "2"] = np.histogram2d(Ev, Er, bins=(G.E_EDGES, G.E_EDGES), weights=w * w)[0]
    return flav, res


if __name__ == "__main__":
    lib, old, new = sys.argv[1:4]
    jobs = [(f, fn, 1000 + i) for i, (f, fn) in enumerate(
        (f, fn) for f, ln in G.LIB_NAME.items() for fn in sorted(glob.glob(os.path.join(lib, f"{ln}_Ar40", "gntp.*.gst.root"))))]
    with mp.Pool(int(os.environ.get("NPROC", 12))) as pool:
        out = pool.map(one, jobs, chunksize=1)
    z = dict(np.load(old)); Ec = 0.5 * (G.E_EDGES[1:] + G.E_EDGES[:-1])
    for f in G.LIB_NAME:
        r = [x for g, x in out if g == f]; N = sum(x["N"] for x in r)
        sc = np.where(N > 0, G.sigma_tot(f, "Ar40", Ec) / np.maximum(N, 1), 0.0)[:, None]
        for s in SEL:
            k = f"{f}|Ar40|{s}"; a = z[k].sum()
            z[k] = sum(x[s] for x in r) * sc; z[k + "|err2"] = sum(x[s + "2"] for x in r) * sc ** 2
            print(k, "new/old", round(z[k].sum() / a, 3), flush=True)
    np.savez_compressed(new, **z)
