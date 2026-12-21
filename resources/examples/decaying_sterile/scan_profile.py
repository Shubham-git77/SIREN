"""chi2(|Umu4|^2, dm2, |Ue4|^2) cubes for 3+1, Model I and Model II, so |Ue4|^2 can be fitted at each plane point.
Spectra are computed at Chebyshev nodes in sqrt(Ue2) on [0, UMAX] and interpolated (they are smooth in Ue2); chi2 is then
evaluated on a dense Ue2 grid.  usage: NPROC=55 python scan_profile.py [test]      output out_profile/cube_<model>.npz
"""
import os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("MB_OSC_MISID", "0"); os.environ.setdefault("HKZ_LOWE", "clip")
import numpy as np, multiprocessing as mp
import hkz, mb_fit, ub_fit, sensitivity as SE
P = hkz.Params; OUT = "out_profile"; os.makedirs(OUT, exist_ok=True); NPROC = int(os.environ.get("NPROC", 55))
UMAX, NN = 0.5, int(os.environ.get("NN", 35)); T = .5 * (1 - np.cos(np.pi * np.arange(NN) / (NN - 1))); NODES = UMAX * T ** 2
U = np.r_[0, np.logspace(-4.5, np.log10(UMAX), 150)]
w = (-1.) ** np.arange(NN); w[[0, -1]] *= .5
d = np.sqrt(U / UMAX)[:, None] - T; hit = np.abs(d) < 1e-13; B = w / np.where(hit, 1, d); B /= B.sum(1, keepdims=True)
B[hit.any(1)] = hit[hit.any(1)]
D3 = ["SBND", "MicroBooNE", "ICARUS_BNB"]; KEYS = ["MB", "uB", "SBND", "ICARUS_BNB", "SBN3", "SBN3_5pc"]
MODELS = {"osc": ("I", 0., (.05, 2e4)), "I": ("I", 2.5, (.05, 2e4)), "II": ("II", 1e-3, (1e4, 1e9))}
X = np.logspace(np.log10(2e-4), np.log10(.25), 51); W = {}


def init():
    W["mb"], W["ub"], s = hkz.MiniBooNE(), hkz.MicroBooNE(), hkz.SBN(D3); W["s"] = s
    n = 2 * (len(s.dets["SBND"].ebins) - 1); N = s.N0 + np.concatenate([np.r_[SE.external(q, s.dets[q]), np.zeros(n // 2)] for q in D3])
    C5 = s.C + np.diag((.05 ** 2 - SE.SYS["uncorr"] ** 2) * N ** 2)
    W["sbn"] = {"SBND": (slice(0, n), s.C), "ICARUS_BNB": (slice(2 * n, 3 * n), s.C), "SBN3": (slice(0, 3 * n), s.C), "SBN3_5pc": (slice(0, 3 * n), C5)}
    W["sbn"] = {k: (i, np.linalg.inv(C[i, i])) for k, (i, C) in W["sbn"].items()}


def chi_mb(q):                                            # q: (n, 2 modes x (app, bkg, numu, mcvar))
    b = W["mb"].base; ne, nm = mb_fit.NE, mb_fit.NM; m = 3 * ne + nm; h = q.reshape(len(q), 2, m)
    pr = h[:, :, :2 * ne + nm].reshape(len(q), -1); M = b.F * pr[:, :, None] * pr[:, None, :]
    for k in (0, 1):
        i = k * (2 * ne + nm) + np.arange(ne); M[:, i, i] += h[:, k, :ne] + (h[:, k, 2 * ne + nm:] if mb_fit.MCSTAT else 0.)
    Mc = b.K @ M @ b.K.T; r = b.D - pr @ b.K.T
    return np.einsum("ij,ij->i", r, np.linalg.solve(Mc, r[..., None])[..., 0]) + (np.linalg.slogdet(Mc)[1] if b.logdet else 0.)


def chi_ub(q):
    ub = W["ub"]; r = ub.D - q; C = ub.F * q[:, :, None] * q[:, None, :]; i = np.arange(q.shape[1]); C[:, i, i] += ub_fit.cnp_stat(ub.D, q)
    return np.einsum("ij,ij->i", r, np.linalg.solve(C, r[..., None])[..., 0])


def spectra(p):
    return (np.concatenate([np.concatenate(md.pieces(p)) for md in W["mb"].modes]), W["ub"].predict(p), np.concatenate([SE.samples(W["s"].pred(k, p)) for k in D3]))


def point(a):
    name, x, y = a; model, g, _ = MODELS[name]
    a, b, c = (B @ np.array(v) for v in zip(*[spectra(P(model, y, u, x, g)) for u in NODES])); r = c - W["s"].N0
    a = np.maximum(a, 0); b = np.maximum(b, 0)
    return [chi_mb(a), chi_ub(b)] + [np.einsum("ij,jk,ik->i", r[:, i], Ci, r[:, i]) for i, Ci in W["sbn"].values()]


if __name__ == "__main__":
    t0 = time.time(); init(); print(f"{time.time() - t0:.0f} s init", flush=True)
    if sys.argv[1:] == ["test"]:                          # interpolated against direct evaluation
        for name, x, y in (("osc", .02, 60.), ("I", .006, 20.), ("I", .002, 5e3), ("I", .0005, 2e4), ("I", .05, 2e4), ("II", .02, 1e6)):
            t = time.time(); r = point((name, x, y)); t = time.time() - t; model, g, _ = MODELS[name]
            for j in (0, 60, 105, 135, 149):
                p = P(model, y, U[j], x, g); dr = [W["mb"].chi2(p), W["ub"].chi2(p), W["s"].chi2(p)]
                print(name, x, y, f"Ue2 {U[j]:.2g} ({t:.1f} s)", "interp-direct MB %.1e uB %.1e SBN3 %.1e" % tuple(np.array([r[0][j], r[1][j], r[4][j]]) - dr), "of %.1f %.1f %.1f" % tuple(dr), flush=True)
        sys.exit()
    p0 = P("osc", 1., 0., 0.); nulls = [W["mb"].chi2(p0), W["ub"].chi2(p0), 0, 0, 0, 0]
    with mp.get_context("fork").Pool(NPROC) as pool:
        for name, (_, _, (lo, hi)) in MODELS.items():
            Y = np.logspace(np.log10(lo), np.log10(hi), 51); r = np.array(pool.map(point, [(name, x, y) for y in Y for x in X], chunksize=4), dtype=np.float32)
            np.savez_compressed(f"{OUT}/cube_{name}.npz", x=X, y=Y, u=U, nulls=nulls, keys=KEYS, chi2=r.reshape(51, 51, len(KEYS), len(U))); print(f"{time.time() - t0:.0f} s {name}", flush=True)
    print("PROFILE_DONE", flush=True)
