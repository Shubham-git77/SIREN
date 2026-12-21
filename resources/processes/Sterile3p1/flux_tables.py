"""dk2nu -> volume-averaged neutrino flux tables phi[flavour, E_nu, L] for each detector.

For every dk2nu decay entry and detector, `n_rep` points y are drawn uniformly inside the
fiducial volume and the neutrino is forced along y - x_decay (the standard dk2nu
calcEnuWgt construction for an isotropic rest-frame decay):

    E_nu = necm * em,   em = 1 / (gamma (1 - beta cos theta)),
    weight = nimpwt * em^2 / (4 pi L^2) / POT_file / n_rep          [nu / m^2 / POT]

Averaged over y this is the flux averaged over the fiducial volume, so

    rate(target j) = POT * V_fid * n_j * sum_cells phi(E, L) sigma_j(E)

and each cell keeps the TRUE baseline L from the parent's decay vertex to the interaction
point -- what the 3+1 probability needs (the BNB decay region is 50 m, NuMI's 675 m).

Parent four-momentum at decay: E = sqrt(p_decay^2 + m^2) (dk2nu `ppenergy` is the PRODUCTION
energy; see the 2026-10-08 dk2nu-decay-energy fix). Parents at rest (|p| = 0: kaon/muon
decay at rest) are kept with gamma = 1 (isotropic). Muon-polarisation corrections for mu
parents are NOT applied (dk2nu's calcEnuWgt does apply them; effect is O(10%) on the
mu-decay nu_e component only, which is ~10-15% of the BNB intrinsic nu_e).

Usage:  python flux_tables.py <dk2nu file> <beam BNB|NuMI> <out.npz> [det ...]
"""
import os
import sys
import time
import numpy as np
import uproot

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import detectors as D  # noqa: E402

PARENT_MASS = {211: 0.13957039, 321: 0.493677, 130: 0.497611, 13: 0.1056584, 310: 0.497611}
FLAVOURS = (14, -14, 12, -12)                      # table axis 0 order
E_EDGES = np.concatenate([np.arange(0.0, 5.0, 0.025), np.arange(5.0, 20.0001, 0.25)])
L_STEP = 1.0                                       # m
N_REP = {14: 2, -14: 2, 12: 20, -12: 20}           # oversample the rare nu_e entries


def _branches(t):
    names = ["ntype", "ptype", "vx", "vy", "vz", "pdpx", "pdpy", "pdpz", "necm", "nimpwt"]
    keys = {}
    for n in names:
        for k in ("dk2nu/decay/decay." + n, "decay." + n, "decay/decay." + n):
            if k in t.keys():
                keys[n] = k
                break
        else:
            raise KeyError(n)
    return keys


def build(fn, beam, dets, out, step=1_000_000, seed=7):
    rng = np.random.default_rng(seed)
    f = uproot.open(fn)
    pot = float(f["dkmetaTree"]["dkmeta/pots"].array(library="np").sum())
    t = f["dk2nuTree"]; keys = _branches(t)
    cfg = {d: D.get(d) for d in dets}
    for d, c in cfg.items():
        assert c["beam"] == beam, (d, c["beam"], beam)
    # L ranges: decay region of each beam is bounded; pad generously, trim at the end
    Lmax = {d: np.linalg.norm(c["volume"].sample(20000, rng), axis=1).max() + 5 for d, c in cfg.items()}
    L_EDGES = {d: np.arange(0.0, np.ceil(Lmax[d]) + L_STEP, L_STEP) for d in dets}
    H = {d: np.zeros((len(FLAVOURS), len(E_EDGES) - 1, len(L_EDGES[d]) - 1)) for d in dets}
    H2 = {d: np.zeros_like(H[d]) for d in dets}
    nent = 0; t0 = time.time()
    for a in t.iterate(list(keys.values()), step_size=step, library="np"):
        g = {n: a[k] for n, k in keys.items()}
        nt = g["ntype"].astype(int); pt = np.abs(g["ptype"].astype(int))
        ok = np.isin(nt, FLAVOURS) & np.isin(pt, list(PARENT_MASS))
        w = g["nimpwt"].astype(float); ec = g["necm"].astype(float)
        ok &= np.isfinite(w) & (w > 0) & (ec > 0)
        nt, pt, w, ec = nt[ok], pt[ok], w[ok], ec[ok]
        x = np.stack([g[c][ok] for c in ("vx", "vy", "vz")], 1).astype(float) / 100.0   # cm -> m
        q = np.stack([g[c][ok] for c in ("pdpx", "pdpy", "pdpz")], 1).astype(float)
        m = np.select([pt == p for p in PARENT_MASS], list(PARENT_MASS.values()))
        P = np.linalg.norm(q, axis=1); E = np.sqrt(P * P + m * m); gam = E / m; beta = P / E
        qhat = np.where(P[:, None] > 0, q / np.where(P > 0, P, 1)[:, None], 0.0)
        nent += len(nt)
        for fi, fl in enumerate(FLAVOURS):
            s = nt == fl
            if not s.any():
                continue
            nr = N_REP[fl]
            xs, qs, gs, bs, es, ws = (np.repeat(v[s], nr, axis=0) for v in (x, qhat, gam, beta, ec, w))
            for d, c in cfg.items():
                y = c["volume"].sample(len(xs), rng)
                r = y - xs; L = np.linalg.norm(r, axis=1); u = r / L[:, None]
                ct = (u * qs).sum(1)
                em = 1.0 / (gs * (1.0 - bs * ct))
                En = es * em
                wt = ws * em * em / (4 * np.pi * L * L) / pot / nr
                h, _, _ = np.histogram2d(En, L, bins=(E_EDGES, L_EDGES[d]), weights=wt)
                h2, _, _ = np.histogram2d(En, L, bins=(E_EDGES, L_EDGES[d]), weights=wt * wt)
                H[d][fi] += h; H2[d][fi] += h2
        print(f"  {nent:>10d} entries  {time.time() - t0:6.0f} s", flush=True)
    res = {"E_edges": E_EDGES, "flavours": np.array(FLAVOURS), "pot_file": pot, "source_file": os.path.basename(fn)}
    for d in dets:
        nz = np.flatnonzero(H[d].sum(axis=(0, 1)))
        lo, hi = nz.min(), nz.max() + 1
        res[d + "/phi"] = H[d][:, :, lo:hi]
        res[d + "/phi_err2"] = H2[d][:, :, lo:hi]
        res[d + "/L_edges"] = L_EDGES[d][lo:hi + 1]
        res[d + "/volume"] = cfg[d]["volume"].volume
        tot = H[d].sum(axis=(1, 2))
        print(f"{d}: flux per POT per m2 " + "  ".join(f"{fl}:{v:.3e}" for fl, v in zip(FLAVOURS, tot))
              + f"   L range {L_EDGES[d][lo]:.0f}-{L_EDGES[d][hi]:.0f} m")
    np.savez_compressed(out, **res)


if __name__ == "__main__":
    fn, beam, out = sys.argv[1:4]
    dets = sys.argv[4:] or [d for d, c in D.DETECTORS.items() if c["beam"] == beam]
    build(fn, beam, dets, out)
