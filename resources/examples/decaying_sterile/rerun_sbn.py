"""Recompute every SBND / MicroBooNE / ICARUS Asimov term after the 2026-12-21 fixes and write <dir>_v2 copies of the
scans and table1.json (MiniBooNE and MicroBooNE DATA chi2 are independent of those fixes and are carried over).
usage: python rerun_sbn.py out out_clip out_paper        (NPROC env)"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, multiprocessing as mp
import scan, hkz, table1
DIRS = sys.argv[1:]; SETS = scan.SBN_SETS; _S = {}
def _init(): _S.update({k: hkz.SBN(v) for k, v in SETS.items()})
def _chi2s(p):
    """chi2 of every set, evaluating each detector once."""
    r = {}
    for s in _S.values():
        i = 0
        for d in s.names:
            n = 2 * (len(s.dets[d].ebins) - 1)
            if d not in r:
                r[d] = s.SE.samples(s.pred(d, p)) - s.N0[i:i + n]
            i += n
    out = []
    for s in _S.values():
        v = np.concatenate([r[d] for d in s.names]); out.append(float(v @ s.Ci @ v))
    return out
def _row(a):
    plane, j = a; P = scan.PLANES[plane]; r = np.full((len(SETS), len(P["x"])), np.nan)
    for i, x in enumerate(P["x"]):
        p = P["make"](x, P["y"][j])
        if p.Ue2 + p.Um2 <= 1:
            r[:, i] = _chi2s(p)
    return r
t0 = time.time()
jobs = [(pl, j) for pl in scan.PLANES for j in range(scan.NY)]
with mp.get_context("fork").Pool(int(os.environ.get("NPROC", 55)), _init) as pool:
    rows = []
    for i, r in enumerate(pool.imap(_row, jobs, chunksize=1)):
        rows.append(r)
        if i % 51 == 50: print(f"{i + 1}/{len(jobs)} rows {time.time() - t0:.0f} s", flush=True)
new = {pl: np.array([r for (q, _), r in zip(jobs, rows) if q == pl]) for pl in scan.PLANES}      # (ny, set, nx)
for d in DIRS:
    o = d + "_v2"; os.makedirs(o, exist_ok=True)
    for pl in scan.PLANES:
        z = dict(np.load(os.path.join(d, f"scan_{pl}.npz"), allow_pickle=True))
        assert z["MB"].shape == (scan.NY, scan.NX) and np.allclose(z["x"], scan.PLANES[pl]["x"]), pl
        for i, k in enumerate(SETS):
            z[k] = new[pl][:, i]
        np.savez_compressed(os.path.join(o, f"scan_{pl}.npz"), **z)
print(f"scans {time.time() - t0:.0f} s", flush=True)
var = {}
import sensitivity as SE
for u in (0.0, 0.02, 0.05):
    SE.SYS["uncorr"] = u; var[u] = {k: hkz.SBN(v) for k, v in SETS.items()}
for d in DIRS:
    R = json.load(open(os.path.join(d, "table1.json")))
    for n, (model, *_r) in table1.SCEN.items():
        for tag in ("paper_point", "MB"):
            p = table1.mk(model, R[n][tag]["params"] if tag == "paper_point" else R[n][tag]["best"])
            R[n][tag]["sbn_asimov_chi2"] = {k: s.chi2(p) for k, s in var[0.02].items()}
            R[n][tag]["sbn_asimov_chi2_by_uncorr"] = {str(u): {k: s.chi2(p) for k, s in S.items()} for u, S in var.items()}
    json.dump(R, open(os.path.join(d + "_v2", "table1.json"), "w"), indent=1, default=float)
    for tag in ("paper_point", "MB"):
        print(d, tag)
        for n in table1.SCEN:
            q = R[n][tag]["sbn_asimov_chi2_by_uncorr"]; print(f"  {n:9s}", {u: {k: round(x, 1) for k, x in v.items()} for u, v in q.items()})
print("RERUN_DONE")
