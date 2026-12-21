"""Test: the paper's TOTAL is the correct one (decay factors kept), only its green (and salmon) layer was drawn from the undamped formula, and blue = total - green - salmon.
A: blue = decay.   B: blue = decay - (undamped - damped oscillation).   B2: also minus (undamped - damped) nu_e survival.   No fitted parameter."""
import os, numpy as np
os.environ["HKZ_LOWE"] = "clip"; os.environ["MB_OSC_MISID"] = "0"
import diag_hf_decay as D
np.set_printoptions(linewidth=230, suppress=True, precision=3)
Z = np.load("out_paper/fig2_check.npz"); T = {}
for k in ("hc", "hf"):
    n = np.load(f"out_paper/fig2_nodecay_{k}.npz")
    for q in ("MB", "uB"):
        a, u, p = n[q + "0"], n[q], Z[f"paper|{k}|{q}"]; dg, ds = u[2] - a[2], u[1] - a[1]
        V = {"A": u[3], "B": u[3] - dg, "B2": u[3] - dg - ds}; s = slice(0, None); hi = slice(2, None) if q == "MB" else slice(4, None)
        print(f"\n## {k} {q}   paper blue", p[3])
        for m, v in V.items(): print(f"  {m:3s} {'':14s}", v, "| rms all %.1f%%, above 0.4 GeV %.1f%%" % tuple(100 * np.sqrt(((v[x] - p[3][x]) ** 2).sum() / (p[3][x] ** 2).sum()) for x in (s, hi)), "| events %.1f vs %.1f" % tuple((x * (D.wM if q == "MB" else 100)).sum() for x in (v, p[3])))
        w = D.wM if q == "MB" else 100.; ok = p[4] > .01; sg = lambda h: h[1] + h[2] + h[3]; ps = p[4] - p[0]
        for lab, h in (("total, decay kept", a[:4].sum(0)), ("total, no decay  ", u[:4].sum(0))): print("  ", lab, "ours/paper-1 [%]", np.round(100 * (h / np.where(ok, p[4], 1) - 1)[ok], 1), "rms above 0.4 GeV %.1f" % (100 * np.sqrt((((h / np.where(ok, p[4], 1) - 1)[hi]) ** 2).mean())))
print("\nfirst MiniBooNE bins, B with other treatments of daughters below the grid")
for k in ("hc", "hf"):
    n = np.load(f"out_paper/fig2_nodecay_{k}.npz"); dg = n["MB"][2] - n["MB0"][2]; p = Z[f"paper|{k}|MB"][3]
    print(k, "paper                 ", p)
    for a in (("exact", .2, .1), ("exact", .2, .075), ("exact", .2, .05), ("exact", .15, .15), ("exact", .1, .1), ("exact", .1, .2), ("drop", .2, .1), ("exact", 0., .1)): v = D.blue(k, *a)[0] - dg; print(k, "%-5s E0=%.2f dE=%.3f" % a, v, "rms %.1f%%" % (100 * np.sqrt(((v - p) ** 2).sum() / (p ** 2).sum())))
