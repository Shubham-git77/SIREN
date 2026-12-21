"""Multi-start re-minimisation of the comparison fits (single starts can stick: decay depends mostly on g^2 dm2).
usage: python refine_fits.py sbn | data      (data: HKZ_LOWE and OUT as in run_compare_data.sh)
Only ever replaces a stored minimum by a lower one; prints what moved.  Originals kept as *.single_start.json
"""
import os, sys, json, time, shutil, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault("MB_OSC_MISID", "0")
import numpy as np, multiprocessing as mp
NPROC = int(os.environ.get("NPROC", 55)); t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:.0f} s]", *a, flush=True)
ctx = mp.get_context("fork")


def load(f):
    b = f.replace(".json", ".single_start.json")
    if not os.path.exists(b): shutil.copy(f, b)
    return json.load(open(b))


def sbn():
    import compare_sbn as C
    f = "out_compare_sbn/compare_sbn.json"; R = load(f); C.init(); P = C.P
    C.W["wh"] = {n: C.whiten(P(**k)) for n, k in R["truths"].items()}; say("setup")
    jobs, key = [], []
    for n, u, k in itertools.product(R["truths"], C.UNC, ("SBN3", "ALL")):
        t = R["truths"][n]; pr = R["profile"]
        if t["model"] == "II": c0 = 3.0 ** 2 * 19; U = (max(t["Ue2"], 1e-3), t["Um2"])
        else: c0 = max(t.get("g", 0), .1) ** 2 * t["dm2"]; U = (t["Ue2"], t["Um2"])
        for g in C.G:
            st = [(c0 / g ** 2, *U)] + [(d, *U) for d in np.logspace(.7, 3.5, 6)]
            for h in C.G[np.abs(C.G - g) < .6]:
                q = pr[f"{n}|{u}|{k}|{h:g}|dec"]; st.append((q[1] * (h / g) ** 2, q[2], q[3]))
            for s in st:
                jobs.append((n, "I", g, u, k, 3., [(np.clip(s[0], 3.1, 9e3), s[1], s[2])])); key.append(f"{n}|{u}|{k}|{g:g}|dec")
        o = R["osc_fit"][n][f"{u}|{k}"]["free"]                                     # independent check of the 3+1 fit, dm2 continuous
        for s in [o[1:]] + [(d, *v) for d in np.logspace(-1.5, 3.7, 14) for v in (o[2:], (.02, .02))]:
            jobs.append((n, "osc", 0., u, k, 1e-3, [s])); key.append(f"{n}|{u}|{k}|osc")
    say("jobs", len(jobs))
    with ctx.Pool(NPROC) as p: r = p.map(C.prof_job, jobs, chunksize=1)
    say("fits"); B = {}
    for a, x in zip(key, r):
        if a not in B or x[0] < B[a][0]: B[a] = x
    for a, x in B.items():
        if a.endswith("|osc") and a.count("|") == 3:
            n, u, k, _ = a.split("|"); old = R["osc_fit"][n][f"{u}|{k}"]["free"]
            print(f"3+1 fit {a:28s} D {old[0]:6.2f} -> independent {x[0]:6.2f}  dm2 {old[1]:.3g} -> {x[1]:.3g}  U {x[2]:.3g} {x[3]:.3g}")
            R.setdefault("osc_fit_check", {})[a] = x
            if x[0] < old[0]: R["osc_fit"][n][f"{u}|{k}"]["free"] = list(x)
        elif x[0] < R["profile"][a][0]:
            if R["profile"][a][0] - x[0] > .1: print(f"profile {a:28s} {R['profile'][a][0]:6.2f} -> {x[0]:6.2f}")
            R["profile"][a] = x
    json.dump(R, open(f, "w"), indent=1); say("REFINE_SBN_DONE")


def data():
    import compare_data as C
    f = os.path.join(C.OUT, "compare_data.json"); R = load(f); C.init(); pr = R["profile"]; jobs = []
    for i, g in enumerate(C.G):
        for s, cap, (reg, lo, hi) in itertools.product(C.SETS, C.CAPS, (("osc", 10 ** -1.5, 3.), ("dec", 3., 1e4))):
            st = [(d, .02, .01) for d in ((.1, .3, 1.) if reg == "osc" else (8, 40, 300))]
            for j in (i - 1, i, i + 1):
                if 0 <= j < len(C.G):
                    q = pr[f"{s}|{cap}|I|{C.G[j]:g}|{reg}"]; st.append((q["dm2"], q["Ue2"], q["Um2"]))
                    if reg == "dec" and g > 0 and C.G[j] > 0 and j != i: st.append((q["dm2"] * (C.G[j] / g) ** 2, q["Ue2"], q["Um2"]))
            jobs += [("I", g, s, cap, lo, hi, x) for x in st]
    say("jobs", len(jobs))
    with ctx.Pool(NPROC) as p: r = p.map(C.polish, jobs, chunksize=1)
    say("fits")
    old = json.loads(json.dumps(pr))
    for (m, g, s, cap, c, dm, ue, um), j in zip(r, jobs):
        k = f"{s}|{cap}|I|{g:g}|{'osc' if j[5] <= 3 else 'dec'}"
        if c < pr[k]["chi2"]: pr[k] = dict(chi2=c, dm2=dm, Ue2=ue, Um2=um, g=float(g), model="I")
    for k, e in pr.items():
        if old[k]["chi2"] - e["chi2"] > .05: print(f"{k:24s} {old[k]['chi2']-R['null'][k.split('|')[0]]:7.2f} -> {e['chi2']-R['null'][k.split('|')[0]]:7.2f}  dm2 {e['dm2']:.3g}")
        e["MB"], e["uB"] = C.chis(C.P(e["model"], e["dm2"], e["Ue2"], e["Um2"], e["g"])).tolist()
    for s, cap in itertools.product(C.SETS, C.CAPS):
        c = [(k.split("|"), v) for k, v in pr.items() if k.startswith(f"{s}|{cap}|I|")]; mn = lambda t: min((v for k, v in c if t(k)), key=lambda v: v["chi2"]); b = R["best"][f"{s}|{cap}"]
        b["3+1"] = mn(lambda k: float(k[3]) == 0); b["I"] = mn(lambda k: True); b["I decay"] = mn(lambda k: float(k[3]) > 0 and k[4] == "dec")
        say(s, cap, {k: (round(v["chi2"] - R["null"][s], 2), *[float("%.3g" % v[q]) for q in ("g", "dm2", "Ue2", "Um2")]) for k, v in b.items()})
    for cap in C.CAPS:
        R[f"PGOF|{cap}"] = {m: R["best"][f"joint|{cap}"][m]["chi2"] - R["best"][f"MB|{cap}"][m]["chi2"] - R["best"][f"uB|{cap}"][m]["chi2"] for m in ("3+1", "I", "II")}
        say("PGOF", cap, R[f"PGOF|{cap}"])
    json.dump(R, open(f, "w"), indent=1); say("REFINE_DATA_DONE")


if __name__ == "__main__":
    {"sbn": sbn, "data": data}[sys.argv[1]]()
