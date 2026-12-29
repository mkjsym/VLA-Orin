"""Prints the temporal-redundancy statistics (experiment 3) from results/board/exp3.json."""
import json, numpy as np, os
d = json.load(open(os.path.dirname(os.path.abspath(__file__)) + "/../results/board/exp3.json")); L, R, S = d["layers"], d["rows"], d["sel"]; m = lambda k, f="rel": float(np.mean(L[k][f]))
def rank(x): x = np.asarray(x, float); o = x.argsort(); r = np.empty(len(x)); r[o] = np.arange(len(x)); return r
sp = lambda a, b: float(np.corrcoef(rank(a), rank(b))[0, 1])
print("rows", len(R), "sel", len(S), "episodes", len({(r["task"], r["ep"]) for r in R}))
for k in ("vis", "K", "V"):
    for v in ("agent", "wrist", "text"):
        if f"{k}|5|{v}|all" not in L: continue
        print(k, v, "rel", {D: round(m(f"{k}|{D}|{v}|all"), 3) for D in (1, 2, 5, 10)}, "cos", {D: round(m(f"{k}|{D}|{v}|all", "cos"), 3) for D in (1, 5, 10)}, "f.99", round(m(f"{k}|5|{v}|all", "f0.99"), 3), "f.95", round(m(f"{k}|5|{v}|all", "f0.95"), 3), "d1 f.99", round(m(f"{k}|1|{v}|all", "f0.99"), 3), "other", round(m(f"{k}|other_task|{v}|all"), 3) if f"{k}|other_task|{v}|all" in L else None, "state", {s: round(m(f"{k}|5|{v}|{s}"), 3) for s in ("grasp", "move", "idle") if f"{k}|5|{v}|{s}" in L})
for k in ("vis|5|agent|all", "K|5|agent|all", "V|5|agent|all", "vis|5|wrist|all", "V|5|wrist|all"): v = L[k]["rel"]; print(k, "first %.2f max %.2f@%d last %.2f" % (v[0], max(v), int(np.argmax(v)), v[-1]))
for D in (1, 2, 5):
    r = [x for x in R if x["D"] == D]; print("D", D, "n", len(r), {k: (round(sp([x[k] for x in r], [x["act_arm"] for x in r]), 2), round(sp([x[k] for x in r], [x["act_repeat"] for x in r]), 2)) for k in ("px_agent", "px_wrist", "vis_agent", "vis_wrist", "K_agent", "V_agent", "V_wrist", "speed")}, "still", round(np.mean([x["px_still"] for x in r]), 3))
    # per-episode correlation, to keep between-episode differences out
    ep = {}
    for x in r: ep.setdefault((x["task"], x["ep"]), []).append(x)
    print("   within-episode median", {k: (round(float(np.median([sp([x[k] for x in e], [x["act_arm"] for x in e]) for e in ep.values()])), 2), round(float(np.median([sp([x[k] for x in e], [x["act_repeat"] for x in e]) for e in ep.values()])), 2)) for k in ("px_agent", "px_wrist", "vis_wrist", "V_wrist")})
for s in ("grasp", "move", "idle"):
    r = [x for x in R if x["D"] == 5 and x["state"] == s]; print(s, len(r), "act_arm", round(np.mean([x["act_arm"] for x in r]), 4), "repeat", round(np.mean([x["act_repeat"] for x in r]), 4), "flip", round(np.mean([x["act_flip"] for x in r]), 3), "px_still", round(np.mean([x["px_still"] for x in r]), 3))
av = lambda k, q=S: float(np.mean([x[k] for x in q]))
print("cont", round(av("cont"), 4), "rep", round(av("rep"), 4), "cont_flip", round(av("cont_flip"), 3))
for nm in ("pixel", "feature", "random"): print(nm, {f: (round(av(f"{nm}_{f}"), 4), round(av(f"{nm}_{f}_flip") * 100, 1)) for f in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9) if f"{nm}_{f}" in S[0]})
for s in ("grasp", "move", "idle"):
    q = [x for x in S if x["state"] == s]; print(s, len(q), {f: (round(av(f"feature_{f}" if f else "pixel_0.0", q), 4), round(av((f"feature_{f}" if f else "pixel_0.0") + "_flip", q) * 100, 1)) for f in (0.0, 0.25, 0.5, 0.75, 0.9)})
