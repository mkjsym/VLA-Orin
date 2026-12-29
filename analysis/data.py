"""Loads every measured number from results/. Run directly for a table of the closed-loop runs."""
import glob, json, math, os, numpy as np
R = os.path.dirname(os.path.abspath(__file__)) + "/../results"; J = lambda f: json.load(open(f)); B = R + "/board"
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / 2 / n) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d; return 100 * (c - h), 100 * (c + h)
def arm(name):
    r = {}
    for f in glob.glob(f"{R}/{name}/t*.jsonl"):
        for l in open(f):
            if l.strip(): x = json.loads(l); r[(x["task"], x["ep"])] = x
    return r
def mcnemar(a, b):
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)
def summary(name, base=None):
    r = arm(name)
    if not r: return None
    k, n = sum(x["success"] for x in r.values()), len(r); s = dict(k=k, n=n, ci=wilson(k, n), steps=np.mean([x["steps"] for x in r.values()]), replans=np.mean([x["replans"] for x in r.values()]))
    if base:
        q = arm(base); c = [z for z in r if z in q]; s["lose"] = sum(q[z]["success"] and not r[z]["success"] for z in c); s["win"] = sum(r[z]["success"] and not q[z]["success"] for z in c); s["p"] = mcnemar(s["lose"], s["win"])
    return s
def load():
    V = dict(power={}, parity={}, cl={})
    for t in ("bf16_s10", "bf16_s8", "bf16_s5", "bf16_s3", "bf16_s1", "int8_s10", "int8_s1"): d = J(f"{B}/exp1/power_{t}.json"); V["power"][t] = {x["phase"]: x for x in d["rows"]}
    for f in glob.glob(B + "/parity_*.json"): V["parity"][os.path.basename(f)[7:-5]] = J(f)["summary"]
    V["nsys"], V["nsysg"] = J(B + "/nsys_nograph.json"), J(B + "/nsys_graph.json")
    for f in sorted(glob.glob(R + "/*/t0.jsonl")):
        n = os.path.basename(os.path.dirname(f)); b = "l10_bf16_s10" if n.startswith("l10_") else "cl_bf16_s10"; V["cl"][n] = summary(n, b)
    for k, f in (("e3", B + "/exp3.json"), ("e4", B + "/exp4.json"), ("mem", B + "/mem.json"), ("vis8", B + "/stages_vis8.json"), ("visbf", B + "/stages_q_int8.json")): V[k] = J(f) if os.path.exists(f) else None
    return V
if __name__ == "__main__":
    V = load()
    for n, s in V["cl"].items(): print(f"{n:26s} {s['k']}/{s['n']} CI {s['ci'][0]:.1f}-{s['ci'][1]:.1f} lose/win {s['lose']}/{s['win']} p {s['p']:.3f} steps {s['steps']:.0f} replans {s['replans']:.1f}")
