"""Offline sensitivity: action error of every precision config against BF16 with the same observation and noise."""
import glob, json, os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mp
from policy import Policy
ref, out, limit = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 9
P, M = mp.make(os.path.expanduser("~/vla/ckpts/pi05_libero_bf16")); fs = sorted(glob.glob(ref + "/*.npz"))[:limit]; D = [np.load(f) for f in fs]; D = [dict(p=str(d["prompt"]), i=d["image"], w=d["wrist"], n=d["noise"], a=np.asarray(d["actions"], np.float32)) for d in D]; D.sort(key=lambda d: d["p"])
q = P.pipe.norm_stats["actions"]; S = (np.array(q["q99"]) - np.array(q["q01"]) + 1e-6)[:7] / 2; m0 = np.array(q["q01"])[:7]; N = lambda a: (a - m0) / S - 1
def run(spec):
    M.set(spec); A = []
    for d in D: M.prompt(d["p"]); A.append(P.infer(d["i"], d["w"], d["n"])[0])
    return np.stack(A)
R = []; base = run({}); ref_a = np.stack([d["a"] for d in D])
def score(name, spec, A):
    x, y = N(A), N(base); e = np.abs(x - y); c = [(x[k] * y[k]).sum() / np.linalg.norm(x[k]) / np.linalg.norm(y[k]) for k in range(len(D))]
    r = dict(name=name, spec=spec, n=len(D), cos_med=float(np.median(c)), cos_p5=float(np.percentile(c, 5)), cos_min=float(min(c)), mae=float(e[:, :5].mean()), mae_arm=float(e[:, :5, :6].mean()), p95=float(np.percentile(e[:, :5, :6].mean((1, 2)), 95)), grip_flip=float((np.sign(A[:, :5, 6]) != np.sign(base[:, :5, 6])).mean() * 100))
    R.append(r); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True); json.dump(R, open(out, "w"))
score("BF16 vs JAX", {}, ref_a)
C = [("rerun BF16", {})]
C += [(f"W8A8 {'+'.join(c)}", dict(w8a8=c)) for c in (["vision"], ["vlm"], ["action"], ["vlm", "action"], ["vision", "vlm", "action"])]
C += [(f"W8A16 {c}", dict(wq={c: 8})) for c in ("vision", "vlm", "action")] + [(f"W4A16 {c}", dict(wq={c: 4})) for c in ("vision", "vlm", "action")] + [("W4A16 vlm+action", dict(wq={"vlm": 4, "action": 4})), ("W4A16 all", dict(wq={"vision": 4, "vlm": 4, "action": 4}))]
C += [(f"KV INT{b}", dict(kv=b)) for b in (8, 4)] + [("KV INT4 K only", dict(kv=4, kv_part="k")), ("KV INT4 V only", dict(kv=4, kv_part="v")), ("KV INT3", dict(kv=3)), ("KV INT2", dict(kv=2))]
E, L = list(range(5)), list(range(5, 10))
C += [("action W8A8 early 0-4", dict(steps_int8=E)), ("action W8A8 late 5-9", dict(steps_int8=L)), ("action W4A16 early 0-4", dict(steps_wq=dict(bits=4, steps=E))), ("action W4A16 late 5-9", dict(steps_wq=dict(bits=4, steps=L)))]
C += [(f"action W8A8 only step {s}", dict(steps_int8=[s])) for s in range(10)] + [(f"action W4A16 only step {s}", dict(steps_wq=dict(bits=4, steps=[s]))) for s in range(10)]
for n, s in C: t = time.time(); A = run(s); score(n, s, A)
print("EXP4_OK", len(R))
