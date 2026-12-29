"""Same observations and noise as the openpi JAX reference -> action cosine / error, and latency p50."""
import argparse, glob, json, os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy import Policy
ap = argparse.ArgumentParser(); ap.add_argument("--ref", required=True); ap.add_argument("--ckpt", default=os.path.expanduser("~/vla/ckpts/pi05_libero_bf16"))
ap.add_argument("--steps", type=int, default=10); ap.add_argument("--int8", action="store_true"); ap.add_argument("--out", default=""); a = ap.parse_args()
fs = sorted(glob.glob(a.ref + "/*.npz")); P = None; rows = []; lat = []; t0 = time.time()
for f in fs:
    d = np.load(f, allow_pickle=False); p = str(d["prompt"])
    if P is None: P = Policy(a.ckpt, a.steps, a.int8, prompt=p); print("load+capture s", round(time.time() - t0, 1), flush=True)
    P.set_prompt(p); act, ms = P.infer(d["image"], d["wrist"], d["noise"]); ref = np.asarray(d["actions"], np.float32); lat.append(ms)
    q = P.pipe.norm_stats["actions"]; s = (np.array(q["q99"]) - np.array(q["q01"]) + 1e-6)[:7] / 2; m = np.array(q["q01"])[:7]
    n1, n2 = (act - m) / s - 1, (ref - m) / s - 1
    rows.append(dict(f=os.path.basename(f), cos=float((act * ref).sum() / np.linalg.norm(act) / np.linalg.norm(ref)), cosn=float((n1 * n2).sum() / np.linalg.norm(n1) / np.linalg.norm(n2)), mae_n=float(np.abs(n1 - n2).mean()), max_n=float(np.abs(n1 - n2).max()), grip_flip=int((np.sign(act[:5, 6]) != np.sign(ref[:5, 6])).sum()), ms=ms))
g = lambda k: np.array([r[k] for r in rows])
S = dict(n=len(rows), steps=a.steps, int8=a.int8, cos_min=g("cos").min(), cos_med=np.median(g("cos")), cosn_min=g("cosn").min(), cosn_med=np.median(g("cosn")), mae_n=g("mae_n").mean(), max_n=g("max_n").max(), grip_flip=int(g("grip_flip").sum()), p50=np.median(lat), p95=np.percentile(lat, 95), min=min(lat))
S = {k: (round(float(v), 5) if not isinstance(v, (int, bool)) else v) for k, v in S.items()}; print(json.dumps(S))
if a.out: json.dump(dict(summary=S, rows=rows), open(a.out, "w"))
