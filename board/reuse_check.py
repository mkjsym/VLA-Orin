"""Does a decoder-only pass on a stale prefix KV react to a new observation? Compare chunk(obs_k) with decoder-only output while obs_{k+1} is given."""
import glob, os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy import Policy
fs = sorted(glob.glob(os.path.expanduser("~/vla/results/ref50/*.npz")))
by = {}
for f in fs:
    s = list(map(int, os.path.basename(f)[:-4].split("_"))); by.setdefault(s[1], []).append((s[3], f))
P = None; out = []
for t, v in by.items():
    v.sort(); d0, d1 = np.load(v[1][1]), np.load(v[2][1]); p = str(d0["prompt"])
    if P is None: P = Policy(os.path.expanduser("~/vla/ckpts/pi05_libero_bf16"), 10, False, prompt=p)
    P.set_prompt(p); n = d0["noise"]; m = np.random.default_rng(5).standard_normal((10, 32)).astype(np.float32)
    a0, _ = P.infer(d0["image"], d0["wrist"], n)
    r_same, _ = P.infer(d1["image"], d1["wrist"], n, reuse=True)      # new images, old KV, same noise
    r_new, _ = P.infer(d1["image"], d1["wrist"], m, reuse=True)       # new images, old KV, new noise
    a0m, _ = P.infer(d0["image"], d0["wrist"], m)                      # old images, full pass, new noise
    a1, _ = P.infer(d1["image"], d1["wrist"], n)
    out.append(dict(task=t, bit_equal_same_noise=bool(np.array_equal(a0, r_same)), bit_equal_new_noise=bool(np.array_equal(a0m, r_new)), l1_true_update=float(np.abs(a1[:, :6] - a0[:, :6]).mean()), l1_noise_only=float(np.abs(a0m[:, :6] - a0[:, :6]).mean())))
print(json.dumps(out))
