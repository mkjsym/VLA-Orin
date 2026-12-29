"""nsys sqlite -> per-stage, per-operator GPU time and the CPU/GPU synchronisation picture."""
import json, sqlite3, sys, collections, numpy as np
db = sqlite3.connect(sys.argv[1]); q = lambda s: db.execute(s).fetchall(); S = dict(q("select id,value from StringIds")); tabs = {x[0] for x in q("select name from sqlite_master where type='table'")}
nv = [(a, b, t or S.get(i, "")) for a, b, t, i in q("select start,end,text,textId from NVTX_EVENTS where end is not null order by start")]
inf = [(a, b) for a, b, t in nv if t == "infer"]; api = {c: (a, b, S[n]) for c, a, b, n in q("select correlationId,start,end,nameId from CUPTI_ACTIVITY_KIND_RUNTIME")}
ker = q("select start,end,correlationId,demangledName from CUPTI_ACTIVITY_KIND_KERNEL order by start") if "CUPTI_ACTIVITY_KIND_KERNEL" in tabs else []
lab = [x for x in nv if x[2] != "infer"]; import bisect
def spans(prefix): return [(a, b, t) for a, b, t in lab if t.startswith(prefix)]
def find(L, t):
    i = bisect.bisect_right([x[0] for x in L], t) - 1
    return L[i][2] if i >= 0 and L[i][1] >= t else None
import functools
stage, step, op = spans("stage:"), spans("step:"), spans("op:"); ks, kst, ko = [x[0] for x in stage], [x[0] for x in step], [x[0] for x in op]
def f(L, keys, t):
    i = bisect.bisect_right(keys, t) - 1
    return L[i][2] if i >= 0 and L[i][1] >= t else None
ST = collections.defaultdict(float); SP = collections.defaultdict(float); OP = collections.defaultdict(float); CN = collections.Counter(); n = len(inf); lo, hi = inf[0][0], inf[-1][1]; wall = sum(b - a for a, b in inf); busy = 0
for a, b, c, nm in ker:
    if not lo <= a <= hi or c not in api: continue
    t = api[c][0]; s = f(stage, ks, t) or "other"; d = (b - a) / 1e6; ST[s] += d; busy += b - a; CN[s] += 1; o = f(op, ko, t); OP[s + " | " + (o or "?")] += d; p = f(step, kst, t)
    if p: SP[p] += d
A = collections.defaultdict(lambda: [0, 0.0])
for c, (a, b, nm) in api.items():
    if lo <= a <= hi: A[nm][0] += 1; A[nm][1] += (b - a) / 1e6
IO = collections.defaultdict(list)
for a, b, t in nv:
    if t.startswith("io:") or t in ("forward", "infer"): IO[t].append((b - a) / 1e6)
G = []
if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" in tabs: G = [(b - a) / 1e6 for a, b in q("select start,end from CUPTI_ACTIVITY_KIND_GRAPH_TRACE") if lo <= a <= hi]
mem = collections.defaultdict(lambda: [0, 0, 0.0])
if "CUPTI_ACTIVITY_KIND_MEMCPY" in tabs:
    kind = dict(q("select id,label from ENUM_CUDA_MEMCPY_OPER")) if "ENUM_CUDA_MEMCPY_OPER" in tabs else {}
    for a, b, k, by in q("select start,end,copyKind,bytes from CUPTI_ACTIVITY_KIND_MEMCPY"):
        if lo <= a <= hi: m = mem[str(kind.get(k, k))]; m[0] += 1; m[1] += by; m[2] += (b - a) / 1e6
R = dict(n=n, wall_ms=wall / n / 1e6, gpu_busy_ms=busy / n / 1e6, stage_ms={k: v / n for k, v in ST.items()}, kernels={k: v / n for k, v in CN.items()}, step_ms={k: v / n for k, v in sorted(SP.items())}, op_ms={k: round(v / n, 3) for k, v in sorted(OP.items(), key=lambda x: -x[1])}, io_ms={k: float(np.median(v)) for k, v in IO.items()}, graph_ms=float(np.median(G)) if G else None,
         api={k: [v[0] / n, round(v[1] / n, 3)] for k, v in sorted(A.items(), key=lambda x: -x[1][1])[:12]}, memcpy={k: [v[0] / n, v[1] / n, round(v[2] / n, 4)] for k, v in mem.items()})
json.dump(R, open(sys.argv[2], "w"), indent=1); print(json.dumps({k: R[k] for k in ("n", "wall_ms", "gpu_busy_ms", "stage_ms", "kernels", "graph_ms")}))
