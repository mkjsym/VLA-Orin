"""Load generator for the power sweep. Reads 'phase seconds' lines on stdin, answers one JSON line per phase."""
import ctypes, json, os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
real = os.fdopen(os.dup(1), "w"); os.dup2(2, 1)
def say(o): real.write(json.dumps(o) + "\n"); real.flush()
steps = int(sys.argv[1]); int8 = sys.argv[2] == "int8"
from policy import Policy
P = Policy(os.path.expanduser("~/vla/ckpts/pi05_libero_bf16"), steps, int8, prompt="pick up the black bowl between the plate and the ramekin and place it on the plate"); torch = P.torch; pl = P.pipe.pipeline
from flash_rt.core.cuda_graph import CUDAGraph, _cudart
ts = P.pipe._graph_torch_stream; si = ts.cuda_stream; sh = ctypes.c_void_p(si); sync = lambda: _cudart.cudaStreamSynchronize(sh)
def cap(fn):
    g = CUDAGraph()
    for _ in range(3): fn()
    sync(); g.begin_capture(sh); fn(); g.end_capture(sh); sync(); return g
with torch.cuda.stream(ts):
    G = dict(vision=cap(lambda: (pl._copy_lang_embeds_to_encoder_x(stream=si), pl.vision_encoder(si))), prefix_llm=cap(lambda: (pl._copy_lang_embeds_to_encoder_x(stream=si), pl.transformer_encoder(si))), decoder=pl._decoder_only_graph)
r = np.random.default_rng(1); im = lambda: r.integers(0, 255, (224, 224, 3), dtype=np.uint8); A, B = im(), im(); nz = r.standard_normal((10, 32)).astype(np.float32)
for _ in range(10): P.infer(A, B, nz)
say(dict(ready=True))
def loop(fn, dur):
    lat = []; t0 = time.time(); e = time.perf_counter() + dur
    while time.perf_counter() < e:
        s = time.perf_counter(); fn(); lat.append((time.perf_counter() - s) * 1e3)
    return t0, time.time(), lat
def trace(period, dur):
    """One inference per control period, then sleep until the next period starts (closed-loop timing at 20 Hz)."""
    lat = []; miss = 0; t0 = time.time(); n0 = time.perf_counter(); k = 0; n = int(dur / period)
    for k in range(n):
        s = time.perf_counter(); P.infer(A, B, nz); lat.append((time.perf_counter() - s) * 1e3)
        d = n0 + (k + 1) * period - time.perf_counter()
        if d > 0: time.sleep(d)
        else: miss += 1
    return t0, time.time(), lat, miss
for line in sys.stdin:
    p, d = line.split(); d = float(d); miss = None
    if p == "quit": break
    if p == "idle": t0 = time.time(); time.sleep(d); t1 = time.time(); lat = []
    elif p == "full": t0, t1, lat = loop(lambda: P.infer(A, B, nz), d)
    elif p.startswith("trace"): t0, t1, lat, miss = trace(float(p[5:]) / 1e3, d)
    else: g = G[p]; t0, t1, lat = loop(lambda: (g.replay(sh), sync()), d)
    say(dict(phase=p, t0=t0, t1=t1, n=len(lat), p50=round(float(np.median(lat)), 3) if lat else None, p95=round(float(np.percentile(lat, 95)), 3) if lat else None, miss=miss))
