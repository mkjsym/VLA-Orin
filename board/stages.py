"""Latency by stage. Captures one CUDA graph per stage (vision / prefix LLM / decoder) and replays each with a sync; also the full graph and the Python-side I/O."""
import argparse, ctypes, json, os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy import Policy
ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=10); ap.add_argument("--int8", action="store_true"); ap.add_argument("--reps", type=int, default=60)
ap.add_argument("--prompt", default="pick up the black bowl between the plate and the ramekin and place it on the plate"); ap.add_argument("--out", default=""); a = ap.parse_args()
P = Policy(os.path.expanduser("~/vla/ckpts/pi05_libero_bf16"), a.steps, a.int8, prompt=a.prompt); torch = P.torch; pl = P.pipe.pipeline
from flash_rt.core.cuda_graph import CUDAGraph, _cudart
ts = P.pipe._graph_torch_stream; si = ts.cuda_stream; sh = ctypes.c_void_p(si); sync = lambda: _cudart.cudaStreamSynchronize(sh)
def cap(fn):
    g = CUDAGraph()
    for _ in range(3): fn()
    sync(); g.begin_capture(sh); fn(); g.end_capture(sh); sync(); return g
with torch.cuda.stream(ts):
    G = dict(vision=cap(lambda: (pl._copy_lang_embeds_to_encoder_x(stream=si), pl.vision_encoder(si))), prefix_llm=cap(lambda: (pl._copy_lang_embeds_to_encoder_x(stream=si), pl.transformer_encoder(si))), decoder=pl._decoder_only_graph, full=pl._graph)
R = {}
r = np.random.default_rng(1); im = lambda: r.integers(0, 255, (224, 224, 3), dtype=np.uint8); A, B = im(), im(); nz = r.standard_normal((10, 32)).astype(np.float32)
for _ in range(10): P.infer(A, B, nz)
T = {k: [] for k in [*G, "e2e", "e2e_reuse"]}
for _ in range(a.reps):          # interleaved so slow drifts hit every stage alike
    for k, g in G.items():
        sync(); t = time.perf_counter(); g.replay(sh); sync(); T[k].append((time.perf_counter() - t) * 1e3)
    T["e2e"].append(P.infer(A, B, nz)[1]); T["e2e_reuse"].append(P.infer(A, B, nz, reuse=True)[1])
S = {k: dict(p50=round(float(np.median(v)), 2), p95=round(float(np.percentile(v, 95)), 2), min=round(min(v), 2)) for k, v in T.items()}
S = dict(steps=a.steps, int8=a.int8, prompt_len=pl.max_prompt_len, gpu_hz=int(open("/sys/class/devfreq/17000000.gpu/cur_freq").read()), stages=S, io_ms=round(S["e2e"]["p50"] - S["full"]["p50"], 2))
print(json.dumps(S))
if a.out: json.dump(dict(summary=S, raw=T), open(a.out, "w"))
