"""Run under nsys (cuda,nvtx,osrt). Graph off so that every kernel is attributable; NVTX ranges mark stage, denoising step and operator."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy import Policy
graph = len(sys.argv) > 1 and sys.argv[1] == "graph"
P = Policy(os.path.expanduser("~/vla/ckpts/pi05_libero_bf16"), 10, False, graph=graph, prompt="pick up the black bowl between the plate and the ramekin and place it on the plate"); torch = P.torch; nv = torch.cuda.nvtx; pl = P.pipe.pipeline
def wrap(o, n, lab):
    f = getattr(o, n)
    def g(*a, **k):
        nv.range_push(lab(*a, **k) if callable(lab) else lab)
        try: return f(*a, **k)
        finally: nv.range_pop()
    setattr(o, n, g)
r = np.random.default_rng(1); im = lambda: r.integers(0, 255, (224, 224, 3), dtype=np.uint8); A, B = im(), im(); nz = r.standard_normal((10, 32)).astype(np.float32)
for _ in range(5): P.infer(A, B, nz)
if not graph:
    name = {}
    for k, v in pl.weights.items():
        if isinstance(v, int): name[v] = k
        elif isinstance(v, list): name.update({x: k for x in v})
    class G:
        def __init__(s, o): s.o = o
        def __getattr__(s, k): return getattr(s.o, k)
        def bf16_nn(s, a, w, *x, **k):
            nv.range_push("op:gemm:" + name.get(w, "?")); s.o.bf16_nn(a, w, *x, **k); nv.range_pop()
    class FV:
        def __init__(s, o): s.o = o
        def __getattr__(s, k):
            f = getattr(s.o, k)
            if not callable(f): return f
            def g(*a, **kw):
                nv.range_push("op:" + k)
                try: return f(*a, **kw)
                finally: nv.range_pop()
            return g
    pl.gemm = G(pl.gemm); pl.fvk = FV(pl.fvk); wrap(pl.attn, "run", lambda site, *a, **k: "op:attention:" + site); wrap(pl, "vision_encoder", "stage:vision"); wrap(pl, "transformer_encoder", "stage:prefix_llm")
    if hasattr(pl.attn, "vision_attn"): wrap(pl.attn, "vision_attn", "op:attention:siglip")
    st = [0]; o = pl._copy_rtc_prefix
    def cop(*a, **k):
        if st[0] % 2 == 0: nv.range_push(f"step:{pl._fp8_current_decoder_step}")
        else: nv.range_pop()
        st[0] += 1; return o(*a, **k)
    pl._copy_rtc_prefix = cop; wrap(pl, "transformer_decoder", "stage:decoder")
wrap(P.pipe, "_fill_noise", "io:noise_upload"); wrap(P.pipe, "_fill_img_buf", "io:image_normalize_upload"); wrap(P.pipe, "_copy_tensor_to_pipeline_buf_stream", "io:d2d_copy"); wrap(pl, "forward", "forward")
for _ in range(12): nv.range_push("infer"); P.infer(A, B, nz); nv.range_pop()
