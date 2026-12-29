"""Temporal redundancy of consecutive observations: raw patches, every SigLIP layer, prefix K/V of every Gemma layer, and what it does to the action."""
import ctypes, glob, json, os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy import Policy
fs = sorted(glob.glob(sys.argv[1] + "/*.npz")); out = sys.argv[2]; os.makedirs(out, exist_ok=True); DEL = (1, 2, 5, 10)
P = Policy(os.path.expanduser("~/vla/ckpts/pi05_libero_bf16"), 10, False, prompt="pick up the black bowl between the plate and the ramekin and place it on the plate"); torch = P.torch
from flash_rt.core.cuda_graph import CUDAGraph, _cudart
ts = P.pipe._graph_torch_stream; si = ts.cuda_stream; sh = ctypes.c_void_p(si); sync = lambda: _cudart.cudaStreamSynchronize(sh); PF = {}
def grab(ptr, shape):
    t = torch.empty(shape, dtype=torch.bfloat16, device="cuda"); _cudart.cudaMemcpyAsync(ctypes.c_void_p(t.data_ptr()), ctypes.c_void_p(ptr), ctypes.c_size_t(t.numel() * 2), 3, sh); return t
def prefix_graph(pl):
    if id(pl) not in PF:
        g = CUDAGraph(); f = lambda: (pl._copy_lang_embeds_to_encoder_x(stream=si), pl.transformer_encoder(si))
        with torch.cuda.stream(ts):
            for _ in range(3): f()
            sync(); g.begin_capture(sh); f(); g.end_capture(sh); sync()
        PF[id(pl)] = g
    return PF[id(pl)]
def encode(im, wr):
    """Returns SigLIP features after the patch embedding and after each layer (28, 512, 1152), and K, V of the image tokens and of the text tokens."""
    pl = P.pipe.pipeline; g = prefix_graph(pl); snaps = []; at = P.pipe.attn_backend; orig = pl._vision_layer
    def hook(i, *a, **k):
        if i == 0: snaps.append(grab(pl.bufs["vision_x"].ptr.value, (512, 1152)))
        orig(i, *a, **k); snaps.append(grab(pl.bufs["vision_x"].ptr.value, (512, 1152)))
    with torch.cuda.stream(ts):
        P.pipe._fill_img_buf({"image": im, "wrist_image": wr}); P.pipe._copy_tensor_to_pipeline_buf_stream(P.pipe._img_buf, pl.input_images_buf, si)
        pl._vision_layer = hook
        try: pl.vision_encoder(si)
        finally: del pl._vision_layer
        g.replay(sh); sync()
    n = pl.encoder_seq_len; return torch.stack(snaps), at.enc_K[:, :n, 0].clone(), at.enc_V[:, :n, 0].clone()
def decode(K, V, noise):
    at = P.pipe.attn_backend; n = K.shape[1]; at.enc_K[:, :n, 0] = K; at.enc_V[:, :n, 0] = V; torch.cuda.synchronize()
    return P.infer(blank, blank, noise, reuse=True)[0]
blank = np.zeros((224, 224, 3), np.uint8)
q = P.pipe.norm_stats["actions"]; S = (np.array(q["q99"]) - np.array(q["q01"]) + 1e-6)[:7] / 2; m0 = np.array(q["q01"])[:7]; N = lambda a: (a - m0) / S - 1
def cmp(a, b):
    """token-wise cosine and relative L2 change; a, b: (L, T, D)"""
    a, b = a.float(), b.float(); return torch.nn.functional.cosine_similarity(a, b, dim=-1), (a - b).norm(dim=-1) / b.norm(dim=-1).clamp(min=1e-6)
def patches(im, wr):
    x = torch.from_numpy(np.stack([im, wr]).astype(np.float32) / 127.5 - 1).cuda(); return x.view(2, 16, 14, 16, 14, 3).permute(0, 1, 3, 2, 4, 5).reshape(512, -1)
def states(st, act):
    """grasp: gripper opening or closing within +-3 frames, or a gripper command flip within +-3; idle: hand moves < 2 mm per step; move: the rest."""
    T = len(st); ap = np.abs(st[:, 6] - st[:, 7]); dv = np.r_[0, np.abs(np.diff(ap))] > 0.001; fl = np.r_[False, np.sign(act[1:, 6]) != np.sign(act[:-1, 6])]; ev = dv | fl; sp = np.r_[0, np.linalg.norm(np.diff(st[:, :3], axis=0), axis=1)]; sp[0] = sp[1] if T > 1 else 0
    return np.array(["grasp" if ev[max(0, t - 3): t + 4].any() else ("idle" if sp[t] < 0.002 else "move") for t in range(T)]), sp
LAY = {}; ROW = []; SEL = []; UNREL = {}; first = {}; t00 = time.time(); THR = (0.99, 0.95, 0.9)
def add(kind, d, view, st, c, r):
    k = f"{kind}|{d}|{view}|{st}"; e = LAY.setdefault(k, dict(n=0, cos=0, rel=0, **{f"f{t}": 0 for t in THR})); e["n"] += 1; e["cos"] = e["cos"] + c.mean(-1); e["rel"] = e["rel"] + r.mean(-1)
    for t in THR: e[f"f{t}"] = e[f"f{t}"] + (c > t).float().mean(-1)
PEND = []
def later(row, **kv): PEND.extend((row, k, v) for k, v in kv.items())
def flush():
    if PEND:
        for (row, k, _), x in zip(PEND, torch.stack([p[2].float() for p in PEND]).cpu().tolist()): row[k] = x
        PEND.clear()
VW = dict(agent=slice(0, 256), wrist=slice(256, 512))
noise = np.random.default_rng(123).standard_normal((10, 32)).astype(np.float32)
for fi, f in enumerate(fs):
    d = np.load(f); P.set_prompt(str(d["prompt"])); st, sp = states(d["state"], d["action"]); H = []; T = len(st); seed = d["seed"].tolist()
    for t in range(T):
        X, K, V = encode(d["image"][t], d["wrist"][t]); px = patches(d["image"][t], d["wrist"][t]); A = N(P.infer(d["image"][t], d["wrist"][t], noise, reuse=True)[0]) ; H.append((X, K, V, px, A))
        if t == T // 2:
            for tk, (X0, K0, V0) in first.items():          # reference level: the same position in another task's scene
                for nm, a, b in (("vis", X, X0), ("K", K[:, :512], K0), ("V", V[:, :512], V0)):
                    c, r = cmp(a, b)
                    for v, sl in VW.items(): add(nm, "other_task", v, "all", c[:, sl], r[:, sl])
            if len(first) < 4 and seed[1] not in first: first[seed[1]] = (X, K[:, :512].clone(), V[:, :512].clone())
        for D in DEL:
            if t < D: continue
            Xo, Ko, Vo, po, Ao = H[t - D]; row = dict(task=seed[1], ep=seed[2], t=t, D=D, state=str(st[t]), speed=float(sp[t]))
            pc = (px - po).abs().mean(-1) * 127.5; later(row, px_agent=pc[:256].mean(), px_wrist=pc[256:].mean(), px_still=(pc < 2).float().mean())
            for nm, a, b in (("vis", X, Xo), ("K", K[:, :512], Ko[:, :512]), ("V", V[:, :512], Vo[:, :512])):
                c, r = cmp(a, b)
                for v, sl in VW.items():
                    for s in ("all", str(st[t])): add(nm, D, v, s, c[:, sl], r[:, sl])
                    later(row, **{f"{nm}_{v}": r[-1, sl].mean() if nm == "vis" else r[:, sl].mean()})
            for nm, a, b in (("K", K[:, 512:], Ko[:, 512:]), ("V", V[:, 512:], Vo[:, 512:])): c, r = cmp(a, b); add(nm, D, "text", "all", c, r); add(nm, D, "text", str(st[t]), c, r)
            if D < 10: e = np.abs(A[: 10 - D] - Ao[D:]); row.update(act_arm=float(e[: min(5, 10 - D), :6].mean()), act_flip=int((np.sign(A[: 10 - D, 6]) != np.sign(Ao[D:, 6])).any()))
            e = np.abs(A[:5] - Ao[:5]); row["act_repeat"] = float(e[:, :6].mean()); ROW.append(row)
        if t >= 5 and t % 5 == 0:                 # upper bound for selective token refresh: keep old K/V for the least-changed image tokens (text tokens always new)
            Xo, Ko, Vo, po, Ao = H[t - 5]; pc = (px - po).abs().mean(-1); vc = cmp(X[-1:], Xo[-1:])[1][0]; rec = dict(task=seed[1], ep=seed[2], t=t, state=str(st[t]), cont=float(np.abs(A[:5, :6] - Ao[5:, :6]).mean()), rep=float(np.abs(A[:5, :6] - Ao[:5, :6]).mean()), cont_flip=int((np.sign(A[:5, 6]) != np.sign(Ao[5:, 6])).any()))
            for nm, key in (("pixel", pc), ("feature", vc), ("random", torch.rand(512, device="cuda"))):
                o = key.argsort(descending=True)
                for fr in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9):
                    if fr == 0 and nm != "pixel": continue
                    keep = o[int(fr * 512):]; Km, Vm = K.clone(), V.clone(); Km[:, keep] = Ko[:, keep]; Vm[:, keep] = Vo[:, keep]; B = N(decode(Km, Vm, noise)); rec[f"{nm}_{fr}"] = float(np.abs(B[:5, :6] - A[:5, :6]).mean()); rec[f"{nm}_{fr}_flip"] = int((np.sign(B[:5, 6]) != np.sign(A[:5, 6])).any())
            SEL.append(rec)
        if len(H) > 11: H[t - 11] = None
    flush()
    json.dump(dict(rows=ROW, sel=SEL, layers={k: {a: (b if isinstance(b, int) else (b / v["n"]).cpu().numpy().round(5).tolist()) for a, b in v.items()} for k, v in LAY.items()}), open(out + "/exp3.json", "w"))
    print(fi + 1, len(fs), os.path.basename(f), T, {s: int((st == s).sum()) for s in ("grasp", "move", "idle")}, round(time.time() - t00), flush=True)
print("EXP3_OK", len(ROW), len(SEL))
