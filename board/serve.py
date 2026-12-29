"""Websocket policy server on the Orin (openpi protocol). One GPU worker, several LIBERO clients. Listens on $BIND (default 127.0.0.1); there is no authentication.
Request extras: noise_seed=[suite,task,ep,k]; reuse_every=R -> prefix recomputed only when k % R == 0 (decoder-only otherwise, per-session KV)."""
import argparse, asyncio, json, os, sys, time, traceback, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default=os.path.expanduser("~/vla/ckpts/pi05_libero_bf16")); ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--steps", type=int, default=10); ap.add_argument("--int8", action="store_true"); ap.add_argument("--mp", default=""); a = ap.parse_args()
from policy import Policy, noise_of
import msgpack_numpy, websockets.asyncio.server as S
KV = {}
if a.mp:
    import mp; P, M = mp.make(a.ckpt, a.steps); M.set(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mp_specs.json")))[a.mp]); P.set_prompt = M.prompt
else: P = Policy(a.ckpt, a.steps, a.int8)
def infer(o):
    t0 = time.perf_counter(); P.set_prompt(o["prompt"]); tp = (time.perf_counter() - t0) * 1e3
    seed = o["noise_seed"]; R = int(o.get("reuse_every", 1)); k = int(seed[3]); sid = tuple(seed[:3]); at = P.pipe.attn_backend
    reuse = R > 1 and k % R != 0
    if reuse: at.enc_K.copy_(KV[sid][0]); at.enc_V.copy_(KV[sid][1]); P.torch.cuda.synchronize()
    act, ms = P.infer(o["observation/image"], o["observation/wrist_image"], noise_of(seed), reuse=reuse)
    if R > 1 and not reuse: KV[sid] = (at.enc_K.clone(), at.enc_V.clone())
    if len(KV) > 64: KV.pop(next(iter(KV)))
    return {"actions": act, "server_timing": {"infer_ms": ms, "prompt_ms": tp, "reuse": reuse}}
async def h(ws):
    pk = msgpack_numpy.Packer(); await ws.send(pk.pack({"steps": a.steps, "int8": a.int8}))
    async for m in ws:
        try: await ws.send(pk.pack(infer(msgpack_numpy.unpackb(m))))
        except Exception: await ws.send(traceback.format_exc()); raise
async def main():
    async with S.serve(h, os.environ.get("BIND", "127.0.0.1"), a.port, compression=None, max_size=None, ping_interval=None) as s:
        print("READY", vars(a), flush=True); await s.serve_forever()
asyncio.run(main())
