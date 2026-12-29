"""openpi JAX reference policy on CPU, websocket protocol. Saves every request/response to --log-dir."""
import argparse, asyncio, os, time, traceback, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--log-dir", default=""); ap.add_argument("--steps", type=int, default=10); a = ap.parse_args()
from openpi.training import config as C
from openpi.policies import policy_config
from openpi_client import msgpack_numpy
import websockets.asyncio.server as S
pol = policy_config.create_trained_policy(C.get_config("pi05_libero"), a.ckpt, sample_kwargs={"num_steps": a.steps}, **({"pytorch_device": "cpu"} if os.path.exists(a.ckpt + "/model.safetensors") else {}))
def noise(seed): return np.random.default_rng(list(map(int, seed))).standard_normal((10, 32)).astype(np.float32)
raw = {}
orig = pol._output_transform
def cap(d): raw["a"] = np.array(d["actions"], np.float32); return orig(d)
pol._output_transform = cap
if a.log_dir: os.makedirs(a.log_dir, exist_ok=True)
def infer(o):
    seed = o["noise_seed"]; n = noise(seed); t = time.time()
    x = {k: o[k] for k in ("observation/image", "observation/wrist_image", "observation/state", "prompt")}
    r = pol.infer(x, noise=n); act = np.asarray(r["actions"])
    if a.log_dir: np.savez(a.log_dir + "/" + "_".join(map(str, seed)) + ".npz", image=x["observation/image"], wrist=x["observation/wrist_image"], state=x["observation/state"], prompt=x["prompt"], noise=n, raw=raw["a"], actions=act)
    return {"actions": act, "server_timing": {"infer_ms": (time.time() - t) * 1e3}}
lock = asyncio.Lock()
async def h(ws):
    P = msgpack_numpy.Packer(); await ws.send(P.pack({"server": "openpi-ref"}))
    async for m in ws:
        try:
            async with lock: r = await asyncio.to_thread(infer, msgpack_numpy.unpackb(m))
            await ws.send(P.pack(r))
        except Exception: await ws.send(traceback.format_exc()); raise
async def main():
    async with S.serve(h, "127.0.0.1", a.port, compression=None, max_size=None, ping_interval=None) as s:
        print("READY", flush=True); await s.serve_forever()
asyncio.run(main())
