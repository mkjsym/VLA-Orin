"""pi0.5-LIBERO policy on FlashRT (upstream f2f04db) that feeds the model the way openpi's pi05_libero config does:
prompt without state tokens (discrete_state_input=False), fixed noise from the request seed."""
import os, sys, time, numpy as np
sys.path.insert(0, os.environ.get("FLASHRT_ROOT", os.path.expanduser("~/vla/src/FlashRT")))
def noise_of(seed): return np.random.default_rng(list(map(int, seed))).standard_normal((10, 32)).astype(np.float32)
class Policy:
    def __init__(self, ckpt, steps=10, int8=False, graph=True, prompt="pick up the black bowl", **kw):
        os.environ["FVK_PI05_RTX_FORCE_INT8"] = "1" if int8 else "0"
        os.environ.setdefault("FLASH_RT_PALIGEMMA_TOKENIZER", os.path.expanduser("~/vla/ckpts/paligemma_tokenizer.model"))
        import torch; from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx
        self.torch = torch; self.prompt = None; self.steps = steps; self.warm = set()
        self.pipe = Pi05TorchFrontendRtx(ckpt, num_views=2, num_steps=steps, cache_frames=1, use_cuda_graph=graph, **kw)
        self.set_prompt(prompt)
    def set_prompt(self, p):
        """Switches task. A new prompt length builds and captures a new graph, so this is not part of the per-step latency."""
        if p == self.prompt: return
        self.pipe.set_prompt(p); self.prompt = p
        if not self.pipe.calibrated:
            r = np.random.default_rng(0); im = lambda: r.integers(0, 255, (224, 224, 3), dtype=np.uint8)
            self.pipe.calibrate_with_real_data([{"image": im(), "wrist_image": im()}])
            for _ in range(3): self.pipe.infer({"image": im(), "wrist_image": im()})
    def infer(self, image, wrist, noise, reuse=False):
        """reuse=True keeps the previous prefix KV and runs only the action decoder."""
        pp = self.pipe
        pp._cache_frames, pp._frame_count = (1 << 30, 1) if reuse else (1, 0)
        t = time.perf_counter(); r = pp.infer({"image": image, "wrist_image": wrist}, noise=noise)
        return np.asarray(r["actions"], np.float32), (time.perf_counter() - t) * 1e3
