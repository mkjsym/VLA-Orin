"""Mixed-precision configurations on FlashRT, one process, no rebuild between configs.
spec keys: w8a8 (list of vision|vlm|action: real INT8 kernels, dynamic per-row activations), steps_int8 (denoising steps whose action-expert GEMMs use INT8),
           wq {component: bits} (weight-only RTN, group 128 asymmetric, activations BF16 = W4A16 / W8A16), steps_wq {bits, steps} (weight-only on selected denoising steps),
           kv (bits for the prefix KV: symmetric per token and head vector)."""
import os, re, numpy as np
os.environ["FVK_PI05_RTX_INT8_VISION"] = "1"
COMP = {"vision": r"vision_tower\..*(q_proj|k_proj|v_proj|out_proj|fc1|fc2)\.weight$", "vlm": r"paligemma\.model\.language_model\.layers\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight$",
        "action": r"gemma_expert\.model\.layers\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight$"}
CONV = {"vision": ["vision_attn_qkv_w", "vision_attn_o_w", "vision_ffn_up_w", "vision_ffn_down_w"], "vlm": ["encoder_attn_qkv_w", "encoder_attn_o_w", "encoder_ffn_gate_w", "encoder_ffn_up_w", "encoder_ffn_down_w"],
        "action": ["decoder_attn_qkv_w", "decoder_attn_o_w", "decoder_ffn_gate_w", "decoder_ffn_up_w", "decoder_ffn_down_w"]}
def rtn(t, bits, g=128):
    """Weight-only round-to-nearest, asymmetric, groups of g along the input dimension (last axis of the HF layout)."""
    import torch
    w = t.float().cuda(); o, i = w.shape; pad = (-i) % g
    x = torch.nn.functional.pad(w, (0, pad)).view(o, -1, g); m = torch.ones(i, device="cuda"); m = torch.nn.functional.pad(m, (0, pad)).view(1, -1, g).bool()
    lo = x.masked_fill(~m, float("inf")).amin(-1, keepdim=True).clamp(max=0); hi = x.masked_fill(~m, float("-inf")).amax(-1, keepdim=True).clamp(min=0)
    s = ((hi - lo) / (2 ** bits - 1)).clamp(min=1e-10); z = torch.round(-lo / s)
    return ((torch.clamp(torch.round(x / s) + z, 0, 2 ** bits - 1) - z) * s).view(o, -1)[:, :i].to(torch.bfloat16)
def kvq(t, bits):
    import torch
    x = t.float(); s = (x.abs().amax(-1, keepdim=True) / (2 ** (bits - 1) - 1)).clamp(min=1e-10)
    return (torch.round(x / s) * s).to(t.dtype)
class MP:
    def __init__(self, P):
        """P: Policy built with int8=True, graph=False so that BF16, INT8 decoder, INT8 encoder and INT8 vision weights all live side by side."""
        import torch; from flash_rt.frontends.torch import pi05_rtx as F
        self.P, self.pipe, self.torch, self.F = P, P.pipe, torch, F; self.path = self.pipe._checkpoint_path; self.cur = {}; self.alt = {}
        self.clean = {c: {k: self.pipe._ckpt_bf16[k].cpu().clone() for k in ks} for c, ks in CONV.items()}; self.flags = dict(use_int8_vision=False, use_int8_encoder=False, use_int8_decoder=True); self.spec = {}
        base = type(self.pipe)._pipeline_precision_kwargs_base
        self.pipe._pipeline_precision_kwargs_base = lambda: dict(use_fp8=False, use_fp8_decoder=False, use_int8_vision_static=False, use_int8_vision=True, use_int8_encoder=True, use_int8_decoder=True)  # allocate every scratch buffer; the hooks below pick the path per call
        self.pipe._prompt_pipeline_cache.clear(); self.pipe.pipeline = None; self.pipe.calibrated = False; P.prompt = None
    def _convert(self, comp, bits):
        from safetensors import safe_open
        f = safe_open(self.path, "pt"); rx = re.compile(COMP[comp]); out = {}; n = [0]
        class M:                                       # lazy mapping: only the component's tensors are changed
            def keys(s): return list(f.keys())
            def items(s): return ((k, s[k]) for k in s.keys())
            def __contains__(s, k): return k in set(f.keys())
            def __getitem__(s, k):
                t = f.get_tensor(k)
                if rx.search(k): n[0] += 1; return rtn(t, bits)
                return t
        want = set(CONV[comp])
        def sink(key, value, layer=None):
            if key in want: out.setdefault(key, {})[layer] = value.to("cuda", self.torch.bfloat16).clone()
        self.F.convert_pi05_safetensors(M(), sink=sink)
        return {k: self.torch.stack([v[i] for i in range(len(v))]) if None not in v else v[None] for k, v in out.items()}, n[0]
    def set(self, spec):
        self.spec = spec; wq = spec.get("wq", {})
        for c in CONV:
            if self.cur.get(c) != wq.get(c):
                src, n = self._convert(c, wq[c]) if wq.get(c) else (self.clean[c], 0)
                for k, v in src.items(): self.pipe._ckpt_bf16[k].copy_(v)
                self.cur[c] = wq.get(c); print("weights", c, wq.get(c), "tensors", n, flush=True)
        sw = spec.get("steps_wq")
        if sw and sw["bits"] not in self.alt: self.alt[sw["bits"]] = self._convert("action", sw["bits"])[0]
        self.torch.cuda.synchronize()
    def prompt(self, p):
        P = self.P
        if p == P.prompt: return
        self.pipe.set_prompt(p); P.prompt = p; pl = self.pipe.pipeline
        if getattr(pl, "_mp", False): return
        pl._mp = True; me = self; o_v, o_e, o_c = pl.vision_encoder, pl.transformer_encoder, pl._copy_rtc_prefix; base = {k: pl.weights[k] for k in CONV["action"]}; NS = pl.num_steps
        ptrs = lambda t: [t[i].data_ptr() for i in range(t.shape[0])]
        def vis(stream=0): pl.use_int8_vision = "vision" in me.spec.get("w8a8", []); o_v(stream)
        def enc(stream=0):
            pl.use_int8_encoder = "vlm" in me.spec.get("w8a8", []); o_e(stream); b = me.spec.get("kv")
            if b:
                at = me.pipe.attn_backend; n = pl.encoder_seq_len
                pl._cudart.cudaStreamSynchronize(__import__("ctypes").c_void_p(stream))
                if "kv_part" not in me.spec or "k" in me.spec["kv_part"]: at.enc_K[:, :n] = kvq(at.enc_K[:, :n], b)
                if "kv_part" not in me.spec or "v" in me.spec["kv_part"]: at.enc_V[:, :n] = kvq(at.enc_V[:, :n], b)
                me.torch.cuda.synchronize()
        cnt = [0]
        def cop(prefix_len, stream=0):                 # called at the start and at the end of every denoising step
            if cnt[0] % 2 == 0:
                s = pl._fp8_current_decoder_step; sp = me.spec
                pl.use_int8_decoder = ("action" in sp.get("w8a8", [])) or (s in sp.get("steps_int8", []))
                q = sp.get("steps_wq"); on = q and s in q["steps"]
                for k in CONV["action"]: pl.weights[k] = ptrs(me.alt[q["bits"]][k]) if on else base[k]
            cnt[0] += 1
        pl.vision_encoder, pl.transformer_encoder, pl._copy_rtc_prefix = vis, enc, cop
        if not self.pipe.calibrated:
            r = np.random.default_rng(0); im = lambda: r.integers(0, 255, (224, 224, 3), dtype=np.uint8); self.pipe.calibrate_with_real_data([{"image": im(), "wrist_image": im()}])
def make(ckpt, steps=10):
    from policy import Policy
    class _P(Policy):
        def set_prompt(self, p): return None
    P = _P(ckpt, steps, True, graph=False); return P, MP(P)
