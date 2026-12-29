"""Peak memory of one policy process, and the CPU cost of the client-side image resize."""
import json, os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch; f0 = torch.cuda.mem_get_info()[0]
from policy import Policy
P = Policy(os.path.expanduser("~/vla/ckpts/pi05_libero_bf16"), int(sys.argv[1]), sys.argv[2] == "int8", prompt="pick up the black bowl between the plate and the ramekin and place it on the plate")
im = np.random.default_rng(0).integers(0, 255, (224, 224, 3), dtype=np.uint8); a0 = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
for _ in range(10): P.infer(im, im, np.zeros((10, 32), np.float32))
pl = P.pipe.pipeline; at = P.pipe.attn_backend; M = 2 ** 20
bufs = sum(getattr(b, "nbytes", 0) for k, b in pl.bufs.items() if k != "vision_x_pooled"); w = sum(v.numel() * v.element_size() for v in P.pipe._ckpt_bf16.values() if hasattr(v, "numel")); wi = sum(v.numel() * v.element_size() for v in P.pipe._int8_store)
kv = 2 * at.enc_K[:, : pl.encoder_seq_len].numel() * 2; rss = [int(l.split()[1]) / 1024 for l in open("/proc/self/status") if l.startswith(("VmHWM", "VmRSS"))]
dst = lambda s: s
from PIL import Image
big = np.random.default_rng(1).integers(0, 255, (256, 256, 3), dtype=np.uint8); T = []
for _ in range(200): t = time.perf_counter(); np.asarray(Image.fromarray(big).resize((224, 224), Image.BILINEAR)); T.append((time.perf_counter() - t) * 1e3)
print(json.dumps(dict(steps=int(sys.argv[1]), prec=sys.argv[2], torch_alloc_mb=round(torch.cuda.memory_allocated() / M), torch_peak_infer_mb=round(torch.cuda.max_memory_allocated() / M), torch_reserved_mb=round(torch.cuda.memory_reserved() / M), weights_bf16_mb=round(w / M), weights_int8_mb=round(wi / M), pipeline_bufs_mb=round(bufs / M, 1), kv_mb=round(kv / M, 2), kv_tokens=pl.encoder_seq_len, rss_hwm_mb=[round(x) for x in rss], resize_ms_per_image=round(float(np.median(T)), 2))))
