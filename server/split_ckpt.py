"""fp32 openpi-PyTorch checkpoint -> bf16 file (norm scales kept fp32 in a side file) + rounding report."""
import sys,torch,json,os
from safetensors import safe_open
from safetensors.torch import save_file
src,dst=sys.argv[1:3]; os.makedirs(dst,exist_ok=True)
out={}; fp={}; n=0; col=0; tot=0
with safe_open(src+"/model.safetensors","pt") as f:
    keys=list(f.keys())
    for k in keys:
        t=f.get_tensor(k); assert t.dtype==torch.float32,(k,t.dtype)
        out[k]=t.to(torch.bfloat16).contiguous(); n+=t.numel()
        if "language_model" in k and k.endswith("layernorm.weight") or k.endswith("language_model.norm.weight"):
            fp[k]=t.clone(); tot+=t.numel(); col+=int(((out[k].float()==-1)&(t!=-1)).sum())
save_file(out,dst+"/model.safetensors",metadata={"format":"pt"}); save_file(fp,dst+"/norm_fp32.safetensors")
print(json.dumps(dict(tensors=len(keys),params=n,norm_elems=tot,collapsed_to_minus1=col,lm_head="paligemma_with_expert.paligemma.lm_head.weight" in out)))
