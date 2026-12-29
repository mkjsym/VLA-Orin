#!/usr/bin/env bash
# Isolated VLA env on the Orin, everything under ~/vla. No apt, no system files.
set -euo pipefail
B=$HOME/vla; mkdir -p $B/{dl,bin,src,ckpts,results,tools}; cd $B/dl
get(){ # url sha256 out
  if [ -f "$3" ] && echo "$2  $3" | sha256sum -c --status; then echo "have $3"; return; fi
  curl -fsSL --retry 5 -C - -o "$3" "$1"; echo "$2  $3" | sha256sum -c
}
get https://files.pythonhosted.org/packages/c3/9c/539451da25a0501c0512317f41678d73a97601e29693ea0737a4b3967c24/uv-0.14.0-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.musllinux_1_1_aarch64.whl 8e0f49f43a6b8dffa1101e53543e751f8ef2b89e2554b820dfd556bc4a4ae3c3 uv.whl
python3 - <<'PY'
import zipfile,os
z=zipfile.ZipFile('uv.whl')
n=[x for x in z.namelist() if x.endswith('/scripts/uv')][0]
p=os.path.expanduser('~/vla/bin/uv'); open(p,'wb').write(z.read(n)); os.chmod(p,0o755)
PY
UV=$B/bin/uv; $UV --version
[ -d $B/venv ] || $UV venv --python /usr/bin/python3.10 $B/venv
export VIRTUAL_ENV=$B/venv UV_CACHE_DIR=$B/dl/uvcache
get https://pypi.jetson-ai-lab.io/jp6/cu126/+f/62a/1beee9f2f1470/torch-2.8.0-cp310-cp310-linux_aarch64.whl 62a1beee9f2f147076a974d2942c90060c12771c94740830327cae705b2595fc torch-2.8.0-cp310-cp310-linux_aarch64.whl
$UV pip install ./torch-2.8.0-cp310-cp310-linux_aarch64.whl numpy==1.26.4 "cmake>=3.24,<4" ninja pybind11 pyyaml safetensors sentencepiece protobuf pillow einops websockets msgpack ml_dtypes
echo "== cudnn"
get https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/linux-aarch64/cudnn-linux-aarch64-9.3.0.75_cuda12-archive.tar.xz 1aae4bfced63f930b4677f9e928e197878dece2edd51ca8fa7ab8363d0e6ed60 cudnn.tar.xz
[ -f $B/cudnn/.ok ] || { mkdir -p $B/cudnn; tar -xJf cudnn.tar.xz -C $B/cudnn --strip-components=1 --exclude='*.a'; touch $B/cudnn/.ok; }
cat > $B/env.sh <<'ENV'
export VLA=$HOME/vla
export PATH=$VLA/venv/bin:/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=$VLA/cudnn/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export VIRTUAL_ENV=$VLA/venv
export HF_HUB_OFFLINE=1
ENV
. $B/env.sh
ldd $B/venv/lib/python3.10/site-packages/torch/lib/libtorch_cuda.so | grep 'not found' || echo "no missing libs"
python -c "import torch;print(torch.__version__,torch.version.cuda,torch.cuda.is_available(),torch.cuda.get_device_name(0), torch.backends.cudnn.version(), (torch.ones(4,device='cuda',dtype=torch.bfloat16)*2).sum())"
df -h / | tail -1
echo SETUP_OK
