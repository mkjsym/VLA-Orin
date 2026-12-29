#!/usr/bin/env bash
# Nsight Systems profiles, with and without the CUDA graph -> ~/vla/results/exp1/nsys_*.json   (clocks fixed beforehand: sudo bash clocks.sh max)
. ~/vla/env.sh; T=$(cd "$(dirname "$0")" && pwd); mkdir -p ~/vla/results/exp1; cd ~/vla/results/exp1
nsys profile -t cuda,nvtx,osrt --cuda-graph-trace=node -f true -o pi05_nograph python $T/exp1_nsys.py > nsys1.log 2>&1
nsys profile -t cuda,nvtx,osrt --cuda-graph-trace=graph -f true -o pi05_graph python $T/exp1_nsys.py graph > nsys2.log 2>&1
for x in nograph graph; do nsys export --type sqlite -f true -o pi05_$x.sqlite pi05_$x.nsys-rep >> nsys1.log 2>&1; python $T/exp1_nsys_parse.py pi05_$x.sqlite nsys_$x.json; done
echo NSYS_DONE
