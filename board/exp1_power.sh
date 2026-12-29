#!/usr/bin/env bash
# sudo bash exp1_power.sh      power, energy, utilisation and memory per stage for each denoising-step count -> ~/vla/results/exp1/power_*.json
export VLA_USER=${VLA_USER:-$SUDO_USER}; T=$(cd "$(dirname "$0")" && pwd)
O=$(eval echo ~$VLA_USER)/vla/results/exp1; mkdir -p $O; chown -R $VLA_USER: $O; cd /tmp
for p in $(pgrep -f "tegrastats --interval 100 --logfile $O/"); do kill $p; done; rm -f $O/tegra_*.log
bash $T/clocks.sh max > $O/clocks.txt
for s in 10 8 5 3 1; do python3 $T/power_sweep.py $O $s bf16 1300500000 1; done
for s in 10 1; do python3 $T/power_sweep.py $O $s int8 1300500000 1; done
chown -R $VLA_USER: $O; echo POWER_ALL_DONE
