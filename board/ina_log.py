#!/usr/bin/env python3
"""Direct INA3221 power logger for Jetson AGX Orin (run as root).

Usage: sudo python3 ina_log.py OUT.csv [interval_s=0.02]
Rails: two INA3221 on the module (1-0040: VDD_GPU_SOC, VDD_CPU_CV, VIN_SYS_5V0; 1-0041: VDDQ_VDD2_1V8AO, the
other two channels are disabled), hwmon driver (in*_input mV, curr*_input mA; power = V x I). Currents are read
every tick, voltages every 5th tick. Four rails are measured: GPU and SOC share one rail, CPU and CV share one rail.
Columns:
  VDD_IN_mW      = sum of the four rails (there is no module-input rail)
  VDD_MUX_mW     = same sum
  VDD_SYS_GPU_mW = VDD_GPU_SOC (GPU + SOC), VDD_SYS_CPU_mW = VDD_CPU_CV (CPU + CV),
  VDD_SYS_DDR_mW = VDDQ_VDD2_1V8AO (DRAM rails + 1.8 V always-on), SYS5V_mW = VIN_SYS_5V0,
  VDD_SYS_SOC_mW = 0 and CV_mW = 0 (inside the GPU and CPU columns here).
Every 5th tick also logs GPU clock and load, EMC clock (debugfs), CPU clocks and thermal zones.
Stops on SIGTERM/SIGINT; flushes every second.
"""
import csv, glob, signal, sys, time

out = sys.argv[1]
interval = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02
stop = False
def _stop(*_):
    global stop
    stop = True
signal.signal(signal.SIGTERM, _stop); signal.signal(signal.SIGINT, _stop)

def rd(p):
    # TypeError: a node that answers EAGAIN (the GPU thermal zone while the GPU is power-gated) makes the text reader fail
    try:
        with open(p) as f:
            return f.read().strip()
    except (OSError, TypeError, ValueError):
        return ''

rails = []  # (label, mV path, mA path)
for d in sorted(glob.glob('/sys/bus/i2c/drivers/ina3221/1-004*/hwmon/hwmon*')):
    for i in (1, 2, 3):
        lab = rd(f'{d}/in{i}_label')
        if lab:
            rails.append((lab, f'{d}/in{i}_input', f'{d}/curr{i}_input'))
alias = {'VDD_GPU_SOC': 'VDD_SYS_GPU_mW', 'VDD_CPU_CV': 'VDD_SYS_CPU_mW', 'VDDQ_VDD2_1V8AO': 'VDD_SYS_DDR_mW', 'VIN_SYS_5V0': 'SYS5V_mW'}
ZERO = ['VDD_SYS_SOC_mW', 'CV_mW']   # no rail of their own on the Orin
names = [alias.get(l, l + '_mW') for l, _, _ in rails]

gpu_dev = (glob.glob('/sys/class/devfreq/17000000.gpu') or [None])[0]
slow = {
    'gpu_hz': f'{gpu_dev}/cur_freq' if gpu_dev else None,
    'gpu_load': '/sys/devices/platform/gpu.0/load',
    'emc_hz': '/sys/kernel/debug/bpmp/debug/clk/emc/rate',
}
for c in range(12):
    slow[f'cpu{c}_khz'] = f'/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq'
# Rail voltages and the GPU thermal zone, read-only BPMP debugfs nodes (uV). The INA3221 sits on the regulator
# inputs (19 V / 5 V), so the rail output voltage is only visible here. vdd_gpu reads -14 while the GPU is gated.
_B = '/sys/kernel/debug/bpmp/debug'
slow['gpu_rail_uv'] = f'{_B}/regulator/vdd_gpu/voltage'
slow['gpu_req_uv'] = f'{_B}/clk/nafll_gpc0/uv'
slow['gpu_thzone'] = f'{_B}/clk/nafll_gpc0/thzone'
slow['gpu_thindex'] = f'{_B}/clk/nafll_gpc0/thindex'   # column of the voltage table in use
slow['cpu_rail_uv'] = f'{_B}/regulator/vdd_cpu/voltage'
slow['core_rail_uv'] = f'{_B}/regulator/vdd_core/voltage'
for z in sorted(glob.glob('/sys/class/thermal/thermal_zone*')):
    t = rd(f'{z}/type')
    if t:
        slow['temp_' + t] = f'{z}/temp'
        if t == 'gpu-thermal':
            slow['temp_GPU-therm'] = f'{z}/temp'

fields = ['t_unix', 'VDD_IN_mW', 'VDD_MUX_mW'] + names + ZERO + list(slow.keys())
mv = [rd(v) for _, v, _ in rails]
with open(out, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(fields)
    k = 0; last_flush = time.time(); nxt = time.time()
    while not stop:
        t = time.time()
        if k % 5 == 0:
            mv = [rd(v) or m for (_, v, _), m in zip(rails, mv)]
        ma = [rd(c) for _, _, c in rails]
        mw = []
        for v, i in zip(mv, ma):
            try:
                mw.append(float(v) * float(i) / 1000.0)
            except ValueError:
                mw.append(None)
        tot = sum(x for x in mw if x is not None) if all(x is not None for x in mw) else ''
        row = [f'{t:.4f}', f'{tot:.1f}' if tot != '' else '', f'{tot:.1f}' if tot != '' else ''] + \
              [f'{x:.1f}' if x is not None else '' for x in mw] + ['0.0'] * len(ZERO)
        row += ([rd(p) if p else '' for p in slow.values()] if k % 5 == 0 else [''] * len(slow))
        w.writerow(row); k += 1
        if t - last_flush > 1.0:
            f.flush(); last_flush = t
        nxt += interval
        dt = nxt - time.time()
        if dt > 0:
            time.sleep(dt)
        else:
            nxt = time.time()
