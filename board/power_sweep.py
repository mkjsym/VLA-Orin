"""Run as root: power and energy per stage and per control period at fixed GPU clocks. usage: power_sweep.py OUTDIR steps bf16|int8 "hz,hz,..." [repeats]
Steady-state averages: the first 2.5 s of each phase are dropped (INA3221 lag tau 0.45 s), so no lag correction is needed. Clocks are left at the MAXN maximum."""
import csv, json, os, pwd, subprocess, sys, time
U = os.environ.get("VLA_USER") or os.environ["SUDO_USER"]; HOME = pwd.getpwnam(U).pw_dir; TOOLS = os.path.dirname(os.path.abspath(__file__))  # the worker runs as the normal user
out, steps, prec, hzs, rep = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(",")], int(sys.argv[5]) if len(sys.argv) > 5 else 1
GD = "/sys/class/devfreq/17000000.gpu"; HI = 1300500000; SKIP = 2.5
def wr(p, v): open(p, "w").write(str(v))
def rd(p): return open(p).read().strip()
def gpu(hz): wr(GD + "/min_freq", 306000000); wr(GD + "/max_freq", hz); wr(GD + "/min_freq", hz)
emc = lambda: int(rd("/sys/kernel/debug/bpmp/debug/clk/emc/rate"))
os.makedirs(out, exist_ok=True); tag = f"{prec}_s{steps}"
def mem_mb(): m = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}; return (m["MemTotal"] - m["MemAvailable"]) / 1024
os.system("sync; echo 3 > /proc/sys/vm/drop_caches"); time.sleep(2); m0 = mem_mb()
TS = subprocess.Popen(["tegrastats", "--interval", "100", "--logfile", f"{out}/tegra_{tag}.log"])
W = subprocess.Popen(["sudo", "-u", U, "-H", "bash", "-c", f". {HOME}/vla/env.sh; exec python {TOOLS}/pw_worker.py {steps} {prec} 2>{out}/worker_{tag}.err"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
assert json.loads(W.stdout.readline())["ready"]
ina = subprocess.Popen(["python3", f"{TOOLS}/ina_log.py", f"{out}/ina_{tag}.csv", "0.02"])
rows = []
def run(p, d):
    W.stdin.write(f"{p} {d}\n"); W.stdin.flush(); return json.loads(W.stdout.readline())
try:
    for r in range(rep):
        for hz in (hzs if r % 2 == 0 else hzs[::-1]):
            gpu(hz); time.sleep(1.5)
            for p, d in (("idle", 8), ("vision", 8), ("prefix_llm", 8), ("decoder", 8), ("full", 10), ("trace250", 20), ("trace500", 20)):
                x = run(p, d); x.update(mem_used_mb=round(mem_mb() - m0), rep=r, gpu_set=hz, gpu_hz=int(rd(GD + "/cur_freq")), emc_hz=emc()); rows.append(x)
finally:
    gpu(HI); time.sleep(0.5)
    try: W.stdin.write("quit 0\n"); W.stdin.flush()
    except Exception: pass
    ina.terminate(); ina.wait(); TS.terminate(); TS.wait(); os.system("tegrastats --stop"); W.wait(timeout=30)
P = [x for x in csv.DictReader(open(f"{out}/ina_{tag}.csv"))]
T = [float(x["t_unix"]) for x in P]; C = ["VDD_IN_mW", "VDD_SYS_GPU_mW", "VDD_SYS_CPU_mW", "VDD_SYS_DDR_mW", "SYS5V_mW"]
import bisect
for x in rows:
    a, b = x["t0"] + SKIP, x["t1"]
    if x["phase"].startswith("trace"):       # whole periods only
        per = float(x["phase"][5:]) / 1e3; a = x["t0"] + per * int(SKIP / per + 1)
    i, j = bisect.bisect_left(T, a), bisect.bisect_right(T, b); x["samples"] = j - i
    for c in C:
        v = [float(P[k][c]) for k in range(i, j) if P[k][c]]; x[c.replace("_mW", "_W")] = round(sum(v) / len(v) / 1e3, 3) if v else None
    tj = [float(P[k]["temp_GPU-therm"]) / 1e3 for k in range(i, j) if P[k].get("temp_GPU-therm")]; x["tgpu"] = round(sum(tj) / len(tj), 1) if tj else None
    x["mJ_per_op"] = round(x["VDD_IN_W"] * (float(x["phase"][5:]) if x["phase"].startswith("trace") else x["p50"] or 0), 1)
import re, datetime
TG = []
for l in open(f"{out}/tegra_{tag}.log"):
    m = re.match(r"(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d) RAM (\d+)/.*CPU \[(.*?)\].*GR3D_FREQ (\d+)%", l)
    if m: TG.append((datetime.datetime.strptime(m[1], "%m-%d-%Y %H:%M:%S").timestamp(), int(m[2]), int(m[4]), sum(int(c.split("%")[0]) for c in m[3].split(",") if "%" in c) / 12))
for x in rows:
    g = [y for y in TG if x["t0"] + 1.5 <= y[0] <= x["t1"] - 1]; x["gr3d_pct"] = round(sum(y[2] for y in g) / len(g), 1) if g else None; x["cpu_pct"] = round(sum(y[3] for y in g) / len(g), 1) if g else None; x["ram_max_mb"] = max((y[1] for y in g), default=None)
json.dump(dict(mem_base_mb=round(m0), rows=rows), open(f"{out}/power_{tag}.json", "w"), indent=0)
os.system(f"chown -R {U}: {out}"); print("POWER_OK", len(rows))
