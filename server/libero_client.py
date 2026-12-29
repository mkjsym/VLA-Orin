"""LIBERO closed-loop client. Same protocol as openpi examples/libero/main.py, plus
 - paired noise: the initial flow noise is fixed by (suite, task, episode, replan index)
 - lazy cameras: only the frames the policy consumes are rendered (check with --check-lazy)
Writes one JSON line per episode."""
import argparse, collections, json, math, os, pathlib, sys, time
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools, websocket_client_policy
SUITES = {"libero_spatial": (0, 220), "libero_object": (1, 280), "libero_goal": (2, 300), "libero_10": (3, 520)}
WAIT, DUMMY = 10, [0.0] * 6 + [-1.0]

def quat2axisangle(q):
    q = np.array(q, dtype=np.float64); q[3] = min(1.0, max(-1.0, q[3]))
    den = np.sqrt(1.0 - q[3] * q[3])
    return np.zeros(3) if math.isclose(den, 0.0) else (q[:3] * 2.0 * math.acos(q[3])) / den

class Cam:
    """Wraps the two camera sensors so they render only when self.on is set. Sampling timing is untouched."""
    def __init__(self, env):
        self.on, self.n = True, 0
        for k in ("agentview_image", "robot0_eye_in_hand_image"):
            ob = env.env._observables[k]; f = ob._sensor; blank = np.zeros((256, 256, 3), np.uint8)
            def g(cache, f=f, blank=blank):
                if not self.on: return blank
                self.n += 1; return f(cache)
            g.__modality__ = getattr(f, "__modality__", "image"); g.__name__ = getattr(f, "__name__", k)
            ob._sensor = g

def make_env(task, seed):
    f = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(f), camera_heights=256, camera_widths=256)
    env.seed(seed); return env

def pre(img): 
    img = np.ascontiguousarray(img[::-1, ::-1])
    return image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--suite", default="libero_spatial"); ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--ep0", type=int, default=0); ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--replan", type=int, default=5); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True); ap.add_argument("--full-render", action="store_true")
    ap.add_argument("--extra", default="{}", help="json dict merged into every request")
    ap.add_argument("--dump-actions", action="store_true"); ap.add_argument("--dump-frames", default="", help="dir: every control step's policy inputs (implies full rendering)")
    a = ap.parse_args()
    np.random.seed(a.seed)
    if a.dump_frames: a.full_render = True; os.makedirs(a.dump_frames, exist_ok=True)
    sid, max_steps = SUITES[a.suite]; suite = benchmark.get_benchmark_dict()[a.suite]()
    task = suite.get_task(a.task); init = suite.get_task_init_states(a.task)
    done_eps = set()
    if os.path.exists(a.out):
        done_eps = {json.loads(l)["ep"] for l in open(a.out) if l.strip()}
    todo = [e for e in range(a.ep0, a.ep0 + a.episodes) if e not in done_eps]
    if not todo: return
    env = make_env(task, a.seed); extra = json.loads(a.extra)
    cl = websocket_client_policy.WebsocketClientPolicy(a.host, a.port)
    for ep in todo:
        # a fresh seed per episode makes each episode independent of which ones ran before it
        env.seed(a.seed); env.reset(); cam = Cam(env); cam.on = a.full_render
        obs = env.set_init_state(init[ep]); plan = collections.deque(); t = k = 0
        ok = False; inf, rtt, acts = [], [], []; t0 = time.time(); fr = collections.defaultdict(list)
        while t < max_steps + WAIT:
            if t < WAIT:
                cam.on = a.full_render or t == WAIT - 1
                obs, _, d, _ = env.step(DUMMY); t += 1; continue
            if not plan:
                req = {"observation/image": pre(obs["agentview_image"]), "observation/wrist_image": pre(obs["robot0_eye_in_hand_image"]),
                       "observation/state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])),
                       "prompt": str(task.language), "noise_seed": [sid, a.task, ep, k], "replan_index": k, **extra}
                s = time.perf_counter(); r = cl.infer(req); rtt.append((time.perf_counter() - s) * 1e3)
                inf.append(float(r.get("server_timing", {}).get("infer_ms", -1))); k += 1
                plan.extend(r["actions"][: a.replan])
                if a.dump_actions: acts.append(np.asarray(r["actions"], np.float64).tolist())
            act = plan.popleft(); cam.on = a.full_render or not plan
            if a.dump_frames:
                fr["image"].append(pre(obs["agentview_image"])); fr["wrist"].append(pre(obs["robot0_eye_in_hand_image"])); fr["action"].append(np.asarray(act, np.float32))
                fr["state"].append(np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])))
            obs, _, d, _ = env.step(np.asarray(act).tolist())
            if d: ok = True; break
            t += 1
        rec = dict(suite=a.suite, task=a.task, ep=ep, success=ok, steps=t - WAIT, replans=k, wall_s=round(time.time() - t0, 2), renders=cam.n,
                   infer_ms_p50=float(np.median(inf)), rtt_ms_p50=float(np.median(rtt)), infer_ms=[round(x, 2) for x in inf], lang=task.language, eef=obs["robot0_eef_pos"].tolist())
        if a.dump_actions: rec["actions"] = acts
        if a.dump_frames: np.savez(f"{a.dump_frames}/{sid}_{a.task}_{ep}.npz", prompt=str(task.language), success=ok, seed=[sid, a.task, ep], **{k: np.stack(v) for k, v in fr.items()})
        with open(a.out, "a") as f: f.write(json.dumps(rec) + "\n")
        print(a.suite, a.task, ep, "OK" if ok else "fail", t - WAIT, k, rec["wall_s"], round(rec["infer_ms_p50"], 1), flush=True)
    env.close()
if __name__ == "__main__": main()
