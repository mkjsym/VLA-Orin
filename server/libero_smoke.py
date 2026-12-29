"""LIBERO + OSMesa smoke test: 50 steps, then one image of both cameras. usage: libero_smoke.py [OUT.png]"""
import os,sys,time,numpy as np
from libero.libero import benchmark,get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import pathlib
s=benchmark.get_benchmark_dict()["libero_spatial"]()
t=s.get_task(0); f=pathlib.Path(get_libero_path("bddl_files"))/t.problem_folder/t.bddl_file
t0=time.time(); e=OffScreenRenderEnv(bddl_file_name=str(f),camera_heights=256,camera_widths=256); e.seed(7); e.reset()
o=e.set_init_state(s.get_task_init_states(0)[0]); print("init",time.time()-t0)
t0=time.time()
for _ in range(50): o,r,d,i=e.step([0.]*6+[-1.])
print("step ms",(time.time()-t0)/50*1e3, o["agentview_image"].mean(), o["robot0_eye_in_hand_image"].mean(), t.language)
import imageio; imageio.imwrite(sys.argv[1] if len(sys.argv)>1 else "smoke_agent.png",np.concatenate([o["agentview_image"][::-1,::-1],o["robot0_eye_in_hand_image"][::-1,::-1]],1))
