"""The lazy cameras of libero_client.py must not change states or the frames the policy sees. usage: check_lazy.py TASK"""
import os,sys,time,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import libero_client as L
from libero.libero import benchmark
task=int(sys.argv[1]); s=benchmark.get_benchmark_dict()["libero_spatial"](); t=s.get_task(task); init=s.get_task_init_states(task)
def run(full):
    env=L.make_env(t,7); env.seed(7); env.reset(); cam=L.Cam(env); cam.on=full; o=env.set_init_state(init[3])
    rng=np.random.default_rng(0); out=[]; t0=time.time()
    for i in range(60):
        cam.on = full or i%5==4
        a=[0.]*6+[-1.] if i<10 else (rng.uniform(-1,1,7)*np.array([.6,.6,.6,.1,.1,.1,1])).tolist()
        o,_,d,_=env.step(a)
        st=np.concatenate([o["robot0_eef_pos"],o["robot0_eef_quat"],o["robot0_gripper_qpos"],env.sim.get_state().flatten()])
        out.append((st,o["agentview_image"].copy(),o["robot0_eye_in_hand_image"].copy()))
    w=time.time()-t0; env.close(); return out,w,cam.n
A,wa,na=run(True); B,wb,nb=run(False)
print("state equal",all(np.array_equal(x[0],y[0]) for x,y in zip(A,B)))
print("images equal on policy frames",all(np.array_equal(A[i][j],B[i][j]) for i in range(4,60,5) for j in (1,2)), "mean", A[59][1].mean(), A[59][2].mean())
print("s/60 steps full %.1f lazy %.1f renders %d %d"%(wa,wb,na,nb))
