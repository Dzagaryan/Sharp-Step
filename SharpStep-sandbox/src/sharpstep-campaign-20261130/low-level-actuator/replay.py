from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
phase=sys.argv[1]
src=HERE.parents[2]/'assets/go2-rough/policy.pt'
torch.set_num_threads(1)
actor=torch.nn.Sequential(torch.nn.Linear(235,512),torch.nn.ELU(),torch.nn.Linear(512,256),torch.nn.ELU(),
                          torch.nn.Linear(256,128),torch.nn.ELU(),torch.nn.Linear(128,12)).eval()
weights=torch.load(src,map_location='cpu',weights_only=True)['actor_state_dict']
actor.load_state_dict({k.removeprefix('mlp.'):v for k,v in weights.items() if k.startswith('mlp.')})
counts=[0,0,0];duration=[]
for p in sorted((HERE/phase/'captures').glob('*/motor.npz')):
    with np.load(p) as m:
        order=torch.as_tensor(m['order']);scale=torch.as_tensor(m['scale']);offset=torch.as_tensor(m['offset'])
        with torch.inference_mode():
            for obs,action,q in zip(m['actor_input'],m['action'],m['proposal']):
                start=time.perf_counter_ns()
                act=actor(torch.from_numpy(obs)[None])
                word=(act*scale+offset)[0,order]
                duration.append((time.perf_counter_ns()-start)/1e6)
                counts[0]+=1
                counts[1]+=int(np.array_equal(act.numpy()[0],action))
                counts[2]+=int(np.array_equal(word.numpy(),q))
assert counts[0]==counts[1]==counts[2],counts
result=dict(policy_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),ticks_actions_targets=counts,
            replay_cpu_ms_p50_p95_p99=np.percentile(duration,[50,95,99]).tolist(),cpu_affinity=sorted(__import__('os').sched_getaffinity(0)))
(HERE/phase/'policy-replay.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
