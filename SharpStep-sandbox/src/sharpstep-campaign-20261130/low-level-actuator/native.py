from pathlib import Path
from types import ModuleType,SimpleNamespace
import json
import os
import sys
import traceback
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def substitute(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)

def run(phase,key,dest):
    from isaaclab.app import AppLauncher
    launcher=AppLauncher(headless=True,device='cpu')
    import torch
    torch.set_num_threads(1)
    src=ROOT/'control_gs/motions_isaac.py'
    design=HERE/phase/'design.json'
    spec=next(r for r in json.loads(design.read_text())['clips'] if r['clip_id']==key)
    code=src.read_text()
    code=substitute(code,'    pending_raw_action = None','''    pending_raw_action = None
    fork_tick = warm + round(spec["fork"] / physics_dt)
    hold = spec["branch"] == "hold"
    trace, actual = [], []
    selected = None''')
    code=substitute(code,'        nonlocal pending_raw_action','        nonlocal pending_raw_action, selected')
    code=substitute(code,'        process_action(action)','''        previous = robot.data.joint_pos_target[0].clone()
        process_action(action)
        proposal = action_term.processed_actions[0,joint_order].clone()
        selected = previous if hold and tick == fork_tick else proposal
        trace.append((tick, obs["policy"][0].clone(), action[0].clone(), previous, proposal, selected.clone()))''')
    code=substitute(code,'joint_cmds.append(action_term.processed_actions[0, joint_order].clone())','joint_cmds.append(selected.clone())')
    code=substitute(code,'        apply_action()','''        apply_action()
        if hold and fork_tick <= tick < fork_tick + decimation:
            robot.set_joint_position_target(selected[None,:])
        torch.testing.assert_close(selected,robot.data.joint_pos_target[0],rtol=0,atol=0)
        actual.append((tick,robot.data.joint_pos_target[0].clone()))''')
    code=substitute(code,'    ticks = np.arange(warm, steps * decimation + 1)','''    def host(arr):
        return torch.stack(list(arr)).cpu().numpy()
    trace_t, state, actions, previous, proposal, selected_word = zip(*trace)
    sub_t,subword = zip(*actual)
    relation = dict(order=np.asarray(joint_order), scale=np.asarray(action_term._scale),
                    offset=np.asarray(action_term._offset), input_names=np.asarray(env.observation_manager.active_terms["policy"]))
    np.savez_compressed(args.output.parent/"motor.npz",time_s=(np.asarray(trace_t)-warm)*physics_dt,
                        actor_input=host(state),action=host(actions),previous=host(previous),proposal=host(proposal),
                        selected=host(selected_word),apply_time_s=(np.asarray(sub_t)-warm)*physics_dt,
                        apply_word=host(subword),**relation)
    ticks = np.arange(warm, steps * decimation + 1)''')
    mod=ModuleType("native_low_level");mod.__file__=str(src)
    exec(compile(code,str(src),'exec'),mod.__dict__)
    mod.collect(SimpleNamespace(clip=key,output=dest/'physics',design=design,assets=ROOT/'assets/go2-rough'))

if __name__=='__main__':
    try: run(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
