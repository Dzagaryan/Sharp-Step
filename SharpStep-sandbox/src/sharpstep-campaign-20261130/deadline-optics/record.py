"""Recapture the exact native actor observations without changing the locomotion rollout."""
from pathlib import Path
import json
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/"control_gs"))
import motions

def one(stage,key):
    src=HERE.parent/("restoration-confirm" if stage=="dev" else "fast-confirm")
    out=HERE/"actors"/stage/(key+".npz")
    if out.exists():
        return
    ledger=src/"outcomes"/(key+".json")
    while not ledger.is_file():
        time.sleep(.5)
    outcome=json.loads(ledger.read_text())
    if not outcome["eligible_frames"]:
        return
    prefix=src/"prefix-recorders"/(key+".py")
    original=prefix if prefix.exists() else motions.CORPUS/"motion/provenance/record_corpus.py"
    text=original.read_text()
    for a,b in [
        ('    env.scene.update = sample','    actor_rows, actor_expected = [], []\n    env.scene.update = sample'),
        ('            obs, _, term, trunc, _ = env.step(actor(obs["policy"]))',
         '            raw_action=actor(obs["policy"])\n            if tick >= warm-decimation:\n                actor_rows.append(obs["policy"][0].clone())\n                actor_expected.append(raw_action[0].clone())\n            obs, _, term, trunc, _ = env.step(raw_action)'),
        ('    np.savez_compressed(out / "trajectory.npz", **series)',
         '    np.savez_compressed(out / "actor.npz", time=timestamp(iss), obs=torch.stack(actor_rows).numpy(), actions=torch.stack(actor_expected).numpy(), joint=joint[0], order=np.array(joint_order), offset=action_term._offset[0].numpy(), scale=np.asarray(action_term._scale).reshape(-1))\n    np.savez_compressed(out / "trajectory.npz", **series)')]:
        assert text.count(a)==1,a
        text=text.replace(a,b)
    generated=HERE/"instruments"/(stage+"-"+key+".py")
    generated.parent.mkdir(exist_ok=True);generated.write_text(text)
    folder=motions.run_isaac(src/"design.json",key,Path("/tmp/sharpstep-deadline-observations")/stage/key,motions.ISAAC,generated)
    with np.load(folder/"actor.npz") as a,np.load(src/"motion"/(key+".npz")) as b:
        assert np.array_equal(a["joint"],b["joint_target_issued_rad"])
        assert np.allclose(a["obs"][:,9:12],b["body_command_m_s_rad_s"],rtol=0,atol=1e-6)
        assert np.allclose((a["actions"]*a["scale"]+a["offset"])[:,a["order"]],a["joint"],rtol=0,atol=1e-6)
        out.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(out,**{k:a[k] for k in a})
    print(stage,key,flush=True)

if __name__=="__main__":
    for stage,ids in (("dev",range(1,5)),("test",range(1,61,5))):
        for i in ids:
            one(stage,f"{i:04d}")
