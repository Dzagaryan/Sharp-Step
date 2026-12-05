"""Freeze balanced, independently seeded native Go2 starts before rendering."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PROFILES = ("straight", "accelerate_brake", "turn", "lateral", "changing_speed")
old = json.loads((HERE.parents[1]/"go2-gs-corpus-v1/design.json").read_text())
design = {k: old[k] for k in ("duration_s","warmup_s","sample_hz","control_hz","observer_transport_ms",
                              "camera_offset_m","fps","width","height","exposures_ms","readout_ms","reference_clock")}
clips = []
for j in range(15):
    seed = 8627401+j
    rng = np.random.default_rng(seed)
    speed, slow = rng.uniform(.32,.49), rng.uniform(.18,.30)
    yaw = rng.choice([-1,1]) * rng.uniform(.22,.5)
    shift = rng.uniform(1,1.5)
    profile = PROFILES[j%5]
    motion = {
        "straight":[[-2,speed,0,0],[5,speed,0,0]],
        "accelerate_brake":[[-2,0,0,0],[.4,0,0,0],[1,speed,0,0],[3.5,speed,0,0],[4.15,0,0,0],[5,0,0,0]],
        "turn":[[-2,speed,0,0],[shift,speed,0,0],[shift+.3,speed,0,yaw],[3.8,speed,0,yaw],[4.15,speed,0,0],[5,speed,0,0]],
        "lateral":[[-2,slow,0,0],[shift,slow,0,0],[shift+.4,slow,np.sign(yaw)*.18,0],[3.7,slow,np.sign(yaw)*.18,0],[4.15,slow,0,0],[5,slow,0,0]],
        "changing_speed":[[-2,slow,0,0],[shift,slow,0,0],[shift+.55,speed,0,0],[3.3,speed,0,0],[4,slow,0,0],[5,slow,0,0]],
    }[profile]
    clips.append(dict(clip_id=f"{j+1:02}",seed=seed,scene_seed=seed+1000000,trajectory_group_id=f"confirm-rgb-native-{seed}",
                      initial_pose={k:round(rng.uniform(-amp,amp),5) for k,amp in (("x",.30),("y",.30),("yaw",.20))},
                      surface=("flat","wave","uneven")[j%3],split="confirmation",profile=profile,
                      command_waypoints=np.round(motion,5).tolist()))
design.update(clips=clips,frame_ids=list(range(5,150,10)),noise=dict(electrons_per_unit=2500,read_noise_electrons=3))
encoded = json.dumps(design,indent=2,allow_nan=False)+"\n"
dest=HERE/"design.json"
if dest.exists() and dest.read_text()!=encoded:
    raise RuntimeError("Design already differs")
dest.write_text(encoded)
