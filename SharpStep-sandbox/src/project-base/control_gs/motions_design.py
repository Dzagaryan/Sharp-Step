"""Freeze independent Go2 trajectories, scene seeds and splits before rendering any corpus clip."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

STAND = Path(__file__).resolve().parent.parent
ROOT = STAND / "runs/go2-gs-corpus-v1"
PROFILES = ("straight", "accelerate_brake", "turn", "lateral", "changing_speed")


def make_clips():
    # Terrain and movement counts are balanced within subsets before randomizing assignment.
    rng = np.random.default_rng(2026112506)
    groups = {"train": 40, "validation": 10, "test": 10}
    seeds = rng.permutation(np.arange(263001, 263061)).tolist()
    clips = []
    for part_index, (split, count) in enumerate(groups.items()):
        conditions = [(("flat", "wave", "uneven")[(i + part_index) % 3], PROFILES[i % len(PROFILES)]) for i in range(count)]
        for i in rng.permutation(count):
            surface, profile = conditions[i]
            n = len(clips)
            seed = seeds[n]
            local = np.random.default_rng(seed)
            speed = round(local.uniform(.32, .49), 4)
            slow, yaw = round(local.uniform(.18, .30), 4), round(local.choice([-1, 1]) * local.uniform(.22, .50), 4)
            shift = round(local.uniform(1.0, 1.5), 2)
            motion = {
                "straight": [[-2,speed,0,0],[5,speed,0,0]],
                "accelerate_brake": [[-2,0,0,0],[.4,0,0,0],[1,speed,0,0],[3.5,speed,0,0],[4.15,0,0,0],[5,0,0,0]],
                "turn": [[-2,speed,0,0],[shift,speed,0,0],[shift+.3,speed,0,yaw],[3.8,speed,0,yaw],[4.15,speed,0,0],[5,speed,0,0]],
                "lateral": [[-2,slow,0,0],[shift,slow,0,0],[shift+.4,slow,np.sign(yaw)*.18,0],[3.7,slow,np.sign(yaw)*.18,0],[4.15,slow,0,0],[5,slow,0,0]],
                "changing_speed": [[-2,slow,0,0],[shift,slow,0,0],[shift+.55,speed,0,0],[3.3,speed,0,0],[4,slow,0,0],[5,slow,0,0]],
            }[profile]
            clips.append({
                "clip_id": f"{n+1:02d}", "seed": seed, "split": split, "surface": surface, "profile": profile,
                "scene_seed": seed + 1000000, "trajectory_group_id": f"go2-gs-{seed}",
                "initial_pose": {k: round(float(local.uniform(-r, r)), 5) for k,r in (("x",.30),("y",.30),("yaw",.20))},
                "command_waypoints": [[round(float(v),5) for v in w] for w in motion],
            })
    return clips


def main(output):
    data = {
        "format": "go2-gs-corpus-design-v1", "duration_s":5, "warmup_s":2, "sample_hz":200,
        "control_hz":50, "observer_transport_ms":0, "camera_offset_m":[.15,0,.15],
        "fps":30, "width":384, "height":216, "exposures_ms":[20], "readout_ms":0,
        "reference_clock": "frame centers in [0,5) at (0.5+frame_id)/30 after warmup",
        "assignment": "fixed unique seeds 263001-263060; independently generated terrain, policy rollout, reset pose and scene seed per clip. Same parent trajectory belongs only to its declared split.",
        "coverage": "flat/wave/uneven and five profiles in each split; whole physical rollout is the inference unit. Image noise/config and sets freeze before scoring.",
        "recovery": "On infrastructure failure retry the same inputs; report any simulation termination and keep it in the log, never substitute silently.",
        "clips": make_clips(),
    }
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.read_text() != text:
        raise RuntimeError(f"Refusing to overwrite a different design at {output}")
    output.write_text(text)
    print(f"{hashlib.sha256(text.encode()).hexdigest()}  {output.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"design.json")
    main(parser.parse_args().output)
