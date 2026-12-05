"""Repeat the first registered reset once, retaining native termination flags if it recurs."""
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "north-star-sustained-discovery-v1"
sys.path.insert(0, str(SOURCE))
from run_case import AuditedServo, TilePhoton, photon_paced


def preserve_reset(error):
    native = photon_paced.collect.__code__
    frames = [frame for frame, _ in traceback.walk_tb(error.__traceback__) if frame.f_code is native]
    if len(frames) != 1:
        raise RuntimeError("Exception did not arise from the registered PhysX collector") from error
    state = frames[0].f_locals
    env = state["env"]
    observer = state["vision"]
    step = state["step"]
    term = env.termination_manager
    flags = {name: bool(term.get_term(name)[0].item()) for name in term.active_terms}
    ret = {k: bool(state[k][0].item()) for k in ["term", "trunc"]}
    if not any(ret.values()):
        raise error
    dt, warm, tick = state["physics_dt"], state["warm"], state["tick"]
    samples = np.stack([x.cpu().numpy() for x in state["samples"][-200:]])
    times = (np.arange(tick - len(samples) + 1, tick + 1) - warm) * dt
    with (HERE / "last-second.npz").open("wb") as f:
        np.savez(f, sim_time_s=times, camera_position_xyz=samples[:, :3],
                 camera_quaternion_wxyz=samples[:, 3:7], imu=samples[:, 7:13],
                 foot_force_n=samples[:, 37:41], joint_target_rad=samples[:, 45:57],
                 actor_sim_s=np.asarray(observer.applied_times[-50:]), raw_actor_12=np.stack(observer.applied_actor_values[-50:]))
    logs = {name: float(v.item()) for name, v in env.extras.get("log", {}).items()
            if name.startswith("Episode_Termination/") and hasattr(v, "item")}
    return dict(outcome="reset", native_termination_terms=flags, returned_flags=ret, episode_log=logs,
                native_step_from_reset_zero_based=int(step), time_from_stream_start_s=float((tick-warm)*dt),
                recorded_camera_centers=len(observer.vision.rows),
                applied_vision_frames=len(observer.uses), last_motor_associated_frame=max(observer.uses, default=None))


if __name__ == "__main__":
    photon_paced.LivePhoton = TilePhoton
    photon_paced.PacedServo = AuditedServo
    try:
        photon_paced.main()
    except RuntimeError as error:
        if not str(error).startswith("Unexpected reset at simulator step"):
            raise
        result = preserve_reset(error)
    else:
        result = dict(outcome="finished", recorded_camera_centers=900)
    with (HERE / "result.json").open("w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    sys.stdout.flush()
    os._exit(0)
