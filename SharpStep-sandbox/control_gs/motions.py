"""Create motion files for the SharpStep GS controls or preregistered 60-run corpus."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

STAND = Path(__file__).resolve().parent.parent
RUNS = STAND / "runs"
ARCHIVE = RUNS / "research-scope-v1/fork_confirmation_recordings"
CONTROLS = RUNS / "go2-gs-controls-v1"
CORPUS = RUNS / "go2-gs-corpus-v1"
PHYSICS = Path(__file__).with_name("motions_isaac.py")
ISAAC = Path("/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python")
EVENT_FIELDS = {
    "body": ("body_command_issued_s", "body_command_policy_use_s", "body_command_available_s", "body_command_m_s_rad_s"),
    "joint": ("joint_target_issued_s", "joint_target_applied_s", "joint_target_available_s", "first_imu_sample_after_application_s", "joint_target_issued_rad"),
}
SENSORS = ("imu", "joints", "contacts_n", "foot_height_m", "joint_target_rad", "foot_position_b_m", "command")
FLU = "x forward, y left, z up; camera_orientation_wxyz maps the FLU local frame into the world"
SHA_CHUNK = 1 << 18


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(SHA_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write_clip(output, data, meta):
    output.mkdir(parents=True, exist_ok=True)
    clip = meta["clip_id"]
    target = output / f"{clip}.npz"
    sidecar = output / f"{clip}.json"
    t = data["time_s"]
    np.testing.assert_allclose(np.diff(t), .005, atol=5e-10)
    np.testing.assert_allclose(np.linalg.norm(data["camera_orientation_wxyz"], axis=-1), 1, atol=2e-6)
    assert data["reference_s"][0] - .01 >= t[0] and data["reference_s"][-1] + .01 <= t[-1]
    assert all(np.isfinite(v).all() for v in data.values())
    if sidecar.exists() or target.exists():
        if sidecar.exists() and target.exists() and read(sidecar)["motion_sha256"] == sha(target):
            with np.load(target, allow_pickle=False) as existing:
                assert set(existing) == set(data)
                for k, value in data.items():
                    np.testing.assert_array_equal(existing[k], value)
            saved = read(sidecar)
            if saved["schema"] == "sharpstep-gs-motion-v1" and all(saved.get(k) == v for k, v in meta.items()):
                return
        raise RuntimeError(f"Output exists with different contents: {target}")
    # Render workers consume the JSON as the completion marker after the NPZ is committed.
    with tempfile.NamedTemporaryFile(dir=output, suffix=".partial", delete=False) as tmp:
        np.savez_compressed(tmp, **data)
        temporary = Path(tmp.name)
    temporary.replace(target)
    meta = dict(meta, schema="sharpstep-gs-motion-v1", motion_sha256=sha(target),
                camera_axes=FLU, camera_offset_in_base_m=[.15,0,.15],
                world_axes="Isaac world: right-handed, Z up, metres; initial yaw follows the stored pose",
                interpolation="linear XYZ; quaternion SLERP on camera_orientation_wxyz with continuous shortest arc",
                sample_dt_s=.005, reference_clock="seconds relative to beginning of scored clip; centers (frame_id+0.5)/30",
                frames=len(data["reference_s"]))
    temporary = sidecar.with_suffix(".json.partial")
    temporary.write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(sidecar)


def base_meta(clip, seed, surface, scenario):
    return dict(clip_id=clip, seed=seed, surface=surface, scenario=scenario)


def replay_physics(source, raw_meta, index, start, duration):
    """Retain the exact native sensor grids and original publication/application clocks."""
    with np.load(source, allow_pickle=False) as raw:
        t = raw["time_s"]
        idx = np.flatnonzero((t >= start - 1e-10) & (t <= start + duration + 1e-10))
        out = {"time_s": (t[idx] - start).astype(np.float64)}
        for key in ("camera_position_m", "camera_orientation_wxyz", *SENSORS):
            out[key] = raw[key][index, idx]
        # Include the last issued command strictly before the window when it is present.
        for keys in EVENT_FIELDS.values():
            issued = raw[keys[0]]
            first = max(0, int(np.searchsorted(issued, start - 1e-9)) - 1)
            stop = int(np.searchsorted(issued, start + duration + 1e-9, side="right"))
            for key in keys:
                seq = raw[key]
                out[key] = seq[first:stop] - start if seq.ndim == 1 else seq[index, first:stop]
        out["reference_s"] = (np.arange(round(duration * 30)) + .5) / 30
        for label in ("imu", "proprioception"):
            out[f"{label}_measured_s"] = out["time_s"]
            out[f"{label}_available_s"] = out["time_s"].copy()
    q = out["camera_orientation_wxyz"]
    rot = Rotation.from_quat(q[:, [1,2,3,0]])
    rpy = rot.as_euler("ZYX", degrees=True)
    xy = out["camera_position_m"][:, :2].astype(float)
    dt = np.diff(out["time_s"])
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / dt
    final = out["time_s"][1:] >= duration - .40
    first = out["time_s"][1:] <= .25
    yaw_delta = np.rad2deg(np.unwrap(np.deg2rad(rpy[:,0]))[-1] - np.unwrap(np.deg2rad(rpy[:,0]))[0])
    dynamics = {
        "actual_heading_delta_deg":float(yaw_delta), "mean_horizontal_displacement_speed_m_s":float(np.linalg.norm(xy[-1]-xy[0])/duration),
        "mean_horizontal_path_speed_m_s":float(speed.mean()), "first_025_s_mean_horizontal_path_speed_m_s":float(speed[first].mean()),
        "last_040_s_mean_horizontal_path_speed_m_s":float(speed[final].mean()), "peak_horizontal_path_speed_m_s":float(speed.max()),
        "contact_max_n_per_foot":out["contacts_n"].max(axis=0).tolist(),
    }
    details = {
        "source_branch_index":index, "source_clock_start_s":start, "physical_measurements":True,
        "motion_source":"Isaac Sim 5.1 CPU Go2 released rough actor, PhysX simulated body and telemetry",
        "source_sha256":sha(source), "joint_names":raw_meta["joint_names"], "foot_names":raw_meta["foot_names"],
        "physics_provenance":raw_meta["provenance"], "controller_dt_s":raw_meta["controller_dt_s"],
        "command_clock":raw_meta["command_clock"],
        "sensor_clock":"Measured on the physics grid. Identity availability is an explicit zero-delay simulated observer; apply experimental transport independently.",
        "sensors":"imu = body angular velocity (rad/s), proper acceleration (m/s²); joints = q(rad),dq(rad/s); contacts_n = magnitude per foot; foot_position_b_m in body FLU.",
        "dynamics":dynamics,
    }
    return out,details


def analytical(clip, seed, position, origin_q):
    t = np.arange(801)/200
    origin = Rotation.from_quat(origin_q[[1,2,3,0]])
    pos = np.broadcast_to(position, (len(t),3)).copy().astype(np.float64)
    quat = np.broadcast_to(origin_q, (len(t),4)).copy().astype(np.float64)
    intervals = []
    if clip != "01":
        rotation = clip == "02"
        axes = (("yaw",2), ("pitch",1), ("roll",0)) if rotation else (("lateral",1), ("longitudinal",0))
        velocities = ((25.,.18),(75.,.10)) if rotation else ((.15,.26),(.45,.18))
        key = "speed_deg_s" if rotation else "speed_m_s"
        start = .10
        for axis, idx in axes:
            for speed, stroke in velocities:
                # The camera returns to its origin after each signed constant-velocity cycle.
                for multiple, fraction, sign in ((0,1,1), (1,2,-1), (3,1,1)):
                    lo = round(start+multiple*stroke,8)
                    hi = round(lo+fraction*stroke,8)
                    intervals.append({"start_s":lo,"end_s":hi,"axis":axis,key:sign*speed,"basis":"initial camera FLU"})
                lo = start
                hi = start + 4*stroke
                i = np.flatnonzero((t >= lo-1e-10) & (t <= hi+1e-10))
                amount = np.interp(t[i], [lo,lo+stroke,lo+3*stroke,hi], [0,speed*stroke,-speed*stroke,0])
                offsets = np.zeros((len(i),3))
                offsets[:,idx] = amount
                if rotation:
                    quat[i] = (origin * Rotation.from_rotvec(np.deg2rad(offsets))).as_quat()[:,[3,0,1,2]]
                else:
                    pos[i] += origin.apply(offsets)
                start = hi+.06
    meta = base_meta(clip,seed,"flat",{"01":"fixed_stand","02":"pure_rotation","03":"pure_translation"}[clip])
    meta.update(motion_source="fixed and scripted camera transforms anchored to the actual initial standing pose of Go2 control 05",
                physical_measurements=False, intervals=intervals,
                sensors="No IMU or commands for scripted fixed/independently driven camera; do not synthesize them as measured channels.")
    data={"time_s":t,"camera_position_m":pos,"camera_orientation_wxyz":quat,"reference_s":(np.arange(120)+.5)/30}
    return data,meta


def run_isaac(design, clip, scratch, isaac, recorder=PHYSICS):
    spec = next(row for row in read(design)["clips"] if row["clip_id"] == clip)
    raw = scratch / ("raw-"+str(spec["seed"]))
    if raw.is_dir() and (raw/"metadata.json").is_file():
        info=read(raw/"metadata.json")
        if info["provenance"]["design_sha256"]==sha(design) and info["provenance"]["recorder_sha256"]==sha(recorder):
            return raw
        raise RuntimeError(f"Raw physics cache mismatch in {raw}. Select a fresh scratch directory.")
    scratch.mkdir(parents=True, exist_ok=True)
    env = os.environ | {
        "OMNI_KIT_ACCEPT_EULA":"YES","OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1",
        "WARP_CACHE_PATH":str(scratch/"warp"),"XDG_CACHE_HOME":str(scratch/"cache"),
        "XDG_CONFIG_HOME":str(scratch/"config"),"XDG_DATA_HOME":str(scratch/"data"),"XDG_STATE_HOME":str(scratch/"state"),
    }
    with (scratch / f"seed-{spec['seed']}.log").open("w") as log:
        subprocess.run([str(isaac),"-B","-u",str(recorder),"--design",str(design),"--clip",clip,"--output",str(raw),
                        "--assets",str(STAND/"assets/go2-rough")],
                       env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    return raw


def control_motion(args):
    dest = CONTROLS/"motion"
    design = dest/"control-05-design.json"
    recorder = dest/"provenance/record_05.py"
    raw = args.raw05 or run_isaac(design,"05",args.scratch,args.isaac,recorder)
    info=read(raw/"metadata.json")
    if info["provenance"]["design_sha256"]!=sha(design) or info["provenance"]["recorder_sha256"]!=sha(recorder):
        raise RuntimeError("Turn recording does not match the design and recorder hashes")
    data,details = replay_physics(raw/"trajectory.npz",info,0,0.,4.)
    dynamics=details["dynamics"]
    assert abs(dynamics["actual_heading_delta_deg"]-45)<=7 and dynamics["last_040_s_mean_horizontal_path_speed_m_s"]<=.12
    assert dynamics["first_025_s_mean_horizontal_path_speed_m_s"]<=.12 and dynamics["peak_horizontal_path_speed_m_s"]>=.25
    details.update(base_meta("05", info["seed"],"flat","accelerate_turn_stop"))
    details.update(initial_stance="Go2 standing with zero command during 2 s warmup and first 0.32 s",initial_pose=info["initial_pose"],
                   command_waypoints=info["command_waypoints"],heading_target=info["heading_target"])
    write_clip(dest,data,details)
    for clip,seed in (("01",260101),("02",260102),("03",260103)):
        control,meta=analytical(clip,seed,data["camera_position_m"][0],data["camera_orientation_wxyz"][0])
        meta["standing_reference_seed"]=info["seed"]
        write_clip(dest,control,meta)
    for clip, surface, seed, start in (("04","flat",218729,4.),("06","wave",218736,1.)):
        source=ARCHIVE/f"exposure-restoration-state-{surface}-{seed}"/"data"
        data,details=replay_physics(source/"trajectories.npz",read(source/"metadata.json"),0,start,4.)
        details.update(base_meta(clip,seed,surface,"straight_gait"))
        details.update(source_branch="steady",source_run=source.parent.name,initial_stance="Scored four-second window during established gait following the source rollout warmup.",ground="archived flat plane" if surface=="flat" else "archived wave height field; no separate flat approach was recorded")
        assert abs(details["dynamics"]["mean_horizontal_displacement_speed_m_s"]-.4)<=.08
        write_clip(dest,data,details)


def corpus_motion(args):
    design=args.design or CORPUS/"design.json"
    spec=next(row for row in read(design)["clips"] if row["clip_id"]==args.clip)
    dest=design.parent/"motion"
    raw=run_isaac(design,args.clip,args.scratch,args.isaac,CORPUS/"motion/provenance/record_corpus.py")
    info=read(raw/"metadata.json")
    data,details=replay_physics(raw/"trajectory.npz",info,0,0.,read(design)["duration_s"])
    details.update(base_meta(args.clip,spec["seed"],spec["surface"],spec["profile"]))
    details.update(split=spec["split"],scene_seed=spec["scene_seed"],trajectory_group_id=spec["trajectory_group_id"],
                   initial_pose=spec["initial_pose"],command_waypoints=spec["command_waypoints"])
    write_clip(dest,data,details)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["controls","corpus"])
    p.add_argument("--clip",help="two-digit preregistered corpus id")
    p.add_argument("--design",type=Path,help="preregistered physics design, with adjacent motion output directory")
    p.add_argument("--raw05",type=Path,help="an existing raw Isaac 05 directory")
    p.add_argument("--scratch",type=Path,default=Path("/tmp/sharpstep-gs-data-isaac"))
    p.add_argument("--isaac",type=Path,default=ISAAC)
    args=p.parse_args()
    if args.stage=="controls":
        control_motion(args)
    else:
        if not args.clip: p.error("corpus requires --clip")
        corpus_motion(args)
