"""Render the SharpStep GS controls and independent five-second corpus from motion NPZs.

Run with Python 3, NumPy, SciPy, OpenCV and a C++17 compiler. Example:
    python control_gs/render.py --root runs/go2-gs-controls-v1 --clip 02
    python control_gs/render.py --root runs/go2-gs-controls-v1 --assemble
The corpus uses the same renderer with --corpus on each invocation.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


W, H = 384, 216
FX = 276.0
CX, CY = (W - 1) / 2, (H - 1) / 2
TILE = 256
DEFAULT_SAMPLES = 48
CONTROL_SCENE_SEED = 44697
SOURCE_DIR = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def save_npz(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
        for key, arr in arrays.items():
            with archive.open(key + ".npy", "w", force_zip64=True) as entry:
                np.lib.format.write_array(entry, np.asarray(arr), allow_pickle=False)
    temp.replace(path)


def load_kernel():
    source = SOURCE_DIR / "scene.cpp"
    key = digest(source)[:16]
    folder = Path(tempfile.gettempdir()) / f"sharpstep-gs-{os.getuid()}"
    folder.mkdir(exist_ok=True, mode=0o700)
    path = folder / f"scene-{key}.so"
    if not path.exists():
        temporary = folder / f"scene-{key}-{os.getpid()}.so"
        subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC", str(source),
                        "-o", str(temporary)], check=True)
        temporary.replace(path)
    library = ctypes.CDLL(str(path))
    call = library.scene_image
    ptr = ctypes.c_void_p
    call.argtypes = [ctypes.c_int, ctypes.c_int, ptr, ptr, ptr, ptr, ptr, ptr,
                     ctypes.c_int, ptr, ptr, ptr]
    call.restype = None
    return call


def texture_atlas(seed):
    """Static, linear-reflectance textures. All fonts are OpenCV built-in strokes."""
    rng = np.random.default_rng(seed)
    size = TILE
    uv_y, uv_x = np.mgrid[:size, :size]
    textures = []
    for i in range(6):
        if i in (0, 1, 5):
            base = np.array(([108, 115, 123], [132, 159, 169], [132, 144, 150])[(0, 1, 5).index(i)])
            base = base + rng.integers(-22, 23, 3)
            low = cv2.resize(rng.normal(0, 10, (16, 16)).astype("f4"), (size, size), interpolation=cv2.INTER_CUBIC)
            pattern = ((uv_x // 48 + uv_y // 48) % 2) * 12 + ((uv_x+2*uv_y)//22 % 2)*7
            if i == 1:
                mortar = (uv_y % 41 < 2) | ((uv_x + 40*(uv_y//41 % 2)) % 80 < 2)
                pattern = pattern + mortar * -48
            img = np.clip(base[None,None] + low[:,:,None] + pattern[:,:,None], 15, 238).astype("u1")
            for _ in range(14):
                u, v = rng.integers(1, size-18, 2)
                d = int(rng.integers(4, 18))
                color = tuple(int(q) for q in rng.integers(45, 195, 3))
                cv2.rectangle(img, (u,v), (u+d,v+d//2+1), color, -1)
        elif i == 2:
            img = np.full((size,size,3), (180,107,52), np.uint8)
            cv2.rectangle(img,(0,11),(255,18),(85,57,40), -1)
            cv2.rectangle(img,(101,0),(123,255),(217,164,89), -1)
            cv2.rectangle(img,(10,65),(92,135),(225,218,171),-1)
            for k in range(12,84,5):
                cv2.line(img,(k,74),(k,115),(34,35,30),1+(k%2))
            cv2.putText(img,"6",(36,187),cv2.FONT_HERSHEY_SIMPLEX,1.4,(50,38,30),3,cv2.LINE_AA)
        elif i == 3:
            img = np.full((size,size,3), (38,63,70), np.uint8)
            for v in range(0,size,52):
                cv2.rectangle(img,(0,v),(255,v+18),(226,181,70),-1)
        else:
            img = np.full((size,size,3), (216,222,207), np.uint8)
            cv2.rectangle(img,(3,4),(252,250),(31,59,65),6)
            cv2.putText(img,"GO2",(20,79),cv2.FONT_HERSHEY_DUPLEX,1.8,(33,68,68),4,cv2.LINE_AA)
            cv2.putText(img,"SHARP",(20,142),cv2.FONT_HERSHEY_DUPLEX,1.35,(42,67,67),3,cv2.LINE_AA)
            cv2.putText(img,f"{seed % 997:03d}",(112,203),cv2.FONT_HERSHEY_SIMPLEX,1.22,(48,58,67),3,cv2.LINE_AA)
            cv2.rectangle(img,(25,179),(73,210),(182,77,54),-1)
        textures.append(img)
    return np.ascontiguousarray(textures, dtype=np.uint8)


def scene_metadata(first_pos, first_rot, seed, varied):
    yaw = np.arctan2(first_rot[1,0], first_rot[0,0])
    scene_rot = Rotation.from_euler("z", yaw).as_matrix()
    # The room is level in gravity. Source pose keeps pitch and roll throughout.
    floor = -float(first_pos[2])
    if not -0.75 <= floor <= -0.25:
        raise ValueError(f"Camera spawn height {first_pos[2]:.3f} is outside the Go2 stand domain")
    rng = np.random.default_rng(seed)
    def delta(radius):
        return float(rng.uniform(-radius, radius)) if varied else 0.
    far = 5.0 + delta(.48)
    box_x, box_y = .56 + delta(.025), -.295 + delta(.018)
    # These seven preassigned physical tracks intersected the original right box.
    # Fix the placement in the static scene, including online from_pose().
    if varied and seed in {1263048, 1263015, 1263051, 1263021, 1263031, 1263007, 1263058}:
        box_y += .48
    pole_x, pole_y = .68 + delta(.034), .339 + delta(.018)
    sign_x, sign_y = 1.70 + delta(.07), .57 + delta(.07)
    objects = [
        {"id":3,"name":"box","min_m":[box_x,box_y-.060,floor],"max_m":[box_x+.18,box_y+.060,.10]},
        {"id":4,"name":"pole","min_m":[pole_x,pole_y-.009,floor],"max_m":[pole_x+.018,pole_y+.009,.24]},
        {"id":5,"name":"text_sign","min_m":[sign_x,sign_y-.25,-.07],"max_m":[sign_x+.035,sign_y+.25,.31]},
    ]
    return {"seed":seed,"world_origin_m":first_pos.tolist(),"scene_to_world_R":scene_rot.tolist(),
            "coordinate_frame":"Gravity-level, local x forward horizontally, local y left, z up. Origin at optical centre at reference frame 0.",
            "floor_z_m":floor,"wall_x_m":far,"bounds_min_m":[-3.,-3.,floor],"bounds_max_m":[far,3.,1.65],
            "objects":objects,"object_ids":{"1":"floor","2":"far_wall","3":"box","4":"pole","5":"text_sign","6":"room_surround"},
            "illumination":"Time-invariant Lambertian colour with fixed directional face multipliers (front 1.0, side 0.77, top 1.04); no shadows or camera noise.",
            "floor_model":"Planar visual floor at simulation world z=0. Camera motion comes from the recorded locomotion terrain."}


def to_uint8(linear):
    return np.rint(np.clip(linear, 0., 1.) * 255.).astype(np.uint8)


class Renderer:
    def __init__(self, motion_path, scene_seed, varied):
        with np.load(motion_path, allow_pickle=False) as z:
            self.times = z["time_s"].astype("f8")
            self.position = z["camera_position_m"].astype("f8")
            q = z["camera_orientation_wxyz"].astype("f8")
            self.centers = z["reference_s"].astype("f8")
        if np.any(np.diff(self.times) <= 0) or self.times[0] > self.centers[0]-.01 or self.times[-1] < self.centers[-1]+.01:
            raise ValueError("Pose times must be ordered and cover both exposure margins")
        self.rotations = Slerp(self.times, Rotation.from_quat(q[:, [1,2,3,0]]))
        p0, r0 = self.poses(self.centers[:1])
        self._set_scene(p0[0], r0[0], scene_seed, varied)
        self.is_static = bool(np.ptp(self.position, axis=0).max() < 1.e-13 and
                              np.allclose(r0[0], self.rotations(self.times).as_matrix(), atol=1.e-13, rtol=0))

    @classmethod
    def from_pose(cls, first_position, first_rotation, seed, varied=False):
        """Construct a scene registered to the given world FLU pose for online paint()."""
        view = cls.__new__(cls)
        view._set_scene(np.asarray(first_position, dtype="f8"), np.asarray(first_rotation, dtype="f8"), seed, varied)
        return view

    def _set_scene(self, first_position, first_rotation, scene_seed, varied):
        self.scene = scene_metadata(first_position, first_rotation, scene_seed, varied)
        self.basis = np.array(self.scene["scene_to_world_R"])
        self.origin = first_position
        self.bounds = np.array(self.scene["bounds_min_m"]+self.scene["bounds_max_m"])
        self.boxes = np.array([b["min_m"]+b["max_m"] for b in self.scene["objects"]])
        self.lens = np.array([FX,FX,CX,CY])
        self.atlas = texture_atlas(scene_seed)
        self.call = load_kernel()
        self.linear = np.empty((H,W,3), dtype="f4")
        self.depth = np.empty((H,W), dtype="f4")
        self.ids = np.empty((H,W), dtype="u1")

    def poses(self, times):
        pos = np.column_stack([np.interp(times,self.times,self.position[:,k]) for k in range(3)])
        return pos, self.rotations(times).as_matrix()

    def paint(self, p, r):
        local = np.ascontiguousarray(self.basis.T @ (p-self.origin))
        orient = np.ascontiguousarray(self.basis.T @ r)
        self.call(H, W, self.lens.ctypes.data, local.ctypes.data, orient.ctypes.data,
                  self.bounds.ctypes.data,self.boxes.ctypes.data,self.atlas.ctypes.data,TILE,
                  self.linear.ctypes.data,self.depth.ctypes.data,self.ids.ctypes.data)

    def integrate(self, times, weights, witness=False):
        pos, rot = self.poses(times)
        accum = np.zeros((H,W,3), dtype="f8")
        rgb_samples, z_samples = [], []
        for p,r,w in zip(pos,rot,weights):
            self.paint(p,r)
            # float64 accumulation preserves the exported radiance samples.
            accum += np.multiply(self.linear, w, dtype=np.float64)
            if witness:
                rgb_samples.append(self.linear.copy())
                z_samples.append(self.depth.copy())
        return to_uint8(accum), rgb_samples, z_samples


def quadrature(centers, exposure_ms, n):
    offsets = ((np.arange(n,dtype="f8")+.5)/n-.5)*exposure_ms/1000.
    return centers[:,None]+offsets[None,:], np.full(n,1./n)


def camera_calibration():
    return {"sensor":"GS, pinhole, frame consecutive, fixed K","resolution_wh":[W,H],"fps":30,
            "K":[[FX,0,CX],[0,FX,CY],[0,0,1]],"distortion_model":"none","distortion_coefficients":[],
            "crop_xywh":[0,0,W,H],"resize":"none","pixel_centers":"integer x,y; top-left is (0,0)",
            "camera_axes":"FLU","optical_axes":"x right, y down, z forward",
            "flu_to_optical_R":[[0,-1,0],[0,0,-1],[1,0,0]],"world_axes":"x,y horizontal, z up, metres",
            "camera_to_body_translation_m":[.15,0,.15],"camera_to_body_quaternion_wxyz":[1,0,0,0],
            "optical_pose":"Stored pose maps FLU to world. R_world_from_optical = R_world_from_flu @ flu_to_optical_R.T.",
            "pose_interpolation":"Linear XYZ with shortest-arc SLERP of camera-to-world FLU wxyz quaternions.",
            "exposure":"Uniform midpoint quadrature around reference_s; exact start/end and subframe schedule in frame NPZ.",
            "gain":1.0,"readout_ms":0.0,"color_model":"Linear RGB radiance, unit white=1, no gamma, clipping [0,1], uint8 round-to-nearest ties-to-even after multiplication by 255.",
            "depth":"Optical-axis Z in metres; positive finite depth_valid. Background is an enclosed finite room."}


def render_clip(root, key, corpus, n, convergence):
    launched = time.monotonic()
    motion = root / "motion" / f"{key}.npz"
    motion_meta = motion.with_suffix(".json")
    info = json.loads(motion_meta.read_text())
    scene_seed = int(info.get("scene_seed",info["seed"])) if corpus else CONTROL_SCENE_SEED
    renderer = Renderer(motion,scene_seed,corpus)
    centers = renderer.centers
    expected = 150 if corpus else 120
    if len(centers)!=expected or not np.allclose(np.diff(centers),1/30,rtol=0,atol=1.e-10):
        raise ValueError("Unexpected centre count or frame cadence")
    scene_file = root/"scenes"/f"{key}.json"
    img_file = root/"frames"/f"{key}.npz"
    desc = root/"clips"/f"{key}.json"
    durations = [20] if corpus else [10,20]
    dependency_sha = {p.name:digest(p) for p in [motion,motion_meta,SOURCE_DIR/"render.py",SOURCE_DIR/"scene.cpp"]}
    if desc.exists():
        previous = json.loads(desc.read_text())
        artifacts = previous.get("artifact_sha256",{})
        if (previous.get("inputs_sha256")==dependency_sha and previous.get("samples_per_exposure")==n
                and artifacts and all((root/p).is_file() and digest(root/p)==h for p,h in artifacts.items())):
            print(f"{key} verified existing product",flush=True)
            return
    write_json(scene_file,renderer.scene)
    data = {"frame_id":np.arange(expected,dtype=np.int32),"reference_s":centers,
            "target":np.empty((expected,H,W,3),dtype="u1"),
            "depth_z_m":np.empty((expected,H,W),dtype="f4"),
            "object_id":np.empty((expected,H,W),dtype="u1")}
    pos,rot = renderer.poses(centers)
    for index,(p,r) in enumerate(zip(pos,rot)):
        if index==0 or not renderer.is_static:
            renderer.paint(p,r)
        data["target"][index]=to_uint8(renderer.linear.astype("f8"))
        data["depth_z_m"][index]=renderer.depth
        data["object_id"][index]=renderer.ids
    data["depth_valid"]=np.isfinite(data["depth_z_m"]) & (data["depth_z_m"]>0)
    if not np.all(data["depth_valid"]): raise ValueError("Camera lies outside finite scene")
    box_count = np.sum(data["object_id"]==3,axis=(1,2))
    eligible_ids = np.flatnonzero(box_count>=64)
    capture = (not corpus and key=="05")
    if capture and len(eligible_ids)<10:
        raise ValueError("Fewer than ten obstacle-visible frame centres")
    witnesses = eligible_ids[np.rint(np.linspace(0,len(eligible_ids)-1,10)).astype(int)] if capture else []
    files=[scene_file,img_file]
    witness_map = {int(index):slot for slot,index in enumerate(witnesses)}
    for exposure in durations:
        times,weights=quadrature(centers,exposure,n)
        name=f"exposure_{exposure}ms_"
        data[name+"start_s"]=centers-exposure/2000
        data[name+"end_s"]=centers+exposure/2000
        data[name+"subframe_s"]=times
        data[name+"weights"]=weights
        blur = np.empty_like(data["target"])
        if capture:
            samples=np.empty((10,n,H,W,3),dtype="f4")
            depth=np.empty((10,n,H,W),dtype="f4")
        for index in range(expected):
            if renderer.is_static:
                blur[index]=data["target"][index]
            else:
                needs_samples=index in witness_map
                blur[index],rs,zs=renderer.integrate(times[index],weights,needs_samples)
                if needs_samples:
                    slot=witness_map[index]; samples[slot]=rs; depth[slot]=zs
        data[f"blur_{exposure}ms"]=blur
        if capture:
            witness_file=root/"subframes"/f"{key}-{exposure}ms.npz"
            save_npz(witness_file,{"frame_id":np.array(witnesses,dtype="i4"),"subframe_s":times[witnesses],
                                   "weights":weights,"linear_rgb":samples,"depth_z_m":depth})
            files.append(witness_file)
            del samples,depth
    results=[]
    if convergence and not corpus and key in ("02","03","05"):
        # Freeze chosen test frames before generating any blurred-frame score.
        frame_ids = [9,27,51,69,93,111]
        for exposure in durations:
            times,weights=quadrature(centers,exposure,n*2)
            for idx in frame_ids:
                doubled,_,_=renderer.integrate(times[idx],weights)
                difference = np.abs(doubled.astype("i2")-data[f"blur_{exposure}ms"][idx])
                results.append({"frame_id":idx,"exposure_ms":exposure,"N":n,"2N":2*n,
                                "mae_u8":float(difference.mean()),"p99_abs_u8":float(np.percentile(difference,99)),
                                "max_abs_u8":int(difference.max())})
    save_npz(img_file,data)
    paths={str(f.relative_to(root)):digest(f) for f in files}
    write_json(desc,{"clip_id":key,"seed":info["seed"],"split":info.get("split","control"),
                     "scene_seed":scene_seed,"camera_fps":30,"samples_per_exposure":n,
                     "frame_count":expected,"frame_id_range":[0,expected-1],"exposure_ms":durations,
                     "frames":str(img_file.relative_to(root)),"scene":str(scene_file.relative_to(root)),
                     "motion":str(motion.relative_to(root)),"motion_metadata":str(motion_meta.relative_to(root)),
                     "subframe_records":[str(f.relative_to(root)) for f in files if f.parent.name=="subframes"],
                     "witness_frame_ids":[int(i) for i in witnesses],
                     "witness_selection":"10 evenly ranked distinct frames among those with at least 64 target pixels of the near box" if capture else None,
                     "quadrature_convergence":results,"artifact_sha256":paths,"inputs_sha256":dependency_sha,
                     "elapsed_s":round(time.monotonic()-launched,2)})
    print(f"Exported {key}: {expected} centres x {durations}, {n} samples, {time.monotonic()-launched:.2f}s",flush=True)


def assemble(root, corpus):
    expected=60 if corpus else 6
    mode="corpus" if corpus else "controls"
    descriptions=[json.loads((root/"clips"/f"{idx:02d}.json").read_text()) for idx in range(1,expected+1)]
    write_json(root/"calibration.json",camera_calibration())
    # Ship source and a relative command so optical integration can be independently rerun.
    code_dir=root/"renderer"
    code_dir.mkdir(exist_ok=True)
    for name in ("scene.cpp","render.py"):
        if (SOURCE_DIR/name).resolve() != (code_dir/name).resolve():
            shutil.copyfile(SOURCE_DIR/name,code_dir/name)
    manifest={"format":"sharpstep-go2-global-shutter-1","mode":mode,"frame_count":sum(d["frame_count"] for d in descriptions),
              "rgb_pair_count":sum(d["frame_count"]*len(d["exposure_ms"]) for d in descriptions),
              "split_counts":{split:sum(d["split"]==split for d in descriptions) for split in sorted({d["split"] for d in descriptions})},
              "camera":"calibration.json","renderer":["renderer/render.py","renderer/scene.cpp"],
              "index":"Indexed fields share the frame array dimension. Row i links clip_id, frame_id[i], reference_s[i], trajectory, targets, depths and exposures.",
              "clips":descriptions}
    convergence=[{"clip_id":d["clip_id"],**row} for d in descriptions for row in d["quadrature_convergence"]]
    if convergence:
        report={"criterion":"Per evaluated centre/exposure MAE <=0.25 and p99 absolute <=2 RGB uint8 levels; report worst pixel.",
                "pass":all(r["mae_u8"]<=.25 and r["p99_abs_u8"]<=2 for r in convergence),
                "max_frame_mae_u8":max(r["mae_u8"] for r in convergence),
                "max_frame_p99_u8":max(r["p99_abs_u8"] for r in convergence),
                "max_pixel_u8":max(r["max_abs_u8"] for r in convergence),"checks":convergence}
        write_json(root/"convergence.json",report)
        manifest["convergence"]="convergence.json"
    write_json(root/"manifest.json",manifest)
    paths={"calibration.json","manifest.json","renderer/render.py","renderer/scene.cpp"}
    if convergence: paths.add("convergence.json")
    for d in descriptions:
        paths.update(d["artifact_sha256"]); paths.update((d["motion"],d["motion_metadata"],f"clips/{d['clip_id']}.json"))
        for f,expected_sha in d["artifact_sha256"].items():
            if digest(root/f)!=expected_sha: raise ValueError(f"Failed SHA-256 verification on {f}")
    target=root/"render-sha256.txt"
    target.write_text("".join(f"{digest(root/p)}  {p}\n" for p in sorted(paths)))
    print(f"Verified {len(paths)} files; {manifest['frame_count']} centres, {manifest['rgb_pair_count']} pairs.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--corpus",action="store_true")
    p.add_argument("--samples",type=int,default=DEFAULT_SAMPLES)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--clip",help="two digit clip ID")
    group.add_argument("--assemble",action="store_true")
    args=p.parse_args()
    if args.samples<2: p.error("Use at least two subframes per exposure")
    root=args.root.resolve()
    if args.assemble: assemble(root,args.corpus)
    else: render_clip(root,args.clip.zfill(2),args.corpus,args.samples,True)


if __name__=="__main__": main()
