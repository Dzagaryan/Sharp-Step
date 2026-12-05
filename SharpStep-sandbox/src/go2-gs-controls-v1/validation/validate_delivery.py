"""Standalone consumer QA for SharpStep GS controls and corpus, with no renderer imports."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numpy.lib import format as npformat

from validate_geometry import analytic_depth_ids, motion_metrics, reprojection, sample_pose, rotations

HW = (216, 384)
K = np.array([[276., 0., 191.5], [0., 276., 107.5], [0., 0., 1.]])
INTERVALS = [(.4, .8, 3), (.4, .8, 4), (1.5, 2., 5), (4., 6., 2)]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Checks:
    def __init__(self):
        self.failures = []
        self.counts = {}
        self.metrics = {}

    def check(self, condition, label, **detail):
        self.counts[label] = self.counts.get(label, 0) + 1
        if not condition:
            self.failures.append({"check": label, **detail})


def validate_intervals(c, pose, meta, clip):
    intervals = meta["intervals"]
    t = pose["time_s"]
    p = pose["camera_position_m"]
    orientation = rotations(pose["camera_orientation_wxyz"])
    axes = {"roll": 0, "pitch": 1, "yaw": 2,
            "lateral": 1, "longitudinal": 0, "forward": 0,
            "x": 0, "y": 1, "z": 2}
    seen = set()
    for step in intervals:
        axis = step['axis']
        target = step.get("speed_deg_s" if clip == "02" else "speed_m_s", 0)
        if not target:
            continue
        i = axes[axis]
        a, b = step["start_s"], step["end_s"]
        use = np.flatnonzero((t>a+.01) & (t<b-.01))
        c.check(len(use)>=2, "motion_segment_duration", segment=step)
        if len(use)<2:
            continue
        left, right = use[0], use[-1]
        if clip == "02":
            change = np.rad2deg((orientation[left].inv()*orientation[right]).as_rotvec())
        else:
            change = orientation[left].inv().apply(p[right]-p[left])
        speed = change/(t[right]-t[left])
        relative = float(np.linalg.norm(speed-np.eye(3)[i]*target)/abs(target))
        c.check(relative<=.03, "segment_axis_and_signed_speed", segment=step, speed=speed.tolist())
        seen.add((i, round(abs(target), 3)))
    required = {(i,s) for i in (range(3) if clip=="02" else (0,1))
                for s in ((25.,75.) if clip=="02" else (.15,.45))}
    c.check(seen==required, "all_axis_speed_combinations", actual=sorted(seen))


def validate_motion(c, root, clip, n, controls):
    stem = root/'motion'/clip
    meta = read(stem.with_suffix('.json'))
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as data:
        pose = {name:data[name] for name in ["time_s","camera_position_m","camera_orientation_wxyz","reference_s"]}
        names = set(data.files)
    t, pos, quat, ref = (pose[k] for k in ("time_s","camera_position_m","camera_orientation_wxyz","reference_s"))
    c.check(pos.shape==(len(t),3) and quat.shape==(len(t),4), "pose_shape")
    c.check(np.isfinite(t).all() and np.isfinite(pos).all() and np.isfinite(quat).all()
            and np.all(np.diff(t)>0), "finite_ordered_pose")
    c.check(ref.shape==(n,) and np.allclose(np.diff(ref),1/30,rtol=0,atol=1e-6), "native_reference_clock")
    c.check(t[0]<=ref[0]-.010+1e-9 and t[-1]>=ref[-1]+.010-1e-9,"exposure_supported")
    m = motion_metrics(pose, ref)
    c.metrics['motion'] = m
    c.check(m['quaternion_norm_max_error']<=2e-5,"unit_quaternions")
    if controls and clip in ("01","02"):
        c.check(m['max_origin_drift_m']<=2e-5,"fixed_optical_origin")
    if controls and clip in ("01","03"):
        ceiling = .001 if clip=="01" else .01
        c.check(m['max_relative_angle_deg']<=ceiling,"fixed_orientation")
    if controls and clip=="01":
        c.check(m['max_origin_drift_m']<=1e-5,"static_movement")
    if controls and clip=="03":
        c.check(m['max_axis_excursion_m']<=.1505,"translation_amplitude")
    if controls and clip=="02":
        d = (rotations(quat)[0].inv()*rotations(quat)).as_rotvec()
        c.check(float(np.max(np.abs(np.rad2deg(d))))<=10.05,"rotation_amplitude")
    if controls and clip in ("02","03"):
        validate_intervals(c,pose,meta,clip)
    if controls and clip in ("04","06"):
        c.check(.32 <= m['horizontal_net_speed_m_s'] <= .48,"walking_speed")
    if controls and clip=="05":
        c.check(38<=abs(m['heading_change_deg'])<=52,"turn_heading")
        c.check(max(m['horizontal_first_last_0.3_s_speed_m_s'])<=.12,"turn_start_and_end_stand")
        c.check(m['peak_horizontal_0.3_s_speed_m_s']>=.2,"turn_has_translation")
    if not controls or clip not in ("01","02","03"):
        c.check(all(any(k in names for k in group) for group in
                    [("imu",),("joints","joint_pos_rad"),("contacts_n",),
                     ("body_command_m_s_rad_s","command"),("joint_target_issued_rad","joint_target_rad")]),
                "recorded_telemetry", available=sorted(names))
    return pose,ref


def shutter_arrays(c, data, ref, ms):
    key = f"exposure_{ms}ms_"
    a,b,s,w = (data[key+x] for x in ['start_s','end_s','subframe_s','weights'])
    duration = ms/1000
    n = len(ref)
    c.check(a.shape==b.shape==(n,) and s.shape==(n,w.size) and w.ndim==1, "shutter_shapes", shutter_ms=ms)
    c.check(np.allclose(a,ref-duration/2,rtol=0,atol=1e-6) and
            np.allclose(b,ref+duration/2,rtol=0,atol=1e-6),"GS_shutter_interval",shutter_ms=ms)
    c.check(np.all(w>=0) and abs(w.sum()-1)<1e-9 and np.all(np.diff(s,axis=1)>0)
            and np.all((s>=a[:,None]) & (s<=b[:,None]))
            and np.allclose(s@w,ref,rtol=0,atol=1e-6),"quadrature_times_weights",shutter_ms=ms)
    return s,w


def bundle_path(root, rel):
    path = root/rel
    if Path(rel).is_absolute() or not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
        raise ValueError(f"Invalid nonportable package path {rel!r}")
    return path


def validate_frames(c,root,clip,pose,ref,shutters,controls):
    source = root/'frames'/f'{clip}.npz'
    scene = read(root/'scenes'/f'{clip}.json')
    t,p,q = (pose[k] for k in ("time_s","camera_position_m","camera_orientation_wxyz"))
    n = len(ref)
    with np.load(source, allow_pickle=False) as data:
        ids = data['frame_id']
        c.check(np.issubdtype(ids.dtype,np.integer) and np.array_equal(ids,np.arange(n)), "sequential_frame_ids")
        c.check(np.allclose(data['reference_s'],ref,rtol=0,atol=1e-6), "frames_match_motion_clock")
        rgb=data['target']
        c.check(rgb.shape==(n,*HW,3) and rgb.dtype==np.uint8, "target_rgb_8bit")
        first_rgb = rgb[0].copy()
        if controls and clip=="01":
            c.check(np.all(rgb==first_rgb),"static_target_identical")
        for ms in shutters:
            image = data[f'blur_{ms}ms']
            c.check(image.shape==rgb.shape and image.dtype==np.uint8,"blur_rgb_8bit",shutter_ms=ms)
            shutter_arrays(c,data,ref,ms)
            if controls and clip=="01":
                c.check(np.array_equal(image,rgb),"static_exposure_identity",shutter_ms=ms)
        del image,rgb
        z,valid,labels = data['depth_z_m'],data['depth_valid'],data['object_id']
        c.check(z.dtype==np.float32 and z.shape==(n,*HW) and valid.shape==z.shape and valid.dtype==np.bool_,"depth_contract")
        c.check(labels.dtype==np.uint8 and labels.shape==z.shape,"object_label_shape")
        c.check(np.all((z[valid]>0)&np.isfinite(z[valid])) and np.all(valid.mean(axis=(1,2))>.8),"valid_optical_depth")
        c.check(np.all(np.isin(labels,[1,2,3,4,5,6])),"object_label_domain")
        c.metrics['initial_objects']={}
        for low,high,idx in INTERVALS:
            visible=(labels[0]==idx)&valid[0]
            count=int(visible.sum())
            median=float(np.median(z[0][visible])) if count else None
            c.metrics['initial_objects'][str(idx)]={'pixels':count,'median_z_m':median}
            if controls:
                c.check(count>=8 and low-.03<=(median or -1)<=high+.03,"initial_object_depth",id=idx,pixels=count,median=median)
        if controls and clip=="05":
            centroid=[]
            for row in labels:
                columns=np.nonzero(row==3)[1]
                centroid.append(float(columns.mean()) if len(columns) else None)
            visible=np.array([v for v in centroid if v is not None])
            crossing=bool(centroid[0] is not None and (len(visible)<n or np.ptp(visible)>=8))
            c.check(crossing,"moving_box_field_of_view")
            c.metrics['box_visibility']={'visible_frames':len(visible),'horizontal_centroid_range_px':float(np.ptp(visible)) if len(visible) else None}
        row,col=np.mgrid[2:HW[0]:5,2:HW[1]:5].reshape(2,-1)
        overlap=0; hits=0; agree=[]; depth_res=[]
        sample_indices=[0,n//4,n//2,3*n//4,n-2]
        for i in sample_indices:
            pose_i=sample_pose(t,p,q,ref[i])
            pose_j=sample_pose(t,p,q,ref[i+1])
            count,within=reprojection(z[i],z[i+1],labels[i],labels[i+1],K,pose_i,pose_j)
            overlap+=count; hits+=within
            d,lab=analytic_depth_ids(scene,pose_i,K,col,row)
            m=valid[i,row,col]
            agree.append(np.mean(lab[m]==labels[i,row[m],col[m]]))
            depth_res.append(np.mean(np.abs(d[m]-z[i,row[m],col[m]])<=np.maximum(.002,d[m]*.005)))
        c.check(overlap>=100 and hits>=.90*overlap,"visible_cross_frame_reprojection",samples=overlap,within=hits)
        c.check(min(agree)>=.99 and min(depth_res)>=.99,"independent_raycast_depth_id",
                min_object_agreement=float(min(agree)),min_depth_agreement=float(min(depth_res)))
        c.metrics['geometry']={'paired_visible_samples':overlap,'within_depth_tolerance':hits,
                               'minimum_raycast_object_agreement':float(min(agree)),
                               'minimum_raycast_depth_agreement':float(min(depth_res))}
        return {'scene':scene,'first_rgb_range':[int(first_rgb.min()),int(first_rgb.max())]}


def npy_header(fp):
    version=npformat.read_magic(fp)
    if version==(1,0):
        shape,fortran,dt=npformat.read_array_header_1_0(fp)
    elif version==(2,0):
        shape,fortran,dt=npformat.read_array_header_2_0(fp)
    else:
        raise ValueError(f'Unsupported npy header {version}')
    if fortran or dt.hasobject:
        raise ValueError('Audit files require C-contiguous arrays without pickle')
    return shape,dt


def read_sample(fp, shape, dtype):
    count=int(np.prod(shape))*dtype.itemsize
    raw=fp.read(count)
    if len(raw)!=count:
        raise ValueError(f'truncated sample: {len(raw)}/{count}')
    return np.frombuffer(raw,dtype=dtype).reshape(shape)


def audit_subframes(c,root,clip,pose,scene):
    t,p,q=(pose[k] for k in ("time_s","camera_position_m","camera_orientation_wxyz"))
    row,col=np.mgrid[2:HW[0]:11,2:HW[1]:11].reshape(2,-1)
    results={}
    for ms in (10,20):
        src=root/'subframes'/f'{clip}-{ms}ms.npz'
        with np.load(src,allow_pickle=False) as audit, np.load(root/'frames'/f'{clip}.npz',allow_pickle=False) as frames:
            ids=audit['frame_id']; subtime=audit['subframe_s']; w=audit['weights']
            c.check(ids.shape==(10,) and len(set(ids))==10 and np.all((ids>=0)&(ids<len(pose['reference_s']))),"ten_frame_ids",shutter_ms=ms)
            if ms==10: common_ids=ids.copy()
            else: c.check(np.array_equal(ids,common_ids),"same_audited_ids_both_exposures")
            s0,w0=shutter_arrays(c,frames,pose['reference_s'],ms)
            c.check(np.array_equal(subtime,s0[ids]) and np.array_equal(w0,w),"audit_clock",shutter_ms=ms)
            expected=frames[f'blur_{ms}ms'][ids]
        with ZipFile(src) as zf, zf.open('linear_rgb.npy') as pixels, zf.open('depth_z_m.npy') as depth:
            rgb_shape,ftype=npy_header(pixels)
            z_shape,ztype=npy_header(depth)
            c.check(rgb_shape==(10,len(w),*HW,3) and ftype==np.float32,"raw_subframe_shape")
            c.check(z_shape==(10,len(w),*HW) and ztype==np.float32,"subframe_depth_shape")
            maximum=0; bad_pixels=0; worst_fraction=1.
            for i, frame in enumerate(ids):
                integral=np.zeros((*HW,3),np.float64)
                for j, weight in enumerate(w):
                    rgb=read_sample(pixels,(*HW,3),ftype)
                    z=read_sample(depth,HW,ztype)
                    c.check(np.isfinite(rgb).all() and rgb.min()>=0 and rgb.max()<=1,
                            "linear_subframe_values",frame=int(frame),sample=j)
                    integral+=rgb.astype(np.float64)*weight
                    xyz=sample_pose(t,p,q,subtime[i,j])
                    actual,_=analytic_depth_ids(scene,xyz,K,col,row)
                    worst_fraction=min(worst_fraction,float(np.mean(np.abs(actual-z[row,col])<=np.maximum(.002,actual*.005))))
                result=np.rint(np.clip(integral,0,1)*255).astype(np.int16)
                residual=np.abs(result-expected[i].astype(np.int16))
                bad_pixels+=int(np.count_nonzero(residual))
                maximum=max(maximum,int(residual.max()))
            c.check(maximum==0,"subframe_integral_exact",shutter_ms=ms,maximum_lsb=maximum,failing_channels=bad_pixels)
            c.check(worst_fraction>=.99,"independent_subframe_depth_reprojection",worst_fraction=worst_fraction)
            c.check(not pixels.read(1) and not depth.read(1),"payload_size_matches_header")
            results[str(ms)]={'frame_ids':ids.tolist(),'samples_per_exposure':len(w),'max_rgb_lsb_error':maximum,
                              'mismatched_channels':bad_pixels,'min_independent_depth_agreement':worst_fraction}
    c.metrics['portable_subframe_recovery']=results


def inspect_clip(root,clip,controls=True,motion_only=False):
    c=Checks()
    n=120 if controls else 150
    try:
        pose,ref=validate_motion(c,root,clip,n,controls)
        if not motion_only:
            out=validate_frames(c,root,clip,pose,ref,(10,20) if controls else (20,),controls)
            if controls and clip=='05':
                audit_subframes(c,root,clip,pose,out['scene'])
    except (OSError,ValueError,IndexError,KeyError,TypeError,EOFError) as e:
        c.failures.append({'check':'delivery_structure','error':str(e)})
    return {'passed':not c.failures,'counts':c.counts,'metrics':c.metrics,'failures':c.failures}


def relative_payloads(descr):
    return [descr[k] for k in ('scene','frames','motion','motion_metadata')] + descr['subframe_records']


def validate_package(c,root,controls):
    manifest=read(root/'manifest.json')
    cal=read(bundle_path(root,manifest["camera"]))
    c.check(cal['resolution_wh']==[384,216] and cal['fps']==30 and cal['readout_ms']==0,"calibration_size_shutter")
    c.check(np.allclose(cal['K'],K) and cal['distortion_model']=='none' and not any(cal['distortion_coefficients']),
            "pinhole_projection")
    c.check(cal['world_axes'] and cal['camera_axes']=='FLU' and cal['optical_axes'] and cal['depth']
            and np.array_equal(cal['flu_to_optical_R'],[[0,-1,0],[0,0,-1],[1,0,0]]),"FLU_optical_basis")
    c.check(np.allclose(cal['camera_to_body_translation_m'],[.15,0,.15]) and
            np.allclose(cal['camera_to_body_quaternion_wxyz'],[1,0,0,0]),"mini_mount")
    c.check(cal['gain']==1 and cal['color_model'] and cal['crop_xywh']==[0,0,384,216] and cal['resize']=='none',
            "gain_color_and_crop")
    clips=manifest['clips']
    clip_count,centers,pairs=(6,720,1440) if controls else (60,9000,9000)
    c.check((len(clips),manifest['frame_count'],manifest['rgb_pair_count'])==(clip_count,centers,pairs),"package_cardinality")
    c.check({d['clip_id'] for d in clips}=={f"{i:02d}" for i in range(1,clip_count+1)},"complete_clip_id_set")
    c.check(len(set(d['seed'] for d in clips))==clip_count,"unique_seeds")
    for p in root.rglob('*'):
        c.check(not p.is_symlink(),"no_external_symlinks",path=str(p.relative_to(root)))
    checksums={}
    for line in (root/'render-sha256.txt').read_text().splitlines():
        promised,name=line.split(maxsplit=1)
        path=bundle_path(root,name)
        c.check(name not in checksums,"unique_checksum_path",file=name)
        checksums[name]=digest(path)
        c.check(checksums[name]==promised,"file_checksum",file=name)
    for d in clips:
        for rel in relative_payloads(d)+[f"clips/{d['clip_id']}.json"]:
            c.check(bundle_path(root,rel).is_file() and rel in checksums,"all_referenced_payloads",file=rel)
        for path,expected in d['artifact_sha256'].items():
            c.check(checksums.get(path)==expected,"manifest_matches_actual_hash",file=path)
        c.check(read(root/f"clips/{d['clip_id']}.json")==d,"manifest_matches_clip",clip=d['clip_id'])
    if 'convergence' in manifest:
        conv=read(bundle_path(root,manifest['convergence']))
        rows=conv['checks']
        c.check(rows and all(r['mae_u8']<=1 and r['p99_abs_u8']<=6 for r in rows),"independent_quadrature_tolerance")
        c.check(conv['pass'] is True,"producer_quadrature_tolerance")
        if controls:
            c.check({r['clip_id'] for r in rows}>=set(['02','03','05']) and
                    {r['exposure_ms'] for r in rows}=={10,20},"convergence_moving_cases")
        c.metrics['convergence']={'checks':len(rows),'max_mean_u8':conv['max_frame_mae_u8'],'max_p99_u8':conv['max_frame_p99_u8']}
    elif controls:
        c.check(False,"quadrature_convergence_missing")
    if controls:
        common_static_scene=[]
        for d in clips:
            s=read(bundle_path(root,d['scene']))
            common_static_scene.append((s['seed'],s['objects'],s['wall_x_m'],s['illumination']))
        # Scenarios 1 through 3 share exactly the initial standing origin and scene.
        c.check(common_static_scene[0]==common_static_scene[1]==common_static_scene[2],"same_scene_synthetic_controls")
        c.check(len({row[0] for row in common_static_scene})==1 and
                len({row[3] for row in common_static_scene})==1,"fixed_light_texture_control")
    else:
        design=read(root/'design.json')
        design_rows={r['clip_id']:r for r in design['clips']}
        c.check(len(design_rows)==60 and len({r['trajectory_group_id'] for r in design_rows.values()})==60,
                "independent_physical_groups")
        splits=manifest['split_counts']
        c.check(splits=={"test":10,"train":40,"validation":10},"predeclared_40_10_10",actual=splits)
        for d in clips:
            orig=design_rows[d['clip_id']]
            m=read(bundle_path(root,d['motion_metadata']))
            c.check(all(d[k]==orig[k] for k in ('split','seed','scene_seed')) and orig['seed']==m['seed'],
                    "design_render_motion_alignment",clip=d['clip_id'])
        c.metrics['splits']=splits
    c.metrics['delivery_hashes']={'files':len(checksums),'SHA256SUMS_digest':digest(root/'render-sha256.txt')}


def write_report(path, report):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    temp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--corpus',action='store_true')
    p.add_argument('--motion-only',action='store_true')
    p.add_argument('--clip',action='append')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    controls=not args.corpus
    keys=args.clip or [f"{i:02d}" for i in range(1,(6 if controls else 60)+1)]
    package=Checks()
    root=args.root.resolve()
    if not args.clip and not args.motion_only:
        try:
            validate_package(package,root,controls)
        except (OSError,ValueError,IndexError,KeyError,TypeError,EOFError) as e:
            package.failures.append({'check':'delivery_manifest_or_payload','error':str(e)})
    checks={}
    for clip in keys:
        checks[clip]=inspect_clip(root,clip,controls,args.motion_only)
        print(f"{clip} {'pass' if checks[clip]['passed'] else 'fail'}",flush=True)
    passed=not package.failures and all(c['passed'] for c in checks.values())
    script=Path(__file__).resolve()
    report={'kind':'controls' if controls else 'corpus','mode':'motion' if args.motion_only else 'RGB+motion',
            'complete_delivery_checked':not args.clip and not args.motion_only,'passed':passed,
            'implementation_sha256':{f.name:digest(f) for f in (script,script.parent/'validate_geometry.py')},
            'package':{'metrics':package.metrics,'counts':package.counts,'failures':package.failures},'clips':checks}
    write_report(args.output,report)
    print('PASS' if passed else 'FAIL',args.output,flush=True)
    return 0 if passed else 1


if __name__=='__main__':
    sys.exit(main())
