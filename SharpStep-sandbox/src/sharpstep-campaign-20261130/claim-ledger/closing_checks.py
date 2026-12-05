"""Independent checks for later motor controls, camera deployment and reconstruction results."""
from collections import defaultdict
from pathlib import PurePosixPath
import hashlib
import json
import tarfile

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def close(value, target, eps=1e-6):
    np.testing.assert_allclose(value, target, rtol=0, atol=eps)


def motor(base):
    folder = base / "go2-predictor-controls"
    stamps = read(folder / "received/clock.json")
    saved = read(folder / "delivery-results.json")
    assert len(stamps) == len(list((folder / "received").glob("*.npz"))) == 367
    out = {}
    for h in (20, 50):
        ref = saved["horizons"][str(h)]
        timely = sum(v["age_ms"] <= h for v in stamps.values())
        equal, counts = 0, []
        scores = defaultdict(list)
        for key in stamps:
            with np.load(folder / f"received/{key}.npz") as pack, np.load(base / f"go2-early-pixel-ipc/residual/records/test/{key}.npz") as truth:
                np.testing.assert_array_equal(pack["past_id"], truth["past_id"])
                selected = truth["ids"+str(h)]
                seen = truth["obs"+str(h)]
                equal += np.array_equal(pack[f"{h}_routed"], pack[f"{h}_routed_no_last_pub"])
                counts.append(len(seen))
                for label in ref["errors"]:
                    predicted = pack[f"{h}_{label}"][selected]
                    if len(seen):
                        scores[label].append(np.linalg.norm(seen-predicted, axis=1).mean() * .4)
        assert [timely,equal,sum(counts),np.count_nonzero(counts)] == [ref["on_time"],ref["identical_to_previous_pub"],ref["verified"],ref["has_goal"]]
        for label, per_window in scores.items():
            close(np.mean(per_window,dtype=np.float64),ref["errors"][label]["mean"])
        out[h] = {"timely":timely,"equal_previous_message":int(equal),"truth_points":sum(counts),"arms":len(scores)}
    return {"status":"verified","rows":out}


def camera_noise(base):
    folder = base/"camera-evidence/captured-noise"
    report = read(folder / "results.json")
    cases = defaultdict(list)
    for path in sorted((folder / "scores").glob("*/*.json")):
        cases[path.parent.name].append(read(path))
    assert len(cases)==8 and all(len(w)==11 for w in cases.values())
    fields = ("expected_adc","independent_1","corrected_2","full")
    count = 0
    for iso, saved in report["groups"].items():
        for cand, peer in (("compact_profile","classic_profile"),("compact_profile","compact_fixed")):
            for field in fields:
                effects = []
                for windows in cases.values():
                    def sum_mse(method):
                        rows = [w[iso]["methods"][method] for w in windows]
                        return np.mean([r["full_mse"] if field=="full" else r["sites"][field] for r in rows])
                    effects.append(10*np.log10(sum_mse(peer)/sum_mse(cand)))
                close(np.mean(effects),saved["effects"][cand+"_vs_"+peer][field]["db"]["mean"])
                count += 1
    return {"status":"verified","site_or_full_rgb_contrasts":count,"missions":len(cases),"windows":88}


def raw_geometry(base):
    out = {}
    for name, source, table, count in (("raw-exposure-inverse","test","table",45),
                                       ("raw-history-registration","confirm/scores","static_table",30)):
        root = base/name
        expected = read(root/("test-summary.json" if count==45 else "confirm/summary.json"))[table]
        ranks = defaultdict(list)
        for path in sorted((root/source).glob("*/*.json")):
            ranks[path.parent.name].append(read(path)["result"])
        assert len(ranks)==count and all(len(w)==2 for w in ranks.values())
        for method, row in expected.items():
            for m in ("db","epe","ret"):
                values = [np.mean([w[method][m] for w in windows]) for windows in ranks.values()]
                close(np.mean(values),row[m],1e-5)
        out[name] = {"worlds":count,"arms":len(expected)}
    return {"status":"verified","checks":out}


def export(base):
    folder = base/"embedded-camera"
    summary = read(folder/"verification.json")
    rows = read(folder/"frame-checks.json")
    report = read(folder/"package-check.json")
    archive = folder/"sharpstep-camera-onnx.tar.gz"
    sha = lambda blob:hashlib.sha256(blob).hexdigest()
    assert sha(archive.read_bytes())==report["sha256"]
    with tarfile.open(archive) as ar:
        names = [entry.name for entry in ar]
        assert len(names)==len(set(names))
        for entry in ar:
            parts=PurePosixPath(entry.name).parts
            assert entry.isfile() and len(parts)==2 and parts[0]=="camera-onnx" and parts[1] not in ("..",".")
        refs = ar.extractfile("camera-onnx/SHA256SUMS").read().decode().splitlines()
        assert {k.split("  ",1)[1] for k in refs}=={PurePosixPath(n).name for n in names}-{"SHA256SUMS"}
        for row in refs:
            want, name = row.split("  ",1)
            blob = ar.extractfile("camera-onnx/"+name).read()
            assert sha(blob)==want
            if name != "README.md":
                assert blob==(folder/name).read_bytes()
    for name, val in summary["backends"].items():
        rr = [v for v in rows if v["name"]==name]
        assert len({(v["site"],v["start"],v["light"],v["frame"]) for v in rr})==len(rr)==432
        assert val["different"]==sum(v["different"] for v in rr) and max(v["maximum"] for v in rr)==val["max_lsb"]==1
        close(min(v["psnr_delta"] for v in rr),val["worst_frame_psnr_delta"])
    return {"status":"verified","archive_sha256":report["sha256"],"frames":432,"backends":3}


def five_archive(base):
    folder=base/"cfa-restoration"
    results=read(folder/"five-inference/results.json")
    assert results["routes"]==60 and results["windows"]==120
    for level,saved in results["levels"].items():
        for tag,d in (("five_fixed",folder/"five-inference/scores/test"), ("five",folder/"scores/test/five"),
                      ("cfa",folder/"scores/test/small")):
            clips=defaultdict(list)
            for path in d.glob("*/*.json"):
                r=read(path)["results"][level][tag]
                clips[path.parent.name].append([r["rgb"]["db"][0],r["tracks"]["standard"]["all"]["epe"]])
            assert len(clips)==60 and all(len(w)==2 for w in clips.values())
            vals=np.mean([np.mean(w,axis=0) for w in clips.values()],axis=0)
            close(vals,np.asarray(saved["means"][tag])[[0,4]])
    return {"status":"verified","worlds":60,"windows_per_arm":120,"modes":3}


def navigation(base):
    import cv2
    import h5py
    from scipy.spatial.transform import Rotation, Slerp

    root=base/"physical-continuous-vo"
    report=read(root/"results.json")
    wheel=read(root/"wheel/results.json")
    cache=base.parents[1]/"cache/octosense"
    with np.load(cache/"calibration-channels/channels.npz") as calibration:
        size=(480,364)
        resize=np.diag([*(np.array(size)/calibration["resolution"]),1])
        stereo=np.linalg.inv(calibration["right_to_left"])
        Rleft=cv2.stereoRectify(resize@calibration["left_intrinsics"],calibration["left_dist"],
            resize@calibration["right_intrinsics"],calibration["right_dist"],size,
            stereo[:3,:3],stereo[:3,3],alpha=0)[0]
    with np.load(root/"wheel/output-paths.npz") as data:
        ts=data["ts"]
        paths={k:data[k] for k in wheel["metrics"]}
    with h5py.File(cache/"short/data.h5","r") as source:
        lidar=source["ouster/odom/map_T_lidart"][:]
        clock=source["ouster/odom/t"][:]
        camera_to_lidar=source["ouster/imgl_T_ouster"][:]
    rectify=np.eye(4)
    rectify[:3,:3]=Rleft
    sensor=np.linalg.inv(rectify@camera_to_lidar)
    rotations=Slerp(clock,Rotation.from_matrix(lidar[:,:3,:3]))(ts).as_matrix()
    centered=np.array([np.interp(ts,clock,x) for x in lidar[:,:3,3].T]).T+rotations@sensor[:3,3]
    target=(centered-centered[0])@(rotations[0]@sensor[:3,:3])
    assert len(ts)==1601 and 79.9<ts[-1]-ts[0]<80.1
    def verify(path,metrics):
        error=np.linalg.norm(path[:,:3,3]-target,axis=1)
        close([error[-1],np.sqrt(np.mean(error**2))],[metrics["terminal_m"],metrics["ate_rmse_m"]],2e-6)
    for name,value in paths.items():
        verify(value,wheel["metrics"][name])
    for name,row in report["short"].items():
        mode=name.split("+")[0]
        with np.load(root/f"test/short-31-111-{mode}-20-0.2-{int('+gyro' in name)}.npz") as frames:
            np.testing.assert_array_equal(frames["ts"],ts)
            verify(frames["T"],row)
    assert all(v["n"]==2401 for v in report["long"].values())
    return {"status":"verified","short_poses":len(ts),"lidar_trajectory_checks":len(paths)+len(report["short"]),
            "long_poses_per_path":2401,"long_metric_reference":False}


def actuator(base):
    root=base/"low-level-actuator-scale"
    path=root/"test"
    report=read(path/"results.json")["horizons"]
    per=read(path/"families.json")
    assert len(per)==96 and len({(r["id"],r["horizon"]) for r in per})==96
    frozen=read(root/"frozen.json")
    assert frozen["train_families"]==174
    assert all(hashlib.sha256((root/k).read_bytes()).hexdigest()==v for k,v in frozen["sha256"].items())
    out={}
    with np.load(path/"predictions.npz") as data:
        assert len(set(data["id"]))==48
        for period in (20,50):
            k=f"{period}_"
            true=np.stack([data[k+"policy"],data[k+"hold"]],axis=1)
            preds=np.stack([data[k+"policy_hat"],data[k+"hold_hat"]],axis=1)
            base_pred=data[k+"mid"][:,None]
            previous=np.linalg.norm(true-base_pred,axis=-1).mean(axis=(1,2))
            informed=np.linalg.norm(true-preds,axis=-1).mean(axis=(1,2))
            delta=previous-informed
            stored=report[str(period)]["gain"]
            close(np.mean(delta),stored["mean"],1e-10)
            out[period]=np.mean(delta).item()
    return {"status":"verified","families":48,"horizons":2,"gain_px192":out}
