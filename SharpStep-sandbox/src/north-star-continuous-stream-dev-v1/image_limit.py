"""Compare the same calibrated tracker on six singly or jointly idealized exposures."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from build import ROOT, paths, fp, load_motion, read
from optics import Camera, FRACTIONS, to_uint8
import importlib.util
spec = importlib.util.spec_from_file_location('continuous_stream_score', ROOT/'score.py')
stream_score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stream_score)
track_windows = stream_score.track_windows
stats_spec = importlib.util.spec_from_file_location("continuous_stream_stats", ROOT/"summarize.py")
stats_module = importlib.util.module_from_spec(stats_spec)
stats_spec.loader.exec_module(stats_module)
interval = stats_module.interval

def simulate(route):
    case = paths(route, "Sm6x")
    seed = read(case/"identity.json")["scene_seed"]
    event = read(case/"controller.json")["signal_s"]
    _, pose = load_motion(case)
    camera = Camera(seed, "stop", event, 1)
    methods = ["sharp", "noise2", "noise8", "blur2", "blur8", "raw2", "raw8"]
    tracks = {name:([], []) for name in methods}
    with np.load(ROOT/"cache"/(route+".npz")) as z:
        data = {k:z[k] for k in ("sharp","depth","pos","rot","center","raw2","raw8")}
    def observe(name, rgb):
        digests, frames = tracks[name]
        digests.append(fp(rgb))
        frames.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    try:
        for i, center in enumerate(data["center"]):
            view = camera.world.view
            view.atlas = camera.world.atlas["stop" if center>=event else "go"]
            view.paint(data["pos"][i], data["rot"][i])
            ideal = view.linear.copy()
            np.testing.assert_array_equal(to_uint8(ideal), data["sharp"][i])
            observe("sharp", data["sharp"][i])
            for ms in (2,8):
                times = center+FRACTIONS*ms/1000
                xyz, rot = pose(times)
                total = np.zeros((216,384,3),dtype="f8")
                camera.strip.submit(total,times,xyz,rot).result()
                linear = total/24
                camera.noise.prepare(i,ms)
                measured = camera.noise.acquire(linear,i,ms)
                np.testing.assert_array_equal(measured,data["raw"+str(ms)][i])
                observe("raw"+str(ms),measured)
                observe("blur"+str(ms),to_uint8(linear))
                camera.noise.prepare(i,ms)
                observe("noise"+str(ms),camera.noise.acquire(ideal,i,ms))
    finally:
        camera.close()
    windows = [w for w in track_windows(data,tracks) if w["first"]!=90]
    reference = read(ROOT/"scores-joint"/(route+".json"))["windows"]
    for w, old in zip(windows,reference):
        assert (w["reference_sha"],w["eligible"])==(old["reference_sha"],old["eligible"])
        for ms in (2,8):
            assert w["scores"]["raw"+str(ms)]==old["scores"][f"F{ms}/raw"]
    return {"route":route,"windows":windows}

def summary(folder):
    states = {}
    for p in sorted(folder.glob("acquisition-confirm-*.json")):
        record=read(p)
        valid=[w for w in record["windows"] if w["eligible"]]
        states[p.stem]={m:{k:float(np.mean([v["scores"][m][k] for v in valid])) for k in ("epe","retention")} for m in valid[0]["scores"]}
    assert len(states)==12
    methods=list(next(iter(states.values())).keys())
    means={m:{k:interval([v[m][k] for v in states.values()]) for k in ("epe","retention")} for m in methods}
    contrasts={}
    for ms in ("8","2"):
        for a,b in [(f"raw{ms}","sharp"),(f"raw{ms}",f"noise{ms}"),(f"raw{ms}",f"blur{ms}"),(f"noise{ms}","sharp"),(f"blur{ms}","sharp")]:
            contrasts[f"{a} → {b}"]={k:interval([(1 if k=="epe" else -1)*(v[a][k]-v[b][k]) for v in states.values()]) for k in ("epe","retention")}
    return {"states":states,"means":means,"contrasts":contrasts}

if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--output",default=ROOT/"image-limit",type=Path)
    args.add_argument("--summary",type=Path)
    args.add_argument("routes",nargs="*")
    cmd=args.parse_args()
    if cmd.summary:
        cmd.summary.write_text(json.dumps(summary(cmd.output),indent=2,allow_nan=False,ensure_ascii=False)+"\n")
    else:
        cmd.output.mkdir(parents=True,exist_ok=True)
        for route in cmd.routes or [p.stem for p in sorted((ROOT/"cache").glob("*.npz"))]:
            result=simulate(route)
            (cmd.output/(route+".json")).write_text(json.dumps(result,allow_nan=False,separators=(",",":"))+"\n")
            print(route,flush=True)
