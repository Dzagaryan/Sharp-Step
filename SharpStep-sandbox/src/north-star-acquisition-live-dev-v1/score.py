"""Verify all camera, actor and physics records using independent restoration and acquisition replays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

import numpy as np

import replay

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
previous_file = RUNS / "north-star-readout-live-dev-v1/score.py"
module_spec = importlib.util.spec_from_file_location("published_score", previous_file)
previous = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(previous)
early = previous.early
phase = previous.phase
read = phase.read
D = read(ROOT/"design.json")
SPECS = {c["clip_id"]: c for c in D["clips"]}
for module in (previous, early, phase):
    module.ROOT = ROOT
    module.D = D
phase.SPECS = previous.SPECS = SPECS
phase.ARM = D["arms"]


def aggregate_stage(picks, metric):
    return previous.quant([x for r in picks for x in r["stages_ms"][metric]])


def score(row):
    folder = ROOT/"cases"/"-".join(row)
    assert (folder/"finished.txt").exists()
    e = read(folder/"acquisition-evidence.json")
    selected = read(ROOT/"selected.json")
    candidate = row[2].endswith("x")
    assert e["radiance_enabled"] == (candidate and selected["radiance"])
    assert e["shot_enabled"] == (candidate and selected["shot"])
    assert e["shot_class"] == ("shot_readout.PreparedTileNoise" if e["shot_enabled"] else "tile_noise.TileNoise")
    assert e["controller_cpu"] == [8,9]
    assert e["filter_implementation"] == "optimized.filter_rgb_exact"
    assert e["filter_thread"] == dict(cpu=[10], cv_threads=1, rounding=0, light=1000, shape=[216,384,3])
    assert e["filter_binary_sha"] == hashlib.sha256((RUNS/"north-star-readout-bench-v1/filter.so").read_bytes()).hexdigest()
    s = phase.score_case(row,ROOT)
    assert e["filter_calls"] == [[i,ms] for i,ms in enumerate(s["exposures_ms"])]
    assert sorted(map(int,e["shot_timing"])) == list(range(102))
    with np.load(folder/"vision/exposure-clock.npz") as clock:
        physical_samples = clock["subframe_native_s"]
    if e["radiance_enabled"]:
        info = e["radiance"]
        base = RUNS/"north-star-radiance-readout-dev-v1"
        assert info["source_sha"] == hashlib.sha256((base/"radiance.py").read_bytes()).hexdigest()
        assert info["kernel_sha"] == hashlib.sha256((base/"libslice.so").read_bytes()).hexdigest()
        assert info["strips"] == 6 and info["render_cpus"] == "0,2,4,6,12,14"
        counts = [0]*102
        for group in info["groups"]:
            i, first, n = (group[k] for k in ("frame","first","count"))
            assert first==counts[i] and 1<=n<=24 and first+n<=24
            times = physical_samples[i,first:first+n]
            assert abs(times[0]-group["first_optical_s"])<1e-10 and abs(times[-1]-group["last_optical_s"])<1e-10
            ready = group["ready_native_s"]
            assert np.all(times<=ready+1e-9) and np.all(times>ready-.005-1e-9)
            counts[i]+=n
        assert counts == [24]*102
    else:
        assert e["radiance"] is None
    noise = [e["shot_timing"][str(i)] for i in range(102)]
    if e["shot_enabled"]:
        for r in noise:
            assert r["channels"]==216*384*3 and r["prepared_uniforms"]>=r["channels"] and 0<=r["fallback_tiles"]<=6
    s["acquisition"] = replay.audit(folder, row, SPECS[row[0]], phase, e)
    s["acquisition"].update(radiance_groups=len(e["radiance"]["groups"]) if e["radiance"] else 0,
                            fallback_tiles=sum(r.get("fallback_tiles",0) for r in noise))
    s["acquisition"].update(shot=e["shot_class"], radiance=e["radiance_enabled"], filter_calls=len(e["filter_calls"]))
    with np.load(folder/"vision/exposure-clock.npz") as clock, np.load(folder/"wall-clock.npz") as wall:
        complete = clock["capture_complete_native_s"]
        final = wall["observed_host_monotonic_s"][np.searchsorted(wall["native_time_s"], complete-1.e-9)]
        close, raw, enhanced, pub = (clock[k] for k in ("close_observed_host_s","raw_ready_host_s",
                                                       "enhanced_ready_host_s","published_host_s"))
        camera = read(folder/"vision/camera.json")["frames"]
        linear = np.array([r["linear_ready_wall_monotonic_s"] for r in camera])
        decision = np.array([r["decision_wall_monotonic_s"] for r in camera])
        intervals = {
            "final_to_linear":linear-final, "linear_to_raw":raw-linear, "raw_to_enhanced":enhanced-raw,
            "enhanced_to_decision":decision-enhanced,"decision_to_publish":pub-decision,
            "final_to_publish":pub-final,"close_to_publish":pub-close,
        }
        for key, arr in intervals.items():
            assert np.isfinite(arr).all() and (arr >= 0).all(), (row, key, float(np.min(arr)))
        np.testing.assert_allclose(sum(list(intervals.values())[:5]), intervals["final_to_publish"], atol=2e-8, rtol=0)
        s["stages_ms"] = {k:(a*1000).tolist() for k,a in intervals.items()}
        s["stages_ms"].update(**{k:[r[k] for r in noise] for k in ("read_noise_prepare_ms","read_noise_wait_ms","shot_conversion_ms")})
    return s


def one(args):
    row,out,cpu = args
    os.sched_setaffinity(0,{cpu})
    phase.save(out/"scores"/("-".join(row)+".json"),score(row))


def summarize(out):
    src={tuple(row):read(out/"scores"/("-".join(row)+".json")) for row in D["order"]}
    assert len(src)==16
    clocks=early.clocks()
    for r in src.values():
        r["budget"]=phase.paired_budget(r,clocks)
    groups={}
    for arm in D["arms"]:
        rows=[r for key,r in src.items() if key[2]==arm]
        groups[arm]=phase.aggregate_arm(rows)
        for kind in ("stop","go","all"):
            picks=[r for r in rows if kind=="all" or r["kind"]==kind]
            g=groups[arm][kind]
            g["stages"]={k:aggregate_stage(picks,k) for k in picks[0]["stages_ms"]}
            g["within6"]={k:sum(x<=6 for r in picks for x in r["stages_ms"][k]) for k in ("final_to_publish","close_to_publish")}
            g["motor"]={k:previous.quant([x for r in picks for x in r["measurements"][k]]) for k in ("common","center","native","observed")}
    prefix={}
    routes={}
    import itertools
    for route,branch in D["assignments"]:
        rows=[k for k in src if k[0]==route]
        for x,y in itertools.combinations(rows,2):
            p,q=(ROOT/"cases"/"-".join(r) for r in (x,y))
            same_inputs=x[2].rstrip("x")==y[2].rstrip("x")
            prefix["|".join(["-".join(x),"-".join(y)])]=previous.paired_prefix(p,q,same_inputs)
        for arm,kind in itertools.product(("Sm6","Pm6"),("stop","go")):
            a,b=(src[(route,branch,k,kind)] for k in (arm,arm+"x"))
            keep=("brake","budget","quality","false_ids","fallback","assigned","acks")
            routes[f"{route}/{arm}/{kind}"]=dict(
                standard={k:a[k] for k in keep}, accelerated={k:b[k] for k in keep}, slots=early.matched_slots(b,a))
    assert len(prefix)==56
    counts=dict(cases=len(src), assigned=sum(r["assigned"] for r in src.values()), acks=sum(r["acks"] for r in src.values()),
                actors=sum(r["actor_writes"] for r in src.values()), exact_physics_twins=sum(r["budget"]["exact_twin"] for r in src.values()),
                clock_doses=len(clocks), exact_linear=sum(r["acquisition"]["exact_linear"] for r in src.values()),
                exact_raw=sum(r["acquisition"]["exact_raw"] for r in src.values()), samples=sum(r["acquisition"]["optical_samples"] for r in src.values()),
                fallback_tiles=sum(r["acquisition"]["fallback_tiles"] for r in src.values()),
                strip_groups=sum(r["acquisition"]["radiance_groups"] for r in src.values()),
                exact_post=sum(r["assigned"] for r in src.values()), filter_calls=sum(r["acquisition"]["filter_calls"] for r in src.values()))
    phase.save(out/"results.json",dict(groups=groups, routes=routes, prefix=prefix, counts=counts,selected=read(ROOT/"selected.json")))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("cases","summary"))
    parser.add_argument("--out",type=Path,default=ROOT)
    parser.add_argument("--follow",action="store_true")
    parser.add_argument("--cpus",default="25,27,29,31")
    args=parser.parse_args()
    out=args.out.resolve()
    (out/"scores").mkdir(parents=True,exist_ok=True)
    if args.stage=="cases":
        cpus=[int(i) for i in args.cpus.split(",")]
        queue=[]
        with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
            for i,row in enumerate(D["order"]):
                folder=ROOT/"cases"/"-".join(row)
                if args.follow:
                    while not (folder/"finished.txt").exists() and not (folder/"failed.txt").exists():
                        time.sleep(1.)
                assert (folder/"finished.txt").exists(), row
                queue.append(pool.submit(one,(row,out,cpus[i%len(cpus)])))
            for job in queue:
                job.result()
    else:
        summarize(out)
