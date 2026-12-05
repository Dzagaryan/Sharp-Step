"""Audit exposure calibration, physically paired coverage and the shipped decision modes."""
from pathlib import PurePosixPath
import hashlib
import json
import tarfile
import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def package(root):
    archive=root/"sharpstep-native-gain.tar.gz"
    result=read(root/"package-check.json")
    sha=lambda b:hashlib.sha256(b).hexdigest()
    assert sha(archive.read_bytes())==result["sha256"]
    with tarfile.open(archive) as ar:
        items={}
        for entry in ar:
            parts=PurePosixPath(entry.name).parts
            assert entry.isfile() and len(parts)==2 and parts[0]=="native-gain" and parts[1] not in items
            items[parts[1]]=ar.extractfile(entry).read()
    manifest={n:h for h,n in (s.split("  ",1) for s in items["SHA256SUMS"].decode().splitlines())}
    assert set(manifest)==set(items)-{"SHA256SUMS"} and all(sha(items[k])==h for k,h in manifest.items())
    cfg=json.loads(items["profiles.json"])
    assert cfg["selectable"]==["800","2000"] and set(cfg["profiles"])=={"800","1600","2000","12800"}
    for mode,c in read(root/"calibrations.json").items():
        assert cfg["profiles"][mode]==c["measured"]
    for k in ("native.py","apply_raw.py","calibrate.py"):
        assert items[k]==(root/k).read_bytes()
    for k in ("camera.py","history.py","mosaic.py","camera-fp16.onnx","camera-fp32.onnx"):
        assert items[k]==(root.parent/"embedded-camera"/k).read_bytes()
    assert result["profiles_recomputed"]==4 and all(c["max_lsb"]<=1 and c["values"]==12*384*216*3 for c in result["isolated"].values())
    return {"sha256":result["sha256"],"files":len(items),"bytes":archive.stat().st_size,"checked_modes":4}


def verify(base):
    root=base/"sensor-gain"
    camera=base/"cfa-camera-transfer"
    calibration=read(root/"calibrations.json")
    assert len(calibration)==4 and all(len(c["replicates"])==32 for c in calibration.values())
    original=read(root/"results.json")
    fresh=read(root/"confirm/results.json")
    missions=original["missions"]
    assert len(missions)==len(set(missions))==fresh["missions"]==8
    for m in missions:
        def ids(dir):
            groups=[]
            for path in (dir/m).glob("*.npz"):
                with np.load(path) as capture:
                    groups.append(set(capture["ids"].tolist()))
            assert groups and all(len(g)==12 for g in groups)
            return set.union(*groups)
        assert not ids(camera/"data/test").intersection(ids(camera/"anchored-student/fresh/raw"))
    for name,subdir,n,scenarios in (("original","scores-all-sites",11,("dark","changing")),
                                     ("fresh","confirm/scores",9,("jumps","smooth"))):
        saved=(original if name=="original" else fresh)["groups"]
        for scenario in scenarios:
            out={m:[] for m in saved[scenario]["compact"]["means"]}
            for mission in missions:
                cases=[read(f)[scenario] for f in (root/subdir/mission).glob("*.json")]
                assert len(cases)==n
                for arm,v in out.items():
                    pixel_errors=[r["compact"][0] for window in cases for r in window[arm]]
                    assert len(pixel_errors)==12*n
                    v.append(np.mean(10*np.log10(255**2/np.asarray(pixel_errors))))
            for arm,v in out.items():
                np.testing.assert_allclose(np.mean(v),saved[scenario]["compact"]["means"][arm]["db"],rtol=0,atol=1e-8)
            if name=="fresh":
                alternatives=("800","1600","2000","12800","headroom")
                strongest=max(np.mean(out[a]) for a in alternatives)
                np.testing.assert_allclose(np.mean(out["two"])-strongest,saved[scenario]["compact"]["two_vs_all"]["mean"],atol=1e-8)
    timing=read(root/"confirm/receiver-results.json")
    for ms,num in ((8,72),(16,24)):
        paths=list((root/"confirm/receipts"/str(ms)).glob("*/*.json"))
        assert len(paths)==num
        runs=[read(p) for p in paths]
        for arm in ("two","headroom"):
            hits=0
            unchanged=0
            for block in runs:
                rows=block[arm]
                assert len(rows)==12 and rows[0]["mode"]==2000
                for previous,current in zip(rows,rows[1:]):
                    if current["accepted"]:
                        assert previous["actual_margin_ms"]>=0 and current["mode"]==previous["proposed_next"]
                    else:
                        assert current["mode"]==previous["mode"]
                    hits+=current["accepted"]
                unchanged+=sum(v["offline_mode"]!=v["mode"] for v in rows)
            r=timing[str(ms)]["timing"][arm]
            assert (hits,unchanged,r["locks"])==(r["accept"],r["changed_from_offline"],11*num)
    return {"status":"verified","missions":8,"compared_windows":[88,72],"no_shared_frame_ids_between_stages":True,
            "calibration_repeats_per_mode":32,"archive":package(root)}
