"""Seal every source needed to reproduce actual actions, clocks, camera bytes and alternative motor schedules."""
from hashlib import sha256
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
D=json.loads((ROOT/"design.json").read_text())
def digest(path):
    h=sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()
def seal(name,files):
    assert files and len(set(files))==len(files)
    (ROOT/name).write_text("".join(digest(ROOT/p)+"  "+str(p)+"\n" for p in sorted(files)))
common=["identity.json","bus.json","body-truth.npz","actual-actions.npz","physics-colliders.json","physics/metadata.json","physics/trajectory.npz","started.txt","finished.txt"]
live=common+["acquisition-evidence.json","wall-clock.json","wall-clock.npz","controller.json","vision/poll-events.json","vision/motor-rgb.npz","vision/camera.json","vision/camera.npz","vision/optical-ingress.json","vision/centers.npz","vision/exposure-clock.npz"]
clock=common+["clock.json"]
for prefix,seq,names in (("cases",D["order"],live),("clock",D["calibration"],clock)):
    files=[Path(prefix)/"-".join(map(str,row))/n for row in seq for n in names]
    seal(prefix+"-records.sha256",files)
