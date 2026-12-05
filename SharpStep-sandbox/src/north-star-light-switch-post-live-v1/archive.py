from pathlib import Path
import hashlib
import json

root=Path(__file__).resolve().parent
names=("identity.json","acquisition-evidence.json","bus.json","body-truth.npz","actual-actions.npz","physics-colliders.json",
 "physics/metadata.json","physics/trajectory.npz","started.txt","finished.txt","wall-clock.json","wall-clock.npz",
 "controller.json","vision/poll-events.json","vision/motor-rgb.npz","vision/camera.json","vision/camera.npz",
 "vision/optical-ingress.json","vision/centers.npz","vision/exposure-clock.npz")
rows=json.loads((root/"design.json").read_text())["order"]
paths=[Path("cases")/"-".join(row)/name for row in rows for name in names]
paths.extend(Path("cases")/"-".join(row)/"motion-arrivals.npz" for row in rows if row[2] in ("S","F"))
with (root/"cases-records.sha256").open("w") as f:
    for name in sorted(paths):
        d=hashlib.sha256()
        with (root/name).open("rb") as handle:
            for block in iter(lambda:handle.read(2**20),b""):d.update(block)
        f.write(f"{d.hexdigest()}  {name}\n")
