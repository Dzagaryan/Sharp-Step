from pathlib import Path
from hashlib import sha256
import json

root = Path(__file__).resolve().parent
design = json.loads((root / "design.json").read_text())
files = ("identity.json", "bus.json", "body-truth.npz", "actual-actions.npz", "physics-colliders.json",
         "physics/metadata.json", "physics/trajectory.npz", "started.txt", "finished.txt", "wall-clock.json",
         "wall-clock.npz", "controller.json", "vision/poll-events.json", "vision/motor-rgb.npz", "vision/camera.json",
         "vision/camera.npz", "vision/optical-ingress.json", "vision/centers.npz", "vision/exposure-clock.npz")
paths = [Path("cases")/"-".join(row)/name for row in design["order"] for name in files]
with (root/"cases-records.sha256").open("w") as report:
    for name in sorted(paths):
        digest = sha256()
        with (root/name).open("rb") as source:
            for chunk in iter(lambda: source.read(2**20), b""):
                digest.update(chunk)
        report.write(f"{digest.hexdigest()}  {name}\n")
