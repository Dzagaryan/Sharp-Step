from hashlib import sha256
import json
from pathlib import Path
R=Path(__file__).resolve().parent
E=json.loads((R/"experiment.json").read_text())
chosen=json.loads((R/"frequency.json").read_text())["rate"]
common=["native-clock.npz","identity.json","bus.json","body-truth.npz","actual-actions.npz","physics-colliders.json","physics/metadata.json","physics/trajectory.npz","started.txt","finished.txt"]
live=common+["acquisition-evidence.json","wall-clock.json","wall-clock.npz","controller.json","vision/poll-events.json","vision/motor-rgb.npz","vision/camera.json","vision/camera.npz","vision/optical-ingress.json","vision/centers.npz","vision/exposure-clock.npz"]
clock=common+["clock.json"]
sets={"cases":[],"clock":[]}
for rate in E["rates"]:
    design=json.loads((R/str(rate)/"design.json").read_text())
    assignments=design["order"] if rate==chosen else E["qualifications"][str(rate)]
    for kind,seq,names in (("cases",assignments,live),("clock",[z for z in design["calibration"] if rate==chosen or z[0]==E["routes"][0]],clock)):
        for row in seq:
            sets[kind].extend(Path(str(rate),kind,"-".join(map(str,row)),n) for n in names)
for k,files in sets.items():
    with (R/(k+"-records.sha256")).open("w") as w:
        for p in sorted(files):
            with (R/p).open("rb") as file:
                h=sha256()
                for block in iter(lambda:file.read(1048576),b""):h.update(block)
            w.write(h.hexdigest()+"  "+str(p)+"\n")
