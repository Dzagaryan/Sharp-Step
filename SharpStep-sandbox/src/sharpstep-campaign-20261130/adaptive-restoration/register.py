from pathlib import Path
import json
import hashlib
import cv2
HERE=Path(__file__).resolve().parent
root=Path("/home/robotics/dojo-robodojo/hf_git/Assets/Object")
d=json.loads((HERE.parent/"fast-confirm/design.json").read_text())
seen=set()
for parent in ("natural-motion","appearance-transfer"):
    seen.update(v["sha256"] for v in json.loads((HERE.parent/parent/"design.json").read_text())["sources"])
sources=[];assignments=[]
for i,p in enumerate(sorted(root.rglob("photo.png"))):
    key="object-"+p.parts[-4]
    sha=hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha not in seen;seen.add(sha)
    sources.append(dict(name=key,path=str(p),kind="photograph",sha256=sha))
    for j in range(2):
        assignments.append(dict(source=key,key=f"{i:02d}-{j}",motion=d["clips"][i*2+j]["clip_id"],
            start=(38,98)[j],depth=(1.5,4.)[j],azimuth=0.,seed=82969736+2*i+j))
assert len(sources)==17
path=HERE/"design.json"
payload=json.dumps(dict(sources=sources,assignments=assignments),indent=1)+"\n"
assert not path.exists() or path.read_text()==payload
path.write_text(payload)
