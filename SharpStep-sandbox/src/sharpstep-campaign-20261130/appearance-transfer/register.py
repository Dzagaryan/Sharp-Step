from pathlib import Path
import json
import hashlib
import tarfile
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
material=Path("/home/robotics/dojo-robodojo/hf_git/Assets/Material/Garment")
physical=HERE.parents[2]/"cache/grandtour-exposure"
sources=[];assignments=[]
for split in ("train","test"):
    for path in sorted((material/split).glob("*/BaseColor.jpg")):
        sources.append(dict(name=path.parent.name,path=str(path),split=split,kind="material"))
for i,path in enumerate(sorted(physical.glob("*/hdr_frames.tar"))):
    tag=path.parent.name
    frame=HERE/"camera-sources"/(tag+".jpg");frame.parent.mkdir(exist_ok=True)
    if not frame.is_file():
        with tarfile.open(path) as archive:
            data=archive.extractfile("hdr_front/000351.jpeg").read()
        frame.write_bytes(data)
    sources.append(dict(name=tag,path=str(frame),split="test",kind="robot_photo",archive=str(path),frame=351))
for i,s in enumerate(sources):
    p=Path(s["path"]);im=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
    s["resolution"]=list(im.shape[:2][::-1]) if im is not None else None
    s["sha256"]=hashlib.sha256(p.read_bytes()).hexdigest()
    if im is not None:
        for j in range(2):
            if s["split"]=="train":
                key=f"{(i*2+j)%30+1:04d}"
            else:
                key=f"{(i*2+j)%90+1:04d}"
            assignments.append(dict(key=f"{i:02d}-{j}",source=s["name"],split=s["split"],motion=key,
                start=(38,98)[j],depth=(1.5,4.)[j],azimuth=0.,seed=80984473+i*2+j))
assert len(set(s["sha256"] for s in sources))==len(sources)
assert sum(s["kind"]=="material" and s["split"]=="train" for s in sources)==19
assert sum(s["kind"]=="material" and s["split"]=="test" for s in sources)==25
assert sum(s["kind"]=="robot_photo" for s in sources)==8
out=json.dumps(dict(sources=sources,assignments=assignments),indent=1)+"\n"
dst=HERE/"design.json"
assert not dst.exists() or dst.read_text()==out
dst.write_text(out)
