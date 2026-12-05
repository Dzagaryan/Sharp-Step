from pathlib import Path
import json
import hashlib
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
old=json.loads((HERE.parent/"task-aware-restoration/color-adaptive/design.json").read_text())
data=Path(sys.prefix)/"lib/python3.11/site-packages/skimage/data"
assets=Path("/home/robotics/dojo-robodojo/hf_git/Assets")
files={**{k:(v,"hdr1k") for k,v in old["hdr"].items()},
       **{k:(v,"photo") for k,v in old["photographs"].items()},
       "parking":(assets/"Room/Simple_Room/SubUSDs/textures/abandoned_parking_4k.hdr","hdr4k"),
       "photostudio":(assets/"Background/brown_photostudio_02_4k.hdr","hdr4k"),
       "astronaut":(data/"astronaut.png","photo"),"coffee":(data/"coffee.png","photo")}
records=[];assigned=[]
for i,(key,(path,kind)) in enumerate(sorted(files.items())):
    path=Path(path)
    image=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    row=dict(name=key,path=str(path),kind=kind,sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None,
             resolution=list(image.shape[:2][::-1]) if image is not None else None)
    records.append(row)
    if image is not None:
        for j in range(2):
            assigned.append(dict(source=key,key=f"{i:02d}-{j}",motion=f"{(2*i+j)%45+1:04d}",start=(38,98)[j],
                depth=(1.5,4.)[j],azimuth=float(((i*137.5+j*120)%360)*np.pi/180),seed=80195211+2*i+j))
target=HERE/"design.json"
text=json.dumps(dict(sources=records,assignments=assigned),indent=1)+"\n"
assert not target.exists() or target.read_text()==text
target.write_text(text)
