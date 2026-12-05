from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
source=(HERE.parent/"restoration-confirm/register.py").read_text()
for old,new in [('range(90)','range(60)'),('98741001','98926001'),('multi-native','fast-native')]:
    assert source.count(old)==1
    source=source.replace(old,new)
exec(compile(source,"balanced_fast_cohort","exec"),{"__file__":str(HERE/"register.py")})
modes=("rgb","video","motion","task")
selection={50:("20-video-standard","20-video-standard"),200:("12-video-standard","20-motion-gaussian"),
           1000:("8-video-standard","12-task-gaussian")}
choices={l:[[t,k] for t in sorted({int(s.split("-")[0]) for s in pair}) for k in modes] for l,pair in selection.items()}
design={"selection":{l:dict(chosen=dict(zip(("rgb","joint"),pair))) for l,pair in selection.items()},
        "settings":{"841135":choices}}
(HERE/"methods.json").write_text(json.dumps(design,indent=1)+"\n")
