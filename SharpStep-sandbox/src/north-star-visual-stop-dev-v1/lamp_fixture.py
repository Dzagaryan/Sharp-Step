"""Offline optical smoke, all states, checkerboard perturbations and a straddling exposure."""
from pathlib import Path
import json
import tempfile
import cv2
import numpy as np
from optical import StopCamera,COLORS,digest
from lamp_detector import detect

ROOT=Path(__file__).resolve().parent
checks={}
for name in ("blank","noise","go","stop","mixed","small"):
    frame=np.full((216,384,3),96,dtype=np.uint8)
    if name in ("go","stop"):frame[50:58,50:58]=COLORS[name]
    if name=="mixed":frame[20:40,30:50]=[119,119,23]
    if name=="noise":frame[::4,::4]=[230,20,20]
    if name=="small":frame[10:17,10:19]=COLORS["stop"]
    assert detect(frame)["decision"]==(name if name in ("go","stop") else "unknown")
    checks[name]=detect(frame)
streams={}
with tempfile.TemporaryDirectory() as directory:
    c=.5/30;origin=np.array([-1.,0.,.52])
    poses=np.array([1.,0.,0.,0.])
    for state,dt in (("go",0.),("stop",-.001),("stop",.002),("stop",-.008),("stop",+.008)):
        cam=StopCamera(8716001,state,c+dt,directory)
        for t in np.arange(7)*.005:cam.sample(t,origin,poses)
        row=cam.frames[0];w=cam._witness[0]
        expected=sum(s>=c+dt for s in w["subframe_s"]) if state=="stop" else 0
        assert w["stop_sample_count"]==expected and min(w["panel_pixels"])>=64
        image=cam._enhanced[0]
        cv2.imwrite(str(ROOT/f"lamp-fixture-{state}-{int(dt*1000):+d}.png"),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
        assert row["decision"]=="go" if expected==0 else (row["decision"]=="stop" if expected==24 else True)
        assert row["wall_raw_ready_s"]<=row["wall_enhanced_ready_s"]<=row["decision_wall_monotonic_s"]
        streams[state+str(dt)]=dict(decision=row["decision"],red_samples=expected,min_visible_panel_pixels=min(w["panel_pixels"]),sha=row["enhanced_sha"])
        cam.noise.close()
(ROOT/"lamp-fixture.json").write_text(json.dumps(dict(detector=checks,subframe=streams),indent=2)+"\n")
print(streams)
