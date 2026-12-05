"""Focused source and hostile-input probes for vision ingress before reading new outcomes."""
import ast
import json
from types import SimpleNamespace
from input_features import *

def member(file,container,method):
    tree=ast.parse(file.read_text())
    obj=next(c for c in tree.body if isinstance(c,ast.ClassDef) and c.name==container)
    return next(s for s in obj.body if isinstance(s,ast.FunctionDef) and s.name==method)

def attrs(node,name):
    return {q.attr for q in ast.walk(node) if isinstance(q,ast.Attribute) and isinstance(q.value,ast.Name) and q.value.id==name}

def main():
    sys.path.insert(0,str(RUNS/"north-star-command-live-dev-v1"))
    from heads import IssuedHead,LiveHead
    choose=member(ROOT/"system.py","ModalityCamera","choose")
    direct=attrs(choose,"self")
    assert direct=={"tag","photon","head","receipt","choices"},direct
    old=member(BASE/"system.py","WindowCamera","choose")
    assert attrs(old,"self")=={"photon","head","shutter","receipt","choices"}
    src=RUNS/"north-star-visual-stop-live-v1"
    sample=member(src/"live.py","HostRecorder","sample")
    calls=[n for n in ast.walk(sample) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=="sample"]
    assert len(calls)==1 and isinstance(calls[0].args[-1],ast.Constant) and calls[0].args[-1].value is None
    forward=member(src/"live.py","HostRecorder","__getattribute__")
    assert any(isinstance(v,ast.Constant) and v.value=="telemetry" for v in ast.walk(forward))
    t=member(src/"live_camera.py","LiveCamera","telemetry")
    issue=member(src/"live_camera.py","LiveCamera","issued")
    pre=member(ROOT/"system.py","ModalityCamera","choose")
    checks={}
    for mode in ("B","A"):
        fake=SimpleNamespace(arm=mode)
        try:LiveHead.telemetry(fake,0,None,None,None,None,None)
        except RuntimeError:pass
        else:raise AssertionError("command-only telemetry accepted")
        h=IssuedHead(mode,weights(mode,False))
        assert set(h.channels)==set(MODES[mode]) and not hasattr(h,"telemetry")
        checks[mode]={"allowed_channels":list(h.channels),"rejected_measured_telemetry":True}
    cb=member(src/"live_camera.py","LiveCamera","issued")
    assert any(isinstance(a,ast.Attribute) and a.attr=="ingest_body" for a in ast.walk(cb))
    assert any(isinstance(a,ast.Attribute) and a.attr=="ingest_motors" for a in ast.walk(cb))
    oschannel=member(RUNS/"north-star-turn-stop-native-v1/native_case.py","Bus","publish")
    assert any(isinstance(a,ast.Attribute) and a.attr=="write" and a.value.id=="os" for a in ast.walk(oschannel) if isinstance(a,ast.Attribute) and isinstance(a.value,ast.Name))
    js=dict(forbidden_direct_modalities=["camera_position","camera_orientation","gyro","signal_s","material"],
            direct_attributes_of_choose=sorted(direct),gyro_to_capture_hook=None,isolated_issued_inputs=checks,
            scene_has_pose_for_photon_generation=True,operating_system_process_isolation_of_renderer_and_head=False)
    (ROOT/"input-capabilities.json").write_text(json.dumps(js,indent=2)+"\n")
if __name__=="__main__":main()
