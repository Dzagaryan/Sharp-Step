import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
FULL=ROOT.parent/"north-star-native-full-proprioception-dev-v1"
def read(p):return json.loads(p.read_text())
def src(route):
    return (ROOT/"cases"/f"{route}-anchor" if route.startswith("clock-full-")
            else FULL/"cases"/f"{route}-RSfull")
def probes(route,design):
    ev=read(src(route)/"events.json")
    event=next((a["selected"] for a in ev["acts"] if a["trigger"] and 12<=a["selected"]<=50),None)
    u=next(s["uniform_frame"] for s in design["clips"] if s["clip_id"]==route)
    return ev,event,u
def schedule(route,arm,design):
    ev,e,u=probes(route,design)
    f=e if arm.startswith("e") or arm=="pc" else u if arm.startswith("u") else None
    sched={a["tick"]:list(a["released"]) for a in ev["acts"]}
    k0=next((k for k,ids in sched.items() if f in ids),None)
    if f is not None and k0 is not None and arm not in ("clone","pc"):
        sched[k0].remove(f)
        if arm[-1]!="X":
            slot=k0+int(arm[-1]);sched[slot].append(f);sched[slot].sort()
    return sched,f,k0
