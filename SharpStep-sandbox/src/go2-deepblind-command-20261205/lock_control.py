"""Freeze nonselectable archived-architecture controls trained on the matched budget."""
from envrun import ROOT,OLD
from data import dump,read
from fit_study import where,SEEDS
from lock_selection import sha

if __name__=="__main__":
    files=[where("oldrgb","A",s)/"best.pt" for s in SEEDS]+[ROOT/s for s in ("architecture_control.txt","architecture_control.py","freeze.json")]
    locks={str(p.relative_to(ROOT)):sha(p) for p in files}
    out=ROOT/"control-freeze.json"
    if out.exists():assert read(out)==locks
    else:dump(out,locks)
