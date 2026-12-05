"""Побайтное сравнение предписанного повторного исполнения без меток CPU wall-time."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text())
def digest(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def compare(base,repeat):
    result={}
    for file in ('physics/trajectory.npz','physical-target.npz','actors.npz','images.npz','optical-state.npz'):
        with np.load(base/file) as a,np.load(repeat/file) as b:
            assert a.files==b.files
            result[file]={}
            for key in a.files:
                np.testing.assert_array_equal(a[key],b[key]);result[file][key]=digest(a[key])
    a,b=load(base/'branch.json'),load(repeat/'branch.json')
    for z in (a,b):
        for r in z['applied']:
            del r['issued_host'],r['applied_host']
    assert a==b and load(base/'target-witness.json')==load(repeat/'target-witness.json')
    return dict(arrays=result,frames=len(a['frames']),ticks=len(a['applied']),usd_and_receipts_equal=True)


if __name__=='__main__':
    out={}
    for rid,arm in load(ROOT/'design.json')['verification_repeats']:
        key=rid+'-'+arm
        out[key]=compare(ROOT/'cases'/key,ROOT/'repeat'/key)
    (ROOT/'replication.json').write_text(json.dumps(out,indent=2)+'\n')
