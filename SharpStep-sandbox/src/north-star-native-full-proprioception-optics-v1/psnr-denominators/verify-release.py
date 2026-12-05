"""Verify the complete upstream chains, the historical failure, and each paired temporal denominator."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json,subprocess,sys
from pathlib import Path
from create_input_manifest import render
import check
R=Path(__file__).resolve().parent;OPT=R.parent;NATIVE=OPT.parent/'north-star-native-full-proprioception-dev-v1'
def digest(p):return sha256(p.read_bytes()).hexdigest()
def verify(root,names):
    for name in names:
        subprocess.run(['sha256sum','--quiet','-c',name],cwd=root,check=True)
def main():
    old='9e98217ed28c1ea88a0f11a9acf98c59b4e228e9798aae085eb03ece9384a800'
    final='3f5a00ed7078ce90a57ad296d41109de4f3663b3336b46c3dff2b930d4a482f0'
    assert digest(R/'history/initial-supplement.sha256')==old
    assert digest(R/'history/native-final-manifest.snapshot')==final==digest(NATIVE/'completed.sha256')
    hist=json.loads((R/'history/previous-check.json').read_text())
    prior={n:h for h,n in (s.split('  ',1) for s in (R/'history/initial-supplement.sha256').read_text().splitlines())}
    assert len(prior)==len(hist)==5
    for e in hist:
        assert prior[e['name']]==e['expected'] and digest(R/e['name'])==e['observed_current']
        assert e['matched']==(e['expected']==e['observed_current'])
    assert [e['expected'] for e in hist if not e['matched']]==['32e24431daaf4fc533850be99661eb136424068e1619e8cdd75a13c31e4c811f']
    for name in ('README.md','results.json','check.py'):
        assert digest(R/'history'/'initial-files'/name)==prior[name]==digest(R/name)
    assert render()==(R/'frame-inputs.sha256').read_text()
    verify(R,['frame-inputs.sha256'])
    verify(OPT,['completed.sha256','inputs.sha256','registration.sha256','scorer.sha256'])
    verify(NATIVE,['completed.sha256','registration.sha256','implementation.sha256','scoring.sha256','cases.sha256'])
    args=[(r,a,[27,29][i%2]) for i,(r,a) in enumerate((r,a) for r in ('anticipate-01','anticipate-04') for a in check.ARMS)]
    with ProcessPoolExecutor(2) as pool:rows=list(pool.map(check.pair,args))
    previous=json.loads((R/'results.json').read_text())
    assert rows==previous['rows'] and previous['full_frames']==576 and previous['per_frame_checks']==1152
    assert max(max(x['max_frame_delta_db'].values()) for x in rows)==previous['max_absolute_error_db']
    print(json.dumps(dict(native_final=final,archived_initial=old,verified_direct_inputs=75,physics_and_scores=8,
                          frame_ids=576,full_and_crop_checks=1152,max_absolute_error_db=previous['max_absolute_error_db'],identical_numeric_rows=True,
                          upstream_manifests=['optics completed/inputs/registration/scorer','native completed/registration/implementation/scoring/cases']),sort_keys=True))
if __name__=='__main__':main()
