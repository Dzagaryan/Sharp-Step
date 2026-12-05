"""Verify partition independence, callback causality, coverage and equivalence of original earlier prior."""
from selection import *
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
    return h.hexdigest()
def main():
    src=D.parent;old=read(src/'cfa-independent/design.json')['clips'];new=read(src/'mosaic-fusion/confirm/design.json')['clips']
    assert len(old)==30 and len(new)==45
    for field in ('seed','scene_seed','trajectory_group_id'):
        assert len({c[field] for c in old+new})==75,field
    f=[src/'cfa-independent/design.json',src/'mosaic-fusion/confirm/design.json',src/'cfa-restoration/weights/cfa/step-4000.pt',src/'exposure-inverse/selection.json',src/'mosaic-fusion/selection.json',src/'odometry-restoration/fk.json',src/'odometry-restoration/clock-selection.json']
    d={str(p.relative_to(src)):digest(p) for p in f};den={}
    for stage,ids in [('dev',range(1,21)),('val',range(21,31)),('test',range(1,46))]:
        files=[D/stage/f'{i:04d}'/f'{j}.json' for i in ids for j in (38,98)]
        assert set(files)==set((D/stage).glob('*/*.json'))
        frame=0;anchors=0
        for p in files:
            r=read(p);assert len(r['cutoffs'])==12;frame+=12;anchors+=r['anchors']
            assert all(x['latest_inertial']<=x['cutoff']+1e-12 for x in r['cutoffs'])
            if stage!='dev':
                assert all(r['result']['one/'+m]==r['result']['base'] for m in r['geometry'])
        den[stage]=dict(worlds=len(ids),windows=len(files),frames=frame,anchors=anchors)
    (D/'audit.json').write_text(json.dumps(dict(source_hashes=d,unique_motion_seeds=75,unique_scene_seeds=75,unique_trajectory_keys=75,coverage=den,single_frame_identity=True,gyro_cutoff_checks=True),indent=1)+'\n')
if __name__=='__main__':main()
