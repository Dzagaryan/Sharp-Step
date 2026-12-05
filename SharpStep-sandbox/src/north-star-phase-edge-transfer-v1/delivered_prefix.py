"""Discriminate true consumed bytes in each same-clock STOP/GO pair through the dose deadline."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def main():
    source=read(ROOT/'independent-result.json')
    result=[]
    for g in source['groups']:
        if 'error' in g:continue
        for arm in ('S0','E6'):
            s=g['real'][arm+'/stop'];d=s['distinguishability']
            cutoff=min(g['last_safe_tick']/50,d['shared_motion_until_s'])
            prefix=ROOT/'cases'/f"{g['route']}-{g['branch']}-{arm}-"
            get=lambda kind:read(Path(str(prefix)+kind)/'vision/camera.json')['frames']
            stop,go=get('stop'),get('go')
            counts={}
            for col in ('complete_native_s','poll_native_s','ack_native_s'):
                ids=[[i for i,r in enumerate(rows) if r[col] is not None and r[col]<=cutoff+1e-9] for rows in (stop,go)];both=sorted(set(ids[0])&set(ids[1]))
                diff=[i for i in both if stop[i]['raw_sha']!=go[i]['raw_sha'] or stop[i]['enhanced_sha']!=go[i]['enhanced_sha']]
                counts[col]=dict(stop=len(ids[0]),go=len(ids[1]),common=len(both),different=diff,exclusive_stop=sorted(set(ids[0])-set(ids[1])),exclusive_go=sorted(set(ids[1])-set(ids[0])))
            result.append(dict(route=g['route'],arm=arm,cutoff_native_s=cutoff,counts=counts))
    (ROOT/'independent-delivered-prefix.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
