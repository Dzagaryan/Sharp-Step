import json
from collections import defaultdict
import numpy as np
from common import HERE,write
from summarize import quant

def main():
    out={}
    for mode in ['actual','actualROI','actualAreaLong','replay50ROI','actualCausal','actualLumaNew','norm30causal']:
        both=defaultdict(list);clock=[[],[]];scores=defaultdict(list)
        for p in (HERE/'runs').glob('go_'+mode+'_*'):
            f=json.loads((p/'frontend.json').read_text());r=json.loads((p/'received.json').read_text())
            if not (p/'labels.json').exists():continue
            ref=json.loads((p/'labels.json').read_text())
            for k,v in f.get('prediction_error_ms',{}).items():
                clock[int(k.split('/')[1])].append(v)
            best={}
            for row in r:
                i,a,rev=row[:3]
                if row[6]<=0 and (i,a) not in best or (row[6]<=0 and rev>best.get((i,a),[0,0,-1])[2]):
                    best[i,a]=row
            for (i,a),row in best.items():
                label=ref[f'{row[4]}/{i}']
                if 'direct' not in label or 'lidar' not in label:continue
                direct,lidar=map(np.array,(label['direct'],label['lidar']))
                dist=float(.4*np.linalg.norm(direct-lidar))
                both[a].append(dist)
                if dist<=1:
                    err=.4*np.linalg.norm(row[7:9]-direct)
                    scores[a].append([float(err),p.name])
        out[mode]=dict(clock_error_ms=[quant(x) for x in clock],clock_abs_ms=[quant(np.abs(x)) for x in clock],arms={})
        for i,name in enumerate(['hold','visual','gyro']):
            v=scores[i]
            out[mode]['arms'][name]=dict(both=len(both[i]),agreement_px192=quant(both[i]),consistent=len(v),
                consistent_chunks=len(set(x[1] for x in v)),within1=sum(x[0]<=1 for x in v),p95=quant([x[0] for x in v]))
    write(HERE/'crosscheck.json',out)

if __name__=='__main__':main()
