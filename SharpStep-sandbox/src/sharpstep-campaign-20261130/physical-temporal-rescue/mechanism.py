import json
from pathlib import Path
from collections import Counter
import numpy as np
from register import HERE,write

def quant(v):return None if not v else np.quantile(v,[0,.5,.95,1]).tolist()
def main():
    result={}
    for group in ('calibration','holdout','anymal'):
        rows=[json.loads(p.read_text()) for p in (HERE/'results'/group).glob('*/*.json')]
        failures=[z for z in rows if not z['raw']['ok']]
        classes={}
        for arm in ('non_neural','neural'):
            buckets={}
            for z in failures:
                v=z[arm];q=v['result'];s=v['stages'][-1][0] if q['ok'] else 'refused'
                arr=buckets.setdefault(s,[]);arr.append(dict(case=[z['src'],z['b'],z['i']],true_deg=z['raw']['errors']['0.0'],
                         result_deg=q['errors']['0.0'],ms=v['ms']))
            classes[arm]=buckets
        extra=[]
        if group!='calibration':
            for p in (HERE/'fast-timing'/group).glob('*/*.json'):
                z=json.loads(p.read_text())
                assert z['same_accept'] and (z['rot_diff'] is None or z['rot_diff']<1e-5)
                k=json.loads((HERE/'results'/group/p.parent.name/p.name).read_text())
                extra.append([k['neural']['ms'],z['ms'],k['neural']['result']['ok'],k['neural']['result']['errors']['0.0'],
                              k['raw']['errors']['0.0'],k['neural']['result']['inverse']])
            assert len(extra)==len(failures)
        result[group]=dict(paths=classes,fast_timing=dict(n=len(extra),original_ms=quant([x[0] for x in extra]),
             fast_ms=quant([x[1] for x in extra]),identical_decisions_and_rotations=True,
             timely_accepted={str(c):sum(o and t<=c for _,t,o,*_ in extra) for c in (100/3,100,500,2000)},
             timely_good={str(c):sum(o and t<=c and er<=2 and er<tru and (tru<1 or er<inv) for _,t,o,er,tru,inv in extra)
                           for c in (100/3,100,500,2000)}))
    write(HERE/'mechanism.json',result)
if __name__=='__main__':main()
