from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from report import HERE,summary
def main():
    grouped=defaultdict(list);cases={};payload={};rgb={}
    for p in (HERE/'transfer').glob('*.json'):
        r=json.loads(p.read_text());s=r['source'];domain=s.split('-')[0];m=r['variant'];t=r['transport'];q='1P' if r['cpu']==[10] else '2P';rows=r['rows'];n=len(rows)
        assert n==96 and [a['i'] for a in rows]==list(range(n))
        key=s,q,m;f=key+(t,);assert '/'.join(f) not in cases
        tmp=summary(rows);tmp['source_publication_fps']=(n-1)*1e9/(rows[-1]['ready']-rows[0]['ready'])
        cases['/'.join(f)]=tmp;grouped['/'.join((domain,q,m,t))].extend(rows)
        by=[a['raw_crc'] for a in rows];assert s not in payload or by==payload[s];payload[s]=by
        colors=[a['rgb_crc'] for a in rows];assert key not in rgb or rgb[key]==colors;rgb[key]=colors
    assert len(cases)==48 and len(grouped)==24
    out=dict(frames=sum(len(v) for v in grouped.values()),groups={k:summary(v) for k,v in grouped.items()},cases=cases,all_transport_colors_agree=True)
    (HERE/'transfer-results.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main()
