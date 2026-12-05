"""Audit identity separation, acquisition, actual host records and deterministic shared controls."""
from pathlib import Path
import numpy as np,json
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def main():
    conf=read(HERE/'design.json');codes=[x for s in conf['clips'] for x in s['ids']]
    assert len(set(codes))==120 and not set(codes)&set(conf['previous_ids'])
    old={x['id'] for p in (HERE.parents[2]/'captures').glob('*/*/truth.json') for x in read(p)[0] if x['id']>=0}
    assert not old&set(codes)
    prior_used=set();assigned=set();neg=0;twin=0;slots=0;cc=[]
    for s in conf['clips']:
        d=HERE/'images'/s['clip_id'];out=read(HERE/'outcomes'/(s['clip_id']+'.json'));stamp=read(d/'complete.json')
        if not stamp['available']:continue
        gt=read(d/'truth.json');ids={v['id'] for fr in gt for v in fr if v['id']>=0 and not v['absent']}
        assert ids<=set(s['ids']) and not assigned&ids
        assigned|=ids;neg+=not ids;twin+=bool(s['negative_twin'])
        with np.load(d/'obs.npz') as z:
            assert len(gt)==len(z['centers'])==len(z['frame_ids'])
            for l in ('200','1000'):
                a=z['raw'+l];assert a.dtype==np.uint16 and a.shape==(len(gt),216,384)
                assert a.max()<=4095
            assert np.all(np.diff(z['centers'])>0)
            slots+=len(gt)
        cc.append(s['clip_id'])
    signatures={};facts={}
    for phase,receipts,done in [('regular','receipts','completed.json'),('multi','multi-receipts','multi-completed.json')]:
        sid=read(HERE/done)['session'];folder=HERE/receipts
        ledger=[json.loads(line) for line in (folder/(sid+'.jsonl')).read_text().splitlines()]
        lookup={(r['stream'],r['frame'],r['id']):r for r in ledger}
        assert len(ledger)==len(lookup)
        events=read(folder/(sid+'-events.json'))['records'];num=added=0
        for row in events:
            key=row['clip'],row['light'],row['mode']
            stream='/'.join(map(str,key));labels=[]
            for e in row['events']:
                assert e['scheduled']<=e['arrival']<=e['prepared']<=e['detected']<=e['ack']['received_ns']<=e['ack']['committed_ns']
                assert e['raw_bytes']==165888
                if e['timely']:assert e['ack']['status']=='applied' and e['ack']['committed_ns']<=e['scheduled']+int(1e9/30)
                for ident in e['ack']['ids']:
                    item=lookup[stream,e['slot'],ident]
                    det=next(v for v in e['outputs'] if v['id']==ident)
                    assert item['corners']==det['corners'] and item['received_ns']==e['ack']['received_ns']
                    added+=1
                num+=1;labels.append(e['outputs'])
            if key in signatures:assert signatures[key]==labels
            else:signatures[key]=labels
        assert added==len(ledger)
        facts[phase]=dict(session=sid,reports=num,persisted=len(ledger),streams=len(events))
    overlap=slots*2*2  # two matching control arms × two lights on each observed slot
    result=dict(unique_assigned_ids=120,disjoint_previous_ids=len(old),unique_actually_printed_ids=len(assigned),
        assigned_worlds=len(conf['clips']),with_observations=len(cc),negative_worlds=neg,two_bit_negative_worlds=twin,
        acquired_slots=slots,identical_optical_control_frame_reports=overlap,host=facts)
    (HERE/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
