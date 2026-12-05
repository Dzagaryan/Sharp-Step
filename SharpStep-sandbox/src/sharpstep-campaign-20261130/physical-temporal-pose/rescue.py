import json
import numpy as np
from modules import HERE,write
from aggregate_pose import calc

def run():
    sel=json.loads((HERE/'selection.json').read_text());l=str(sel['light']);h=sel['head'];out={}
    def summarize(rows):
        cluster_data=[];trials=[]
        for cluster,raw,alt,ids in rows:
            chosen=raw if raw['ok'] else alt
            cluster_data.append((cluster,{'raw':{'policy':raw},'task':{'policy':chosen}}))
            if not raw['ok']:
                trials.append(dict(ids=ids,ok=alt['ok'],raw=raw['errors']['0.0'],after=chosen['errors']['0.0'],
                                   wrong=alt['ok'] and alt['errors']['0.0']>=alt['errors']['inverse'],
                                   worse=alt['ok'] and alt['errors']['0.0']>raw['errors']['0.0']))
        # Reuse the same cluster convention used by the main table.
        for k,z in cluster_data:
            for a in ['photon','four','rgb','video','motion']:z[a]=z['raw']
        summary=calc(cluster_data,'policy')
        return dict(n=len(rows),calls=len(trials),rescued=sum(t['ok'] for t in trials),wrong_direction=sum(t['wrong'] for t in trials),
                    worse_than_zero=sum(t['worse'] for t in trials),raw=summary['raw'],conditional=summary['task'],trials=trials)
    for ride in ['calibration','holdout']:
        rec=[json.loads(p.read_text()) for p in (HERE/'results'/ride).glob('*.json')]
        for dur in [12,37]:
            out[f'{ride}-{dur}']=summarize([(r['block'],r['light'][l]['raw']['strong'],r['light'][l][h]['strong'],
                                           [r['block'],r['window']]) for r in rec if r['frames']==dur])
    rec=[json.loads(p.read_text()) for p in (HERE/'results/anymal').glob('*/*.json')]
    out['anymal']=summarize([(v['mission'],v['arms']['raw']['own'],v['arms'][h]['own'],[v['mission'],v['j']]) for v in rec])
    write(HERE/'rescue.json',out)
if __name__=='__main__':run()
