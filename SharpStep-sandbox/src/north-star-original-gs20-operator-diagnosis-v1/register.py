from pathlib import Path
import json
R=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
corpus=R.parent/'go2-gs-corpus-v1';source=R.parent/'north-star-original-motion-range-v1'
threshold=read(source/'results.json')['train_q75_px192']; selection=read(R.parent/'go2-gs-headroom-v1/selection.json');assert selection['shared_iterations']==0 and selection['oracle_iterations']==4
jobs=[]
for c in read(corpus/'design.json')['clips']:
 if c['split'] not in ('validation','test'):continue
 old=read(source/'scores'/('corpus-'+c['clip_id']+'.json'))['data']['20']['windows']
 high=[w['first'] for w in old if w['ray']>=threshold]
 jobs.append(dict(clip=c['clip_id'],split=c['split'],seed=c['seed'],starts=high))
# Greedy balance by registered window count, not by scores.
lanes=[[] for i in range(3)];work=[0,0,0]
for c in sorted(jobs,key=lambda x:(-len(x['starts']),x['clip'])):
 i=min(range(3),key=lambda k:work[k]);lanes[i].append(c['clip']);work[i]+=len(c['starts'])+.2
(R/'design.json').write_text(json.dumps(dict(train_q75_px192=threshold,jobs=jobs,lanes=lanes,methods=['raw','S2','S4','C2','C4','P2','P4','Z2','Z4','sharp']),indent=2)+'\n')
