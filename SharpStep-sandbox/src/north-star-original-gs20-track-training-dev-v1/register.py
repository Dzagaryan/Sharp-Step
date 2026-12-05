from pathlib import Path
import json,random
r=Path(__file__).resolve().parent;s=r.parent
d=json.loads((s/'go2-gs-corpus-v1/design.json').read_text());old=s/'north-star-original-motion-range-v1/scores'
train=[]
for c in d['clips']:
 if c['split']!='train':continue
 ws=json.loads((old/('corpus-'+c['clip_id']+'.json')).read_text())['data']['20']['windows']
 top=sorted(ws,key=lambda x:(-x['ray'],x['first']))[:2]
 high=[w['first'] for w in top];rest=[w['first'] for w in ws if w['first'] not in high]
 rng=random.Random(476333+int(c['clip_id']))
 train.append(dict(clip=c['clip_id'],seed=c['seed'],windows=sorted(high+rng.sample(rest,2)),shape='2 highest TRAIN ray, 2 random remaining'))
d=dict(train=train,validation=[c['clip_id'] for c in d['clips'] if c['split']=='validation'],threshold=1.9910740651307515,steps=320,batch_pairs=16)
(r/'design.json').write_text(json.dumps(d,indent=2)+'\n')
