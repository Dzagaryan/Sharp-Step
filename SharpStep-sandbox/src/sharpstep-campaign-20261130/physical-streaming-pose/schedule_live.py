from pathlib import Path
import json,sys,numpy as np
ROOT=Path(__file__).resolve().parent
OLDRES=ROOT.parent/'physical-temporal-rescue'
sys.path.insert(0,str(OLDRES))
from register import choose_grid,windows,nearest,ride_info,OLD,write

def generate():
    d,*_=ride_info('holdout');t=d['left_t']
    exclusions=[(int(ii[0])-11,int(ii[-1])) for _,_,ii in windows('holdout')]
    for path,col in [(OLD/'physical-pose-rescue/design.json','left_ids'),(ROOT.parent/'physical-target-at-time/design.json','left')]:
        for w in json.loads(path.read_text())['holdout']['windows']:exclusions.append((w[col][0],w[col][-1]))
    for w in json.loads((OLDRES/'design.json').read_text())['holdout']:exclusions.append((w['ids'][0]-11,w['ids'][-1]))
    picks=choose_grid(np.arange(20,len(t)-130,5),6,np.linspace(0,len(t)-1,9),lambda j:(j-11,j+122),exclusions)
    lines=[dict(b=b,i=i,j=int(j),ids=nearest(t,t[j]+np.arange(37)/30).tolist()) for b,i,j in picks]
    assert len(lines)==48
    write(ROOT/'design.json',dict(new=lines,prior_ranges=len(exclusions),native=[w['j'] for w in lines if w['i']==0]))
if __name__=='__main__':generate()
