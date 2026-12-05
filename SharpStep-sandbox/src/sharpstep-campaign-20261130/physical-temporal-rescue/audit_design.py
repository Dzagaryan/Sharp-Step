import json
import numpy as np
from register import HERE,PRE,OLD,windows,ride_info,write
from source_rgb import nearest
def main():
 d=json.loads((HERE/'design.json').read_text());lt=ride_info('holdout')[0]['left_t']
 used=[(int(ii[0])-11,int(ii[-1])) for _,_,ii in windows('holdout')]
 old=json.loads((OLD/'physical-pose-rescue/design.json').read_text())['holdout']['windows']
 used += [(v['left_ids'][0],v['left_ids'][-1]) for v in old]
 old=json.loads((HERE.parent/'physical-target-at-time/design.json').read_text())['holdout']['windows']
 used += [(v['left'][0],v['left'][-1]) for v in old]
 a=[]
 for w in d['holdout']:
    ids=w['ids'];beg=int(nearest(lt,lt[ids[0]]-.1));end=ids[-1]
    assert all(beg>hi or lo>end for lo,hi in used+a)
    assert len(set(ids))==37
    a.append((beg,end))
 a.sort();min_gap=min(lt[v[0]]-lt[u[1]] for u,v in zip(a,a[1:]))
 small={}
 for k,v in d['anymal'].items():
    prior=[(j-3,j+10) for j in (106,206,306,406,506,606)]
    seen=[]
    for w in v:
        u,h=w['j']-3,w['ids'][-1]
        assert all(u>b or a>h for a,b in prior+seen);seen.append((u,h))
    small[k]=len(seen)
 write(HERE/'design-audit.json',dict(long_windows=len(a),old_windows_excluded=len(used),min_gap_with_warmup_s=min_gap,
      new_windows_no_common_source_frame=True,anymal_counts=small,anymal_prior_tasks_cover_same_missions=True))
if __name__=='__main__':main()
