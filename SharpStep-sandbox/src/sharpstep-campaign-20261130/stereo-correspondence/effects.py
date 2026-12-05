from collections import Counter
import sys
import numpy as np
from rigstudy import HERE,read,write,design
def run(stage):
    pairs=[('stereo_support_same_rights','20-single/grid/lk/chain','20-single/orb/lk/chain'),
        ('stereo_support_one_right','20-single/grid/lk/direct','20-single/orb/lk/direct'),
        ('one_extra_right_after_grid','20-single/grid/lk/chain','20-single/grid/lk/direct'),
        ('one_extra_right_with_original','20-single/orb/lk/chain','20-single/orb/lk/direct'),
        ('motion_vs_single_matched','20-motion/grid/lk/chain','20-single/grid/lk/chain'),
        ('video_vs_single_matched','20-video/grid/lk/chain','20-single/grid/lk/chain'),
        ('BM3D_vs_single_matched','20-bm3d_four/grid/lk/chain','20-single/grid/lk/chain')]
    info={};n=len(design(stage));weights=np.random.default_rng(714116).multinomial(n,[1/n]*n,20000)/n
    for name,candidate,control in pairs:
        assigned=[];contrib={};stable=[];ways=Counter()
        for spec in design(stage):
            source=HERE/'scores'/stage/spec['clip_id'];win=read(source/'complete.json')['windows']
            world=[];matched=[]
            for start in (38,98):
                if start not in win:world.append(np.zeros(5));continue
                r=read(source/f'{start}.json');a,b=r['est'][candidate],r['est'][control];ways[a['source']]+=1
                def v(q):
                    ok=q['ok'];e=q['errors'] if ok else [15.,250.];backup=q['errors'] if ok else r['backup']
                    return np.r_[np.minimum(e,[15.,250.]),-int(ok),backup]
                delta=v(b)-v(a);world.append(delta)
                label='both' if a['ok'] and b['ok'] else 'candidate_only' if a['ok'] else 'control_only' if b['ok'] else 'neither'
                contrib.setdefault(label,[]).append(delta[:2])
                if label=='both':matched.append(np.array(b['errors'])-a['errors'])
            assigned.append(np.mean(world,0))
            if matched:stable.append(np.mean(matched,0))
        x=np.array(assigned)
        info[name]=dict(candidate=candidate,control=control,gains=x.mean(0).tolist(),ci=np.quantile(weights@x,[.025,.975],axis=0).tolist(),
            paths=dict(ways),common_valid_worlds=len(stable),common_valid_gain=np.mean(stable,axis=0).tolist() if stable else None,
            failure_contributions={k:dict(windows=len(v),gains=(np.sum(v,axis=0)/(n*2)).tolist()) for k,v in contrib.items()})
    write(HERE/(stage+'-effects.json'),info)
if __name__=='__main__':run(sys.argv[1])
