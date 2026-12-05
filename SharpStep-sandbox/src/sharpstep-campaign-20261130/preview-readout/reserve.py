"""Hardware-profile oracle on measured future pixels, the best common pre-command choice versus per-branch choice, and matched operating points."""
from pathlib import Path
import numpy as np
from sample import H,read,save
from matcher import outcome,rect,grab,fit_match
from summary import est,values
def main(which):
    rr=read(H/which/'traces.json');sp=read(H/which/'sparse.json');op=read(H/'dev/operating.json');data={}
    groups={};family_names=sorted(set(r['family'] for r in rr));sum_geometric={}
    for row in rr:
        k=row['key']
        with np.load(H/which/'frames'/(k+'.npz')) as z:prev,cur=z['frames'][-2:]
        xy=np.array(row['latest_source']);truth=np.array(row['truth']);late=np.array(row['late'])
        for shape,cc,w,h in [('vertical',[175,191,207],16,216),('rectangle',[167,191,215],48,72)]:
            gs=[];hits=[]
            for cx in cc:
                box=[rect((cx,107),w,h)];hit=fit_match(prev,xy,grab(cur,box),box,late);o=outcome(hit,truth,row['visible'],row['good'],*op['common'])
                x,y,ww,hh=box[0];gs.append(int(x<=truth[0]<x+ww and y<=truth[1]<y+hh and row['visible']));hits.append(o['correct'])
            g=groups.setdefault(shape,{}).setdefault(row['family'],[]);g.append(dict(hits=hits,inside=gs,pre=row['support']['prev_close']['cut']<row['onset']-1.e-8))
    upper={}
    for shape,by_family in groups.items():
        upper[shape]={}
        for var in ('hits','inside'):
            known=[];shared=[];restricted=[]
            for f in family_names:
                trio=by_family[f];a=np.array([x[var] for x in trio]);adaptive=float(a.max(1).mean());blind=float(a.mean(0).max())
                known.append(100*adaptive);shared.append(100*blind);restricted.append(100*(adaptive-blind) if trio[0]['pre'] else 0.)
            upper[shape][var]=dict(best_separate_pp=est(known),best_common_pp=est(shared),branch_value_all_early_pp=est(np.array(known)-shared),branch_value_previous_close_pp=est(restricted),branch_value_frame_start_pp=0.)
    roc={}
    for c in ('prev_close','frame_start','lead55'):
        for m in ('sensor_strip','plan_strip','plan_box','plan_static_strip','plan_static_box','three_prior','sparse','full','full_lk'):
            roc[c+'_'+m]=[]
            for t in (0.,.65,.8,.9):
                for delta in (0.,.04,.10):
                    a=values(rr,sp,c,m,(t,delta))
                    roc[c+'_'+m].append(dict(ncc=t,margin=delta,correct_pct=a[:,0].mean(),wrong_pct=a[:,1].mean(),reject_pct=a[:,2].mean(),loss=a[:,3].mean()))
    save(H/which/'reserve.json',dict(oracle=upper,per_family=groups,operating_curve=roc))
if __name__=='__main__':
    import sys
    main(sys.argv[1])
