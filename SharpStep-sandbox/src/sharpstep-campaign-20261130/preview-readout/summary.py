from pathlib import Path
import numpy as np
from sample import H,read,save
from matcher import outcome,addresses
CLOCKS=('prev_close','frame_start','prev_close_zero','prev_close_ten','frame_zero','frame_ten','lead20','lead35','lead55','lead75')
BASE=('sensor_strip','sensor_box','sensor_static_strip','sensor_static_box','three_prior','full')
def est(a):
    a=np.array(a);s=np.random.default_rng(771021).integers(len(a),size=(20000,len(a)))
    return dict(mean=float(a.mean()),ci=np.percentile(a[s].mean(1),[2.5,97.5]).tolist(),positive=int(sum(a>1.e-9)),negative=int(sum(a< -1.e-9)),n=len(a))
def values(rows,sparse,clock,k,th):
    col=[]
    for r in rows:
        hit=sparse[r['key']] if k=='sparse' else r['hits'][clock][k]
        d=outcome(hit,np.array(r['truth']),r['visible'],r['good'],*th)
        col.append([d['correct']*100,d['wrong']*100,d['missing']*100,d['error']])
    return np.array(col)
def select(rows,sparse,names):
    op=[(c,m) for c in (.65,.8,.9) for m in (0.,.04,.10)]
    items=[]
    for th in op:
        cols=[values(rows,sparse,'frame_start',n,th).mean(0) for n in names]
        good,wrong=np.mean(cols,axis=0)[:2]
        items.append((th,good,wrong))
    possible=[(v,c,w) for v,c,w in items if w<=10.+1.e-8]
    return max(possible,key=lambda z:(z[1],-z[2],z[0][1]))[0] if possible else min(items,key=lambda z:(z[2],-z[1]))[0]
def calc(phase):
    rows=read(H/phase/'traces.json');sparse=read(H/phase/'sparse.json')
    if phase=='dev':
        common=select(rows,sparse,BASE);sp=select(rows,sparse,('sparse',));save(H/'dev/operating.json',dict(common=common,sparse=sp))
    else:
        op=read(H/'dev/operating.json');common=op['common'];sp=op['sparse']
    families=sorted(set(r['family'] for r in rows));indexes=[[i for i,r in enumerate(rows) if r['family']==f] for f in families]
    global_shape={};pair={};geom={};pri={}
    for clock in CLOCKS:
        table={};stats={};pred={};gtable={}
        for k in [*rows[0]['hits'][clock],'sparse']:
            th=sp if k=='sparse' else common
            a=values(rows,sparse,clock,k,th);fam=np.array([a[ii].mean(0) for ii in indexes]);table[k]=a.mean(0).tolist();stats[k]=fam
        for method in rows[0]['geometry'][clock]:
            v=np.array([r['geometry'][clock][method] for r in rows]);pred[method]=np.array([v[i].mean() for i in indexes]);gtable[method]=v.mean()
        ps={}
        for x,y in [('plan','sensor'),('mix_plan','mix'),('gyro_plan','prior')]:
            ps[x+'_vs_'+y+'_position']=est(pred[y]-pred[x])
            for shape in ('strip','box','static_strip','static_box'):
                for opponent in [y+'_'+shape,'three_prior','sparse','full','full_lk']:
                    delta=stats[x+'_'+shape]-stats[opponent]
                    ps[x+'_'+shape+'_vs_'+opponent]={'correct_pp':est(delta[:,0]),'false_pp':est(delta[:,1]),'error_gain':est(-delta[:,3])}
        pair[clock]=ps;global_shape[clock]=table;geom[clock]=gtable
        pri[clock]=dict(known_same=sum(r['support'][clock]['same_plan_sensor'] for r in rows),pre_onset=sum(r['support'][clock]['cut']<r['onset']-1.e-8 for r in rows))
    out=dict(n=len(rows),families=len(families),thresholds=dict(common=common,sparse=sp),absolute=global_shape,paired=pair,point_epe=geom,clock=pri)
    save(H/phase/'summary.json',out)
    for clk in ('prev_close','frame_start','lead55','lead75'):
        print(clk,pri[clk],geom[clk],{k:np.round(global_shape[clk][k],1).tolist() for k in ('plan_strip','sensor_strip','plan_box','sensor_box','plan_static_strip','sensor_static_strip','plan_static_box','sensor_static_box','three_prior','sparse','full','full_lk')})
    print('thresholds',common,sp)
if __name__=='__main__':
    import sys
    calc(sys.argv[1])
