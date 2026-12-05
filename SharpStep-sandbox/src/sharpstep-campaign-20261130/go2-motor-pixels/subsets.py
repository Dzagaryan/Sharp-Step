from experiment import *
from pathlib import Path
import importlib.util
sp=importlib.util.spec_from_file_location('go2_pixel_analysis',H/'analyze.py');aa=importlib.util.module_from_spec(sp);sp.loader.exec_module(aa)
def value(d,w):
    t=np.array([v['clock'] for v in w])-.0025
    q,_=held(d['ct'],d['cmd'],t);last,_=held(d['ct'],d['cmd'],t-.020)
    ids=np.flatnonzero(np.r_[False,np.any(np.diff(d['cmd'],axis=0)!=0,axis=1)]);actual=d['ct'][ids]
    age=t-actual[np.searchsorted(actual,t,'right')-1]
    return np.sqrt(np.mean((q-last)**2,axis=1)),age
def main():
    d,_=source_data();train=windows('train');ws=windows('test');val,_=value(d,train);threshold=float(np.quantile(val,.90));s,age=value(d,ws)
    result={};b=np.array([w['block'] for w in ws])
    for h in HORIZ:
        stats=[]
        for w in ws:
            z=np.load(H/'traces'/str(h)/f"{w['j']}.npz");ids=z['verified'];y=z['observed']
            stats.append([err(z['pred_'+k][ids],y).mean() if len(ids) else np.nan for k in ['angular_sensor','angular_current','pixel_sensor','pixel_current']])
        a=np.array(stats);rec={}
        for name,ok in {'high_train_p90':s>threshold,'rest_amplitude':s<=threshold,'new_update_10ms':age<=.010,'held_over_10ms':age>.010}.items():
            mask=ok&np.isfinite(a[:,0]);blocks=np.unique(b[mask]);block=np.stack([a[mask&(b==i)].mean(0) for i in blocks]) if len(blocks) else np.empty((0,4))
            rec[name]=dict(windows=int(mask.sum()),blocks=list(map(int,blocks)),angular=aa.ints(block[:,0]-block[:,1]) if len(blocks)>1 else None,optically_trained=aa.ints(block[:,2]-block[:,3]) if len(blocks)>1 else None)
        result[h]=rec
    write(H/'subgroups.json',dict(train_rms20_rad_p90=threshold,by_horizon=result))
if __name__=='__main__':main()
