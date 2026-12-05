from windows import *
from search import ncc
def main():
    os.sched_setaffinity(0,{22});cv2.setNumThreads(1)
    ws=[w for w in read(HERE/'design.json')['windows'] if w['split']=='test'];opt=read(HERE/'FROZEN.json');res=read(HERE/'results.json');r=opt['radius'];th=opt['threshold'];base=opt['baseline'];d,_=source_data();_,rig=rigdata();arch=archive();eng=Predictor()
    pts=0;matches=0;errors=[];maxxy=0;known_window=[];native=[]
    for w in ws:
        j=w['j']
        with np.load(HERE/'records/test'/f'{j}.npz') as z:
            id=z['ids'];y=z['observed'];pts+=len(id);labels={}
            for name in ['base_current',base]:
                est=z[f'xy_{name}_{r}'][id];keep=z[f'sc_{name}_{r}'][id]>=th
                hit=np.sqrt(((est-y)**2).sum(1))<=2.5
                labels[name]=np.sum(keep&hit)
            if len(id):known_window.append(100*(labels['base_current']-labels[base])/len(id))
            if w==next(a for a in ws if a['block']==w['block']):
                im=images(w,arch);s={}
                for clk,name in [('it','iv'),('st','legs'),('ct','cmd')]:
                    cut=d[clk]<=w['clock']-.0025;s[clk]=d[clk][cut];s[name]=d[name][cut]
                ii,pred=eng.run(im[:3],w['t'][:3],w['rt'][:3],rig,s,50)
                np.testing.assert_array_equal(ii,z['probe_id'])
                xy,sc=ncc(im[2][0],im[3][0],z['uv'],pred['pixel_current'],r)
                maxxy=max(maxxy,float(np.max(abs(pred['pixel_current']-z['init_base_current']))) if len(ii) else 0.)
                np.testing.assert_allclose(xy,z[f'xy_base_current_{r}'],atol=2e-6,rtol=0);np.testing.assert_allclose(sc,z[f'sc_base_current_{r}'],atol=1e-7,rtol=0);matches+=len(ii)
            if (HERE/'native/result.json').is_file():
                with np.load(HERE/'native/traces'/f'{j}.npz') as n:
                    if len(id):
                        good=(np.linalg.norm(n['xy'][id]-y,axis=1)<=2.5)&(n['accepted'][id]>.5);native.append(100*good.mean())
    ref=res['difference'][f'base_current_{r} minus {base}_{r}']['correct']['mean']
    assert pts==res['verified'] and abs(np.mean(known_window)-ref)<1e-9 and maxxy<2e-6
    val=None
    if native:
        val=float(np.mean(native));assert abs(val-read(HERE/'native/result.json')['absolute']['correct']['mean'])<1e-9
    write(HERE/'verification.json',dict(assigned_windows=len(ws),verified_points=pts,checked_prefix_windows=12,checked_prefix_probes=matches,maximum_forecast_discrepancy_px480=maxxy,recomputed_correct_pp=float(np.mean(known_window)),native_recomputed_pct=val))
if __name__=='__main__':main()
