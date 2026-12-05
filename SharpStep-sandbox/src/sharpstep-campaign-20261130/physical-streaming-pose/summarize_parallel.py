import json
from summarize_live import ROOT,stats,save_csv,cluster,vector_err,np
def analyze():
    tabs=[];limits=[];full=[];diag=[]
    for primary,new,n in [('prepared','prepared2',48),('native','native2',8)]:
        raw={r['j']:r for p in (ROOT/'results'/primary).glob('*/raw.json') for r in [json.loads(p.read_text())]}
        for mode in ['light-2','eager-2']:
            windows=[json.loads(p.read_text()) for p in (ROOT/'results'/new).glob('*/'+mode+'.json')]
            assert len(windows)==n
            for r in windows:
                old=json.loads((ROOT/'results'/primary/f"{r['b']}-{r['i']}"/(mode[:-2]+'.json')).read_text())
                assert r['path']==old['path'] and vector_err(r['pose'],old['pose'])<.0001
                full.append({k:r[k] for k in ['native','b','i','j','mode','path','angle','err','inverse','useful','receipt_ms','p_cpu_ms','p_cpu_drain_ms','drain_ms','worker_cpu_ms','worker_lag_ms']})
            f=[p for r in windows for p in r['frames']]
            cpu=sum(r['p_cpu_drain_ms'] for r in windows)
            summary=dict(stage=primary,mode=mode,n=n,accepted=sum(r['pose'] is not None for r in windows),useful=sum(r['useful'] for r in windows),
                med=stats([r['receipt_ms'] for r in windows])['median'],p95=stats([r['receipt_ms'] for r in windows])['p95'],
                drain_p95=stats([r['drain_ms'] for r in windows])['p95'],worker_p95=stats([r['worker_lag_ms'] for r in windows])['p95'],
                cpu_drain_per_frame_ms=cpu/(37*n),nominal_two_cpu_use=cpu/sum(2*r['period_ms'] for r in windows),
                frame_p95=stats([p['lag'] for p in f])['p95'],main_before_next=sum(p['lag']<=p['spacing'] for p in f),nframe=len(f))
            tabs.append(summary)
            for ms in (10,1000/30,100,500):
                ok=[r for r in windows if r['receipt_ms']<=ms]
                limits.append(dict(stage=primary,mode=mode,n=n,ms=ms,received=len(ok),accepted=sum(r['pose'] is not None for r in ok),useful=sum(r['useful'] for r in ok),
                    rescued_useful=sum(r['useful'] and raw[r['j']]['pose'] is None for r in ok),
                    fallback_mean_deg=np.mean([r['err'] if r['receipt_ms']<=ms else r['angle'] for r in windows])))
                paired=cluster([dict(b=r['b'],v=(raw[r['j']]['err'] if raw[r['j']]['receipt_ms']<=ms else r['angle'])-(r['err'] if r['receipt_ms']<=ms else r['angle'])) for r in windows],'v')
                diag.append(dict(stage=primary,mode=mode,ms=ms,gain_vs_raw=paired['mean'],low=paired['low'],high=paired['high']))
    save_csv('two-workers.csv',tabs);save_csv('two-worker-deadlines.csv',limits);save_csv('two-worker-windows.csv',full);save_csv('two-worker-timely-gain.csv',diag)
if __name__=='__main__':analyze()
