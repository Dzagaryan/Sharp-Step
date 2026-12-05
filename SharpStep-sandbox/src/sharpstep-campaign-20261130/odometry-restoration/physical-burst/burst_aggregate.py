from acquire import *
from collections import defaultdict
def ci(x):
    v=np.array(x);bst=np.random.default_rng(864261).integers(len(v),size=(40000,len(v)));return [v.mean(),*np.quantile(v[bst].mean(1),[.025,.975])]
def result(rows):
    by=defaultdict(list)
    for w in rows:by[w[0]].append(w[1])
    out={};methods=rows[0][1]['results'];regions=['all','dark','bright']
    for method in methods:
        baseline=method.split('-')[0]+'-video';byreg={}
        for reg in regions:
            d=[];arm=[];ref=[];pix=[];pos=0;nfr=0
            for b,ws in by.items():
                values=[];As=Bs=ns=0
                for r in ws:
                    a=r['results'][method][reg];base=r['results'][baseline][reg]
                    s=np.array(a['sse']);t=np.array(base['sse']);n=np.array(a['pixels'])
                    assert np.array_equal(n,base['pixels']);ok=n>0
                    gain=10*np.log10(np.maximum(t[ok],1e-8)/np.maximum(s[ok],1e-8))
                    values.extend(gain);pos+=(gain>.2).sum();nfr+=len(gain)
                    As+=s.sum();Bs+=t.sum();ns+=n.sum()
                if values:d.append(np.mean(values));arm.append(As);ref.append(Bs);pix.append(ns)
            if not d:continue
            byreg[reg]=dict(db_vs_video=ci(d),blocks=d,pooled=10*np.log10(np.sum(ref)/np.sum(arm)),psnr=10*np.log10(255**2*np.sum(pix)/np.sum(arm)),gt_point2=float(pos/nfr),pixels=int(np.sum(pix)))
        out[method]=byreg
    times={}
    for m in methods:
        if m not in rows[0][1]['cost'] or rows[0][1]['cost'][m] is None:continue
        vs=[];merge=[];wv=[]
        for _,w in rows:
            c=w['cost'][m]
            if isinstance(c,dict):
                a=np.array(c['per_output_merge_ms'][4:]);v=c['common_video_ms']+c['prepare_guidance_ms']+a;merge.extend(a)
                wv.extend(w['weights'][m][4:])
            else:v=[c]
            vs.extend(v)
        times[m]=dict(host_ms_quantiles=np.quantile(vs,[.5,.95]).tolist(),merge_quantiles=np.quantile(merge,[.5,.95]).tolist() if merge else None,support=np.mean(wv) if wv else None)
    a=np.concatenate([w['latest_age_ms'][4:] for _,w in rows]);s=np.concatenate([w['read_span_ms'][4:] for _,w in rows])
    return dict(n=len(rows),blocks=len(by),methods=out,timing=times,acquisition=dict(age_ms=np.quantile(a,[0,.5,1]).tolist(),span_ms=np.quantile(s,[0,.5,1]).tolist(),reads=sum(w['frames'] for _,w in rows),outputs=len(rows)*12),area=out['200-video']['dark']['pixels']/out['200-video']['all']['pixels'])
def main(ride):
    rows=[(int(f.stem.split('-')[0]),io.read(f)) for f in sorted((P/'scores'/ride).glob('*json'))]
    o=result(rows);io.write(P/(ride+'.json'),o)
    print(ride,len(rows))
    for k,m in o['methods'].items():
        if k.endswith('-photo') or k.endswith('-single'):continue
        print(k,np.round(m['all']['db_vs_video'],4),round(m['all']['pooled'],4),round(m['dark']['db_vs_video'][0],3))
if __name__=='__main__':main(sys.argv[1])
