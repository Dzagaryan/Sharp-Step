from oracle import *
from aggregate import interval
from collections import defaultdict
def mean(v):
    v=[s for s in v if s is not None];return np.mean(v) if v else None
def summarize(rows):
    v=rows[0][1];out={};blocks=sorted(set(b for b,_ in rows))
    for scale,regions in v['results'].items():
        out[scale]={}
        for reg,choices in regions.items():
            out[scale][reg]={}
            for kind in choices:
                vals={b:[] for b in blocks};ct=defaultdict(float)
                for b,r in rows:
                    rep=r['results'][scale][reg][kind];vals[b].append(mean([u['db'] for u in rep]))
                    for k in ('n','sse','base','frames','above','regions','regions_above'):ct[k]+=np.mean([u[k] for u in rep])
                block=[mean(vals[b]) for b in blocks]
                out[scale][reg][kind]=dict(delta=interval(block),block=block,pooled=10*np.log10(ct['base']/ct['sse']) if ct['sse'] else None,frames_above_fraction=ct['above']/ct['frames'] if ct['frames'] else None,regions_above_fraction=ct['regions_above']/ct['regions'] if ct['regions'] else None,**ct)
    pixels={k:sum(r['pixels'][k] for _,r in rows) for k in v['pixels']}
    return dict(n=len(rows),regions=out,pixels=pixels,components=sum(r['new_components'] for _,r in rows),windows_new=sum(r['new_components']>0 for _,r in rows))
def main():
    all={}; glob={}
    for view in ('central','full'):
        glob[view]={}
        for ride in ('short','long'):
            rows=[(int(f.stem.split('-')[0]),io.read(f)) for f in sorted((P/'scores'/ride/view).glob('*json'))]
            if not rows:continue
            g=np.sum([r['global_sufficient'] for _,r in rows],axis=(0,1));glob[view][ride]=g
            key=f'{view}-{ride}';all[key]=summarize(rows)
            print(key,len(rows),flush=True)
            for reg in ('all','visible','rejected','near3','near1'):
                u=all[key]['regions']['16'][reg]['cross'];print(reg,u['delta'],u['frames_above_fraction'],flush=True)
        for ride,g in glob[view].items():
            st=weights(glob[view]['short']);tuned=weights(g)
            all[f'{view}-{ride}']['constant']=dict(short_weights=st.tolist(),target_weights=tuned.tolist(),short_db=10*np.log10(g[0]/loss(g,st)),target_db=10*np.log10(g[0]/loss(g,tuned)))
    io.write(P/'summary.json',all)
if __name__=='__main__':main()
