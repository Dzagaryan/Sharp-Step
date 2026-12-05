from summarize import *
def detail(view,ride):
    src=P/'additional'/ride/view
    rows=[(int(f.stem.split('-')[0]),io.read(f)) for f in sorted(src.glob('*json'))];blocks=sorted(set(b for b,r in rows))
    train=sorted((P/'additional'/'short'/view).glob('*json'))
    def joined(rs):return np.array([r['frame_stats'] for r in rs]).sum((0,1,2))
    w=weights(joined([io.read(f) for f in train]));t=weights(joined([r for b,r in rows]))
    out={'weights_short':w.tolist(),'weights_tuned':t.tolist(),'ranges':{},'fixed':{}}
    def block_boot(records):
        tabs={b:[] for b in blocks};base=ss=n=above=fr=0
        for b,db,s,x,px,count,nf in records:
            tabs[b].append(db);base+=s;ss+=x;n+=px;above+=count;fr+=nf
        return dict(delta=interval([mean(v) for v in tabs.values()]),pooled=10*np.log10(base/ss) if ss else None,pixels=n,frames_above_fraction=above/fr if fr else None)
    for reg in ('one_three','three_eight'):
        m=[]
        for b,r in rows:
            a=r['ranges'][reg];s=a['cross']
            m.append((b,mean([z['db'] for z in s]),*map(np.mean,[[z[k] for z in s] for k in ('base','sse','n','above','frames')])))
        out['ranges'][reg]=block_boot(m)
    for label,par in [('short',w),('tuned',t)]:
        m=[]
        for b,r in rows:
            a=np.array(r['frame_stats']);base=a[...,0];s=loss(a,par);d=10*np.log10(base/s)
            m.append((b,float(d.mean()),base.sum()/2,s.sum()/2,a[...,-1].sum()/2,(d>.20).sum()/2,d.size/2))
        out['fixed'][label]=block_boot(m)
    return out
if __name__=='__main__':
    out={}
    for view in ('central','full'):
        for ride in ('short','long'):
            out[f'{view}-{ride}']=detail(view,ride)
    io.write(P/'fixed-ranges.json',out)
