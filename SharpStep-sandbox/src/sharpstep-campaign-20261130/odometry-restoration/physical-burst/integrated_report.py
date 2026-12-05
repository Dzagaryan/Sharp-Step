from burst_aggregate import *
def read_join(ride):
    rows=[]
    for f in sorted((P/'scores'/ride).glob('*json')):
        it=P/'integrated-windows'/ride/f.name
        if it.exists():
            a=io.read(f)['results'];a.update(io.read(it)['results'])
            rows.append((int(f.stem.split('-')[0]),a))
    return rows
def contrast(rows,key,ref,reg):
    groups=defaultdict(list);ab=bb=nt=pos=0
    for b,r in rows:
        a=np.array(r[key][reg]['sse'])
        v=np.min([r[k][reg]['sse'] for k in ref],axis=0)
        n=np.array(r[key][reg]['pixels']);ok=(n>0)&(a>0)&(v>0)
        g=10*np.log10(v[ok]/a[ok]);groups[b].extend(g);ab+=a[ok].sum();bb+=v[ok].sum();nt+=len(g);pos+=np.count_nonzero(g>.2)
    return dict(delta=ci([np.mean(v) for v in groups.values() if v]),pooled=10*np.log10(bb/ab),gt_point2=float(pos/nt))
def main(ride):
    dev=read_join('short');assert len(dev)==12
    selected={};results={};rows=read_join(ride)
    for d in (200,50):
        kind=[f'{d}-{x}' for x in ('integrate','integrate_gyro','short')]
        base=f'{d}-video';primary=f'{d}-equal-gdis';best=max(kind,key=lambda x:contrast(dev,x,[base],'all')['delta'][0]);selected[d]=best
        keys={t:[t] for t in kind+[base]};keys.update(best_short=[best],oracle_frame=kind,visual=[f'{d}-equal-visual'])
        results[d]={m:{k:contrast(rows,primary,ref,k) for k in ('all','dark','bright')} for m,ref in keys.items()}
    io.write(P/('integration-'+ride+'.json'),dict(selected_on_short=selected,n=len(rows),results=results))
    print(ride,len(rows),selected)
    for d in (200,50):
        for k,r in results[d].items():print(d,k,np.round(r['all']['delta'],3),round(r['all']['pooled'],3))
if __name__=='__main__':main(sys.argv[1])
