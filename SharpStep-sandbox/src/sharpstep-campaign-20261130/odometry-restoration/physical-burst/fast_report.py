from integrated_report import *
def main2(ride):
    rows=[]
    for f in sorted((P/'fast-windows'/ride).glob('*json')):
        p=P/'scores'/ride/f.name
        if not p.exists():continue
        row=io.read(p)['results'];row.update(io.read(f)['results'])
        q=P/'integrated-windows'/ride/f.name
        if q.exists():row.update(io.read(q)['results'])
        rows.append((int(f.stem.split('-')[0]),row))
    out={}
    for v in ('equal','extra'):
        ref=['200-video',f'200-{v}-visual',f'200-{v}-visual-photo']
        if all('200-short' in r for _,r in rows):ref+=['200-short','200-integrate_gyro']
        out[v]={k:{region:contrast(rows,v,[k],region) for region in ('all','dark','bright')} for k in ref}
    io.write(P/('fast-'+ride+'.json'),dict(n=len(rows),results=out))
    for k,r in out.items():print(k,[(m,np.round(d['all']['delta'],3)) for m,d in r.items()])
if __name__=='__main__':main2(sys.argv[1])
