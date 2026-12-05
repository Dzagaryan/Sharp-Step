from fast_scale import *
def lane_new(i):
    io.bind(i);s=io.read(P/'short-scale-selection.json')['scale'];setup(s);f=P/'fast30-windows';f.mkdir(exist_ok=True)
    for w in io.read(P/'design.json')['long'][i::4]:
        dst=f/f"{w['block']}-{w['window']}.json"
        data,target,_,_=rawdata('long',w,'extra');a=[q[-1] for q in data]
        im=np.stack([fastmerge(a[max(0,j-3):j+1],200) for j in range(len(a))]);io.write(dst,score(im,target))
if __name__=='__main__':
    with ProcessPoolExecutor(4) as q:list(q.map(lane_new,range(4)))
    from integrated_report import contrast
    rows=[]
    for f in (P/'fast30-windows').glob('*json'):
        s=io.read(P/'short-scale-selection.json')['scale']
        d=io.read(P/f'fast-{s}-windows'/'long'/f.name)['results'];d['fast30']=io.read(f)
        d.update(io.read(P/'scores'/'long'/f.name)['results']);rows.append((int(f.stem.split('-')[0]),d))
    io.write(P/'fast30.json',{m:{t:contrast(rows,m,['fast30'],t) for t in ('all','dark','bright')} for m in ['extra','equal','200-video','200-photon']})
