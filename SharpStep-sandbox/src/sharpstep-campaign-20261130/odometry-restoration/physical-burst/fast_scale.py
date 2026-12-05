from fast import *
import fast
def setup(s):
    fast.w=int(round(480*s));fast.h=int(round(364*s))
    fast.xs,fast.ys=np.meshgrid(np.arange(fast.w,dtype='f4'),np.arange(fast.h,dtype='f4'))
def lane_scale(arg):
    i,ride,s=arg;io.bind(i);setup(s)
    for win in io.read(P/'design.json')[ride][i::4]:
        out=P/f'fast-{s}-windows'/ride/f"{win['block']}-{win['window']}.json"
        if out.exists():continue
        rows={}
        for v in ('extra','equal') if ride=='long' else ('extra',):
            data,target,_,_=rawdata(ride,win,v);imgs=[fastmerge(a,200/len(a) if v=='equal' else 200) for a in data]
            rows[v]=score(np.stack(imgs),target)
        io.write(out,dict(results=rows))
def scaled_stats(ride,s):
    from integrated_report import contrast
    rows=[]
    for f in sorted((P/f'fast-{s}-windows'/ride).glob('*json')):
        it=P/'scores'/ride/f.name
        if not it.exists():continue
        r=io.read(it)['results'];r.update(io.read(f)['results']);rows.append((int(f.stem.split('-')[0]),r))
    if not rows:return None
    return {v:{t:contrast(rows,v,[b],t) for b in ['200-video'] for t in ('all','dark','bright')} for v in (('extra','equal') if ride=='long' else ('extra',))}
def main(ride):
    if ride=='short':scales=(.5,.75,1.)
    else:scales=(io.read(P/'short-scale-selection.json')['scale'],)
    result={}
    for s in scales:
        with ProcessPoolExecutor(4) as q:list(q.map(lane_scale,[(i,ride,s) for i in range(4)]))
        result[s]=scaled_stats(ride,s)
    if ride=='short':
        good=[s for s in scales if result[s]['extra']['all']['delta'][0]>=.2 and result[s]['extra']['all']['delta'][1]>0]
        selected=min(good) if good else max(scales,key=lambda s:result[s]['extra']['all']['delta'][0])
        io.write(P/'short-scale-selection.json',dict(scale=selected,stats=result))
    else:io.write(P/'long-scale.json',result)
if __name__=='__main__':main(sys.argv[1])
