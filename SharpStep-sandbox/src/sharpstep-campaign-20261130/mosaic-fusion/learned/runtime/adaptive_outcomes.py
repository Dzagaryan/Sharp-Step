from outcomes import *
def compute(profile):
    obs=HERE/f'observed-adaptive-{profile}'/'rgb'
    baseline=json.loads((HERE/f'outcomes-{profile}.json').read_text())
    groups={};clocks=[]
    for b in range(3):
        with (HERE/'clocks'/f'val-rgb-adaptive-{profile}-b{b}.csv').open() as f:
            for r in csv.DictReader(f):
                l=int(r['l']);groups.setdefault((r['key'],int(r['start']),l),[]).append(r);clocks.append(r)
    assert len(clocks)==1080
    values={};fidelity={s:dict(n=0,different=0,over_one=0,max=0) for s in ('rgb','base_refit')}
    for (key,st,l),rr in groups.items():
        f=obs/key/f'{st}-{l}-base_refit.npy';fall=np.load(f);idx=np.load(f.with_suffix('.idx.npy'));assert np.array_equal(idx,np.arange(12))
        f=obs/key/f'{st}-{l}-rgb.npy';cand={}
        if f.is_file():cand=dict(zip(np.load(f.with_suffix('.idx.npy')),np.load(f)))
        with np.load(HERE/'references'/key/f'{st}-{l}.npz') as ref:
            for k,seq,ids in [('rgb',list(cand.values()),list(cand)),('base_refit',fall,list(idx))]:
                if not len(ids):continue
                d=abs(np.asarray(seq).astype('i2')-ref[k][ids]);fidelity[k]['n']+=d.size;fidelity[k]['different']+=int((d!=0).sum());fidelity[k]['over_one']+=int((d>1).sum());fidelity[k]['max']=max(fidelity[k]['max'],int(d.max()))
        with np.load(SRC/'images'/key/f'{st}.npz') as x:gt=x['sharp'][-12:];truth=x['truth'];n=int(x['n_all'])
        budgets={}
        for budget in (20,100/3):
            last=np.zeros_like(fall[0]);frames=[]
            for j,r in enumerate(rr):
                assert bool(int(r['emitted']))==(j in cand) and zlib.crc32(fall[j])==int(r['first_crc'])
                if j in cand:assert zlib.crc32(cand[j])==int(r['final_crc'])
                chosen='rgb' if j in cand and float(r['final_ms'])<=budget else 'base_refit' if float(r['first_ms'])<=budget else 'none'
                if budget>30:assert chosen==r['chosen']
                if chosen!='none':last=cand[j] if chosen=='rgb' else fall[j]
                frames.append(last)
            budgets[str(round(budget))]=metric(np.stack(frames),gt,truth,n)
        values[key,st,l]=budgets
    result={}
    for l in D:
        rr=[r for r in clocks if int(r['l'])==l]
        rates=dict(n=len(rr),refit=sum(float(x['first_ms'])<=100/3 for x in rr),rich_emitted=sum(int(x['emitted']) for x in rr),rich_received=sum(x['chosen']=='rgb' for x in rr),none=sum(x['chosen']=='none' for x in rr),latency_first=np.quantile([float(x['first_ms']) for x in rr],[.5,.95,.99]).tolist())
        con={}
        routes=sorted({k[0] for k in values})
        for budget in ('33','20'):
            for ref in ('base','base_refit','detail_planes','rgb'):
                a=np.array([np.mean([values[k,st,l][budget] for st in (38,98)],axis=0) for k in routes]);b=np.array([baseline['values_by_world'][str(l)][k][ref][budget] for k in routes])
                con[f'{budget}-adaptive-vs-{ref}']={k:ci(v) for k,v in zip(('db','epe','ret'),[(a-b)[:,0],(b-a)[:,2],(a-b)[:,3]])}
        result[l]=dict(rates=rates,contrasts=con)
    (HERE/f'adaptive-outcomes-{profile}.json').write_text(json.dumps(dict(profile=profile,results=result,fidelity=fidelity),indent=1)+'\n')
if __name__=='__main__':
    os.sched_setaffinity(0,{int(os.environ.get('METRIC_CPU','7'))});cv2.setNumThreads(1);compute(sys.argv[1])
