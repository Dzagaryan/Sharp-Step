import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;src=H.parent/'four-stage-row-ready-live-v1/cases'
read=lambda p:json.loads(p.read_text())
def save(name,d):(H/name).write_text(json.dumps(d,indent=1,allow_nan=False)+'\n')
def p95(vals):return float(np.quantile(vals,.95,method='inverted_cdf'))
def collect_marks(case):
    e=read(case/'events.json');acts=e['acts'];fs=e['frames'];tiles=read(case/'row-events.json')
    w=np.load(case/'wall-clock.npz');ep=float(w['epoch'])
    return dict(fs=fs,tiles=tiles,h=w['host_s']-ep,phy=w['time_s'],ep=ep,poll=np.array([a['poll_host']-ep for a in acts]),applied=np.array([a['applied_host']-ep for a in acts]),acts=acts)
def choose(ready,poll,applied,center):
    release=np.maximum.accumulate(ready)
    selected={};n=0
    for k,pt in enumerate(poll):
        nxt=int(np.searchsorted(release,pt,side='right'))
        if nxt>n:selected[nxt-1]=k;n=nxt
    return np.array([applied[selected[i]]-c if i in selected else np.inf for i,c in enumerate(center)]),selected
def row_sim(z,shift,model):
    ep,h,phy,fs=z['ep'],z['h'],z['phy'],z['fs'];times=[];optend=[];legal=[]
    def tick(when):return int(np.searchsorted(phy,when-1e-10))
    for i,f in enumerate(fs):
        m=z['tiles'][str(i)]
        def schedule(delta):
            cores=np.full(3,-np.inf);finish=[]
            for tile in m:
                j=tick(tile['observed_sim']);jj=tick(tile['sim_end']+delta)
                arrived=tile['kick']-ep+h[jj]-h[j]
                k=int(np.argmin(cores));start=max(cores[k],arrived)
                cores[k]=start+(tile['adc']-tile['begin'])
                finish.append(cores[k])
            return max(finish)
        end=f['last_row_end_s']+shift
        before=tick(f['last_row_end_s']);after=tick(end)
        d=h[after]-h[before] if model=='final_tick' else schedule(shift)-schedule(0.)
        times.append(f['raw_host']-ep+d);optend.append(end)
        legal.append(max(end,h[after]))
    return np.array(times),np.array(optend),np.array(legal)
def estimate(z,phase,model):
    f=z['fs'];shift=phase*.001;poll=z['poll'];apply=z['applied'];ep=z['ep']
    cs=np.array([r['center_s'] for r in f])+shift
    post=np.array([r['ready_host']-r['raw_host'] for r in f])
    raw,end,legal=row_sim(z,shift,model)
    ready=raw+post
    age,pick=choose(ready,poll,apply,cs)
    ids=np.arange(6,66);deadline=cs+1/30
    k=np.searchsorted(apply,deadline+1.e-10,side='right')-1;latest=poll[k]
    needed=(ready-latest)*1000;budget=(latest-cs)*1000
    def count(r):
        ages,chosen=choose(r,poll,apply,cs)
        return int((ages[ids]<=1/30+1e-10).sum())
    if phase==0:
        real={a['selected']:a['tick'] for a in z['acts'] if a['selected'] is not None}
        assert all(real.get(i)==pick.get(i) for i in ids),(model,real,pick)
    per=[]
    for i in ids:
        per.append(dict(id=int(i),deadline_tick=int(k[i]),selected_tick=pick.get(int(i)),budget_ms=float(budget[i]),post_ms=float(post[i]*1000),raw_ms=float((raw[i]-cs[i])*1000),ready_ms=float((ready[i]-cs[i])*1000),required_release_gain_ms=float(max(0.,needed[i])),last_tick_ms=float((legal[i]-cs[i])*1000),legal_earliest_raw_with_post_ms=float((legal[i]+post[i]-cs[i])*1000)))
    return dict(timely=count(ready),motor_p95_ms=p95(age[ids]*1000),ready_p95_ms=p95((ready-cs)[ids]*1000),gain_for57_ms=max(0.,p95(needed[ids])),no_post=count(raw),instant_at_phys_tick_then_same_post=count(legal+post),instant_at_last_row_then_same_post=count(end+post),speedup={str(ms):dict(release=count(np.maximum(ready-ms*.001,legal)),raw=count(np.maximum(raw-ms*.001,legal)+post)) for ms in (0,1,2,3,4,5,6,8,10,12,15)},rows=per)
def main():
    routes={p.name:collect_marks(p) for p in sorted(src.glob('*-B-rows'))}
    scenarios={};ranking=[]
    for ph in range(20):
        table={}
        for m in ['final_tick','six_tiles']:
            table[m]={k:estimate(v,ph,m) for k,v in routes.items()}
        scenarios[ph]=table
        sums=[sum(r['timely'] for r in z.values()) for z in table.values()]
        low=min(r['timely'] for z in table.values() for r in z.values())
        ranking.append((min(sums),low,np.mean(sums),-ph))
    chosen=-max(ranking)[-1];base=scenarios[0]
    expected=min(sum(r['timely'] for r in b.values())-sum(r['timely'] for r in base[k].values()) for k,b in scenarios[chosen].items())
    summary=dict(chosen_phase=chosen,predicted_gain=expected,native_warranted=bool(expected>=10 or max(ranking)[1]>=57),scenarios=scenarios)
    save('budget.json',summary)
    print(chosen,expected,sorted(ranking,reverse=True)[:8])
if __name__=='__main__':main()
