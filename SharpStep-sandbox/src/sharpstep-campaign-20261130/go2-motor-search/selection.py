from windows import *
from search import metrics
import time
def main():
    ws=[w for w in read(HERE/'design.json')['windows'] if w['split']=='train'];stats={}
    heads=['base_sensor','angular_sensor','cv','hold','oracle']
    for w in ws:
        j=w['j']
        with np.load(HERE/'records/train'/f'{j}.npz') as z:
            ids=z['ids'];y=z['observed']
            if not len(ids):continue
            for r in (2,4,6):
                for m in heads:
                    xy=z[f'xy_{m}_{r}'];sc=z[f'sc_{m}_{r}']
                    for th in (.65,.75,.85,.92):
                        stats.setdefault((r,m,th),[]).append(metrics(xy,sc,th,ids,y)[:3])
    average={k:np.mean(v,0) for k,v in stats.items()};curve=[]
    for r in (2,4,6):
        opt=[]
        for m in heads[:-1]:
            for th in (.65,.75,.85,.92):
                good,bad,reject=average[r,m,th];oracle=average[r,'oracle',th][0]
                penalty=max(0.,bad-2.)+max(0.,80-oracle)
                opt.append((penalty,-good,bad,m,th,oracle))
        penalty,neg,bad,m,th,oracle=min(opt)
        curve.append(dict(radius=r,baseline=m,threshold=th,train_correct=-neg,false=bad,oracle=oracle,constraint_penalty=penalty,correct_to_oracle=-neg/oracle))
    selection=next((x for x in curve if x['correct_to_oracle']>=.75),curve[-1])
    d,_=source_data();old=windows('train');ts=np.array([w['clock'] for w in old])-.0025
    legs,_=held(d['st'],d['legs'],ts);tertiles=np.quantile(np.sqrt(np.mean(legs[:,12:24]**2,axis=1)),[1/3,2/3])
    report={f'{r}/{m}/{th}':v.tolist() for (r,m,th),v in average.items()}
    write(HERE/'train-surface.json',report)
    write(HERE/'FROZEN.json',dict(utc=time.strftime('%FT%TZ',time.gmtime()),**selection,curve=curve,leg_rms_tertiles=tertiles.tolist(),parent_sha=checksum(BASE/'parameters.pkl'),ablations_sha=checksum(HERE/'ablations.pkl'),source={n:checksum(HERE/n) for n in ('selection.py','search.py','windows.py','inputs.py','PROTOCOL.md','design.json')},parent_known='all outcomes from 10ms-earlier locations in the same route'))
    print(selection,flush=True)
if __name__=='__main__':main()
