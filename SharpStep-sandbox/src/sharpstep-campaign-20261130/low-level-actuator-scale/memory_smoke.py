import joblib
from bank import HERE
from fit import read,combine,forecasts,event_truth
import memory
from study import metrics,mean,write
b=read('partial');model=joblib.load(HERE/'models/54.joblib');memory.fit_adapt(model,combine(54),54)
nom,mid,diff,_=forecasts(model,b)
nom.update(memory.use(model,b,joblib.load(HERE/'models/adapt-54.joblib'),'partial'))
y,z=event_truth(b);out={}
for name,n in nom.items():
    d=diff['impact32'];k=n[:,1]+d[:,1];s,_=metrics(y[:,1],z[:,1],k,d[:,1])
    out[name]={f:mean(s[f]) for f in ('blind','informed','gain','oracle_response_gain','delta_gain','radius')}
write('train-proprio-sanity.json',out)
