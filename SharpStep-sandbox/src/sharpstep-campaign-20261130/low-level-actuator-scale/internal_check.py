import joblib
from bank import HERE
from fit import read,event_truth,forecasts
from study import metrics,mean,write
b=read('partial');y,z=event_truth(b);out={}
for size in (18,54):
    model=joblib.load(HERE/'models'/f'{size}.joblib')
    nom,di,diff,st=forecasts(model,b)
    tab={}
    for h in (0,1):
        for m in ['linear50','ensemble','hybrid']:
            for d in ['word4','contact32','regularized32']:
                half=diff[d][:,h]
                s,_=metrics(y[:,h],z[:,h],nom[m][:,h]+half,half)
                tab[f'{h}_{m}_{d}']={k:mean(s[k]) for k in ('blind','informed','gain','oracle_response_gain','delta_gain','radius')}
    out[size]=tab
write('train-sanity.json',out)
