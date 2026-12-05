from shared import HERE,read,save,fit,predict,choice,MASKS,NAMES,COLS
from infer import evaluate,summarize,skill
import numpy as np

if __name__=='__main__':
    data=[read(p) for p in sorted((HERE/'train-scores').glob('*.json'))]
    assert len(data)==len(set(r['group'] for r in data))==40
    loo=[]
    for r in data:
        other=[x for x in data if x['group']!=r['group']]
        assert len(other)==39
        loo.append(evaluate(fit(other),r))
    params=fit(data); common=predict(params,np.zeros(4),False)
    save(HERE/'model.json',dict(names=NAMES,metrics=COLS,masks=MASKS,params=params,common_mask=choice(common),common_predictions=common.tolist()))
    save(HERE/'train-loo.json',dict(summary=summarize(loo),prediction=skill(loo),cases=loo))
