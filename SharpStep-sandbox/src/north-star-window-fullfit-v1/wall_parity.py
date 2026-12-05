from estimator import HERE,RUNS,read,save
import numpy as np
def main():
    aux=read(HERE/'wall-optical-witness.json')
    computed={r['case']:r for r in read(HERE/'wall.json')['route']['cases']}
    tested=[]
    for case in aux:
        name=case['case']
        row=computed[name]
        for arm in ('F8','S','C'):
            path=RUNS/'north-star-window-live-v1'/'scores-live'/(name+'-'+arm+'-stop.json')
            d=read(path)['quality']
            assert d['reference_sha']==case['sharp_sha'] and d['eligible']==row['eligible']
            ours=row['outcomes']['actual_'+arm+'_motion'];their=d['scores']['available']
            for k,i in [('epe',0),('retention',1),('full_db',2),('crop_db',3)]:
                x,y=ours[i],their[k]
                if x is None or y is None:assert x is None and y is None
                else:np.testing.assert_allclose(x,y,atol=1e-7,rtol=0)
            tested.append(dict(case=name,arm=arm,sharp_sha=d['reference_sha'],eligible=d['eligible']))
    assert len(tested)==27
    save(HERE/'wall-parity.json',dict(checked_windows=27,rows=tested))
if __name__=='__main__':main()
