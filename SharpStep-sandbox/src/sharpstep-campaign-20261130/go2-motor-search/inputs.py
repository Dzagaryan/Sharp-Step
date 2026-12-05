from pathlib import Path
import numpy as np,sys,json
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'go2-motor-pixels'
sys.path.insert(0,str(BASE))
import bank as b
from bank import rigdata,nearest,write,read
def assign():
    d,_=rigdata();lt,rt=d['left_t'],d['right_t']
    prior=read(BASE/'design.json')['windows'];used={k:set(v for w in prior for v in w[k]) for k in ('left','right')}
    windows=[];excluded={}
    for j in np.arange(18,len(lt)-5,13):
        li=j+np.array([-4,-2,0,5]);ri=nearest(rt,lt[li]);t=lt[j]-lt[0]
        sp=next(((s,a,z) for s,a,z in [('train',0,48),('val',48,64),('test',64,112)] if a+.15<=t<z-.15),None)
        reason=next((k for k,x in [('boundary',sp is None),('stereo',np.max(abs(lt[li]-rt[ri]))>.002),('clock',np.max(abs(lt[li]-lt[j]-np.array([-.04,-.02,0,.05])))>.001),('old',bool(used['left'].intersection(li) or used['right'].intersection(ri)))] if x),None)
        if reason:excluded[reason]=excluded.get(reason,0)+1;continue
        s,a,z=sp
        windows.append(dict(j=int(j),split=s,block=int((t-a)//4),left=li.tolist(),right=ri.tolist(),t=lt[li].tolist(),rt=rt[ri].tolist(),clock=float(max(lt[j],rt[ri[2]]))))
    write(HERE/'design.json',dict(windows=windows,skipped=excluded))
if __name__=='__main__':
    if sys.argv[1]=='design':assign()
    else:
        b.H=HERE
        b.capture(sys.argv[1])
