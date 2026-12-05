from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model import *
ROUTE=OUT/'routed'
class Routed(ResidualScorer):
    def evaluate(self,p,d,t,T,K):
        result=super().evaluate(p,d,t,T,K)
        new=np.any(np.diff(d['cmd'],axis=0)!=0,axis=1)
        active=bool(np.any(new&(d['ct'][1:]>=T-.0025-.020)&(d['ct'][1:]<=T-.0025)))
        result['route_active']=np.asarray(active)
        for h in (20,50):result[f'{h}_routed']=result[f"{h}_{'motor' if active else 'ordinary'}"].copy()
        return result
