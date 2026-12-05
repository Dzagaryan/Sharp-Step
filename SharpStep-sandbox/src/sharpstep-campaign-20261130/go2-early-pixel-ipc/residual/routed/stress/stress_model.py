from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from route import *
STRESS=ROUTE/'stress'
class Stress(Routed):
    def evaluate(self,p,d,t,T,K):
        result={}
        for name,delay in [('native',0),('late1',.001),('late5',.005),('late10',.010),('drop1of5',0)]:
            k=(d['ct']<=T-.0025-delay)
            if name=='drop1of5':k=k&(d['ci']%5!=0)
            dd={**d,'ct':d['ct'][k],'cmd':d['cmd'][k]};rr=super().evaluate(p,dd,t,T,K)
            result[f'{name}_active']=rr['route_active']
            for h in (20,50):
                for a in ('ordinary','routed'):result[f'{name}_{h}_{a}']=rr[f'{h}_{a}']
        return result
