"""Enumerate all assigned outcomes including genuine engine terminations and partial native records."""
from pathlib import Path
import json
import numpy as np
from evaluate import D,read,write,MODE,DOSES
def main():
    d=read(D/'design.json');keys=[('runs',s,m) for s in d['clips'] for m in MODE]
    one=next(s for s in d['clips'] if s['clip_id']==d['families'][0]+'-reverse');keys.extend([('repeat',one,i) for i in ('plan','late')])
    out=[];policy={};affected={}
    for group,s,m in keys:
        p=D/group/s['clip_id']/m;decision=read(p/'decision.json');meta=read(p/'physics/metadata.json')
        with np.load(p/'native-events.npz') as z:n=len(z['motor_s']);last=float(z['sim_s'][-1])
        tr=meta['reset_environments']
        if tr:
            assert last>=s['packet']['apply_sim_s']+.4-1.e-9 and len(tr)==1 and np.isclose(last,tr[0]['begin_sim_s'])
        out.append(dict(group=group,key=s['clip_id'],lane=m,actuator_writes=n,last_sim_s=last,reset=tr,used_retained_writer=(p/'retained.log').exists()))
        if group=='runs':
            for voter,dose in decision['votes'].items():
                if DOSES[MODE.index(m)]!=dose:continue
                policy.setdefault(voter,[]).append(bool(tr))
                if tr:affected.setdefault(voter,[]).append(s['clip_id'])
    for a in policy.values():assert len(a)==90
    write(D/'completion.json',dict(primary_runs=270,direct=2,full=sum(not x['reset'] for x in out),
         terminated=[x for x in out if x['reset']],retained_writer=sum(x['used_retained_writer'] for x in out),joint_writes=sum(x['actuator_writes'] for x in out),
         by_method={k:sum(v) for k,v in policy.items()},affected=affected,inventory=out))
if __name__=='__main__':main()
