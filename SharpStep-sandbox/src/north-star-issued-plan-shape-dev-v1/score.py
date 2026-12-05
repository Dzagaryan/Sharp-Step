"""Evaluate all actually executed paths and all counterfactual packet assignments."""
import argparse,sys,itertools,os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;CONF=HERE.parent/'north-star-preview-shape-confirm-v1'
from policy import add_plan
sys.path.insert(0,str(CONF))
from shared import read,write,archive,BRANCH,ports,WEIGHTS,forecast,subposes,relative,sha,get_receipt,projected_pixels
from optics import match
sys.path.insert(0,str(CONF))
from aggregate import desc
MODES=('J','JP','JP_gate')
def audit(family_cpu):
    family,cpu=family_cpu;os.sched_setaffinity(0,{cpu})
    fam=read(CONF/'physics.json')['families'][family]
    source=[CONF/'physical'/(family+'-'+b) for b in BRANCH]
    rec=[get_receipt(src) for src in source]
    logs=[read(src/'wire.json')['events'] for src in source]
    assert all(set(e['kind'] for e in events)=={'issued','motor','observer'} for events in logs)
    data=[]
    for ix,(name,src) in enumerate(zip(BRANCH,source)):
        official=read(CONF/'scores'/(src.name+'.json'))['rows']
        s,jhead=ports(src);sp=archive(src/'shutter-poses.npz');z=archive(src/'physics/trajectory.npz');act=archive(src/'native-events.npz')
        telemetry=z['time_s'];clock=z['body_command_available_s']
        assert np.array_equal(clock,z['joint_target_available_s'])
        frames=[]
        for i,f in enumerate(fam['early']):
            current=official[i];c=(f+.5)/30;l=current['lock']
            last=np.searchsorted(clock,l+1e-12,side='right')-1
            tm=clock[last];cmd=z['body_command_m_s_rad_s'][0,last];js=z['joint_target_issued_rad'][0,last]
            ia=np.flatnonzero(telemetry[::20]+.020<=l+1e-12)[-1]
            gyro=float(z['imu'][0,ia*20,2]);local=float(cmd[2])
            motor_idx=np.flatnonzero(np.isclose(act['motor_s'],tm,rtol=0,atol=1e-10)).item()
            np.testing.assert_array_equal(js,act['joint_applied'][motor_idx]);np.testing.assert_array_equal(cmd,act['body_request'][motor_idx])
            assert tm<=l+1e-12 and l<fam['cut']-1e-9
            base=jhead.predict(c,l,'C_joint');h=s.predict(c,l,'S_joint');assert sha(base)==current['forecast_sha']['J'] and sha(h)==current['forecast_sha']['H']
            tr=relative(sp,20,f);gold=projected_pixels(tr[None],1.)[0];offsets=sp['times_ms20'][f]-c
            assert sha(subposes(base,offsets))==current['exposures']['20']['geometry']['J']['trajectory_sha']
            def metric(nodes):
                path=subposes(nodes,offsets);uv=projected_pixels(path[None],1.)[0]
                return {**match(uv,gold),'nodes_sha':sha(nodes),'path_sha':sha(path)}
            j_baseline=metric(base)
            ref=current['exposures']['20']['geometry'];np.testing.assert_allclose(j_baseline['w2_mse'],ref['J']['canonical']['w2_mse'],rtol=0,atol=1e-12)
            allrows={}
            for b,pkt in enumerate(rec):
                regHP=forecast(s,c,l,WEIGHTS,pkt);handHP,_=add_plan(h,c,l,gyro,local,WEIGHTS,pkt,False)
                np.testing.assert_array_equal(regHP,handHP)
                if b==ix:assert sha(regHP)==current['forecast_sha']['HP']
                jp,ap=add_plan(base,c,l,gyro,local,WEIGHTS,pkt,False)
                gate,on=add_plan(base,c,l,gyro,local,WEIGHTS,pkt,True)
                assert ap
                if on:np.testing.assert_array_equal(jp,gate)
                else:assert sha(base)==sha(gate)
                assert on==(abs(local-pkt['packet']['yaw_rad_s'])>1e-6)
                a=metric(jp);g=a if on else j_baseline
                allrows[BRANCH[b]]=dict(JP=a,JP_gate=g,gate_used=on,received_yaw=pkt['packet']['yaw_rad_s'],receipt_s=pkt['sim_s'],receipt_sha=pkt['sha256'])
            for gate in [True,False]:
                v,active=add_plan(base,c,l,gyro,local,WEIGHTS,None,gate)
                assert not active and sha(v)==sha(base)
            frames.append(dict(frame=f,lock=l,local_issue_s=float(tm),native_applied_host_s=float(act['motor_applied_host_s'][motor_idx]),
                        optical_motor_ack=None,local_yaw=local,gyro_wz=gyro,gyro_measured=float(telemetry[ia*20]),gyro_arrived=float(telemetry[ia*20]+.020),
                        actual_target_sha=sha(js),J=j_baseline,allocations=allrows))
        data.append(dict(branch=name,clip=src.name,frames=frames))
    return family,data

def aggregate(case):
    fams={}
    for key,rows in case.items():
        per={}
        for side,ids in [('both',[0,1]),('before',[0]),('after',[1])]:
            per[side]={}
            for group,inds in [('all',range(3))]+[(x,[i]) for i,x in enumerate(BRANCH)]:
                score={}
                for metric in ('w2_mse','shape_mse','centroid_mse'):
                    sets={}
                    for head in MODES:
                        vals=[]
                        for ix in inds:
                            for fr in ids:
                                current=rows[ix]['frames'][fr];v=current['J'] if head=='J' else current['allocations'][BRANCH[ix]][head]
                                vals.append(v[metric])
                        sets[head]=float(np.sqrt(np.mean(vals)))
                    score[metric]=sets
                per[side][group]=score
            per[side]['permutations']={}
            for head in ('JP','JP_gate'):
                temp={}
                for pp in itertools.permutations(range(3)):
                    vv=[rows[i]['frames'][fr]['allocations'][BRANCH[pp[i]]][head]['w2_mse'] for i in range(3) for fr in ids]
                    temp[''.join(map(str,pp))]=float(np.sqrt(np.mean(vv)))
                proper=temp['012'];rand=float(np.sqrt(np.mean(np.square(list(temp.values())))))
                bad=float(np.sqrt(np.mean([a*a for tag,a in temp.items() if all(int(c)!=i for i,c in enumerate(tag))])))
                per[side]['permutations'][head]=dict(each=temp,correct=proper,random=rand,deranged=bad,random_minus_correct=rand-proper,deranged_minus_correct=bad-proper)
        fams[key]=per
    summary={}
    for side in ('both','before','after'):
        summary[side]={}
        for group in ('all',*BRANCH):
            summary[side][group]={}
            for metric in ('w2_mse','shape_mse','centroid_mse'):
                xs=[r[side][group][metric] for r in fams.values()]
                stats={m:desc([v[m] for v in xs]) for m in MODES}
                for a,b in [('J','JP'),('J','JP_gate'),('JP','JP_gate')]:stats[a+'-'+b]=desc([v[a]-v[b] for v in xs])
                summary[side][group][metric]=stats
        summary[side]['permutations']={m:{k:desc([x[side]['permutations'][m][k] for x in fams.values()]) for k in ['correct','random','deranged','random_minus_correct','deranged_minus_correct']} for m in ('JP','JP_gate')}
    return dict(cases=case,families=fams,summary=summary)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--cpu',default='14,16,18');a=p.parse_args()
    fams=read(CONF/'design.json')['families'];cpu=list(map(int,a.cpu.split(',')))
    with ProcessPoolExecutor(len(cpu)) as executor:cases=dict(executor.map(audit,[(f['family'],cpu[i%len(cpu)]) for i,f in enumerate(fams)]))
    write(a.out,aggregate(cases))
