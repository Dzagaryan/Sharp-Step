"""Causal prefix, ADC/electron parity, eligibility, command substitutions and conditional optical mechanisms."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.stats import spearmanr
from capture_hdr import H,P,S,LIGHTS,read,lum
import sys
sys.path.insert(0,str(H))
from score import stats,write
def main():
    specs=read(P/'confirmation/design.json')['clips'][:36];data=read(H/'dev/summary-final.json');families=list(data['families']);diag={};maxdev=0;total_gain_checks=0;receipts=[];counts={}
    for f in families:
        group=[s for s in specs if s['family']==f];prefix=None;features=[]
        for s in group:
            k=s['clip_id'];d=H/'dev'/k;b=s['packet']['apply_sim_s'];cut=b-.020
            with np.load(d/'prior.npz') as z:
                keep=z['centers']+.012<=cut+1e-9;raw=z['frames'][keep];uv=z['uv']
                assert len(raw)==4
                clock=z['centers'][keep];dig=hashlib.sha256(raw.tobytes()).hexdigest()
            p=read(d/'policies.json');bus=read(P/'confirmation/runs'/k/'zero/wire.json')['events']
            packet=next(x for x in bus if x['kind']=='observer');assert hashlib.sha256(bytes.fromhex(packet['hex'])).hexdigest()==packet['sha256'] and packet['sim_s']<=cut
            receipts.append(cut-packet['sim_s'])
            sensors={key:[p[key][mode] for mode in ('photo','sensor')] for key in LIGHTS}
            if prefix is None:prefix=(dig,uv,clock,sensors)
            else:
                assert dig==prefix[0] and sensors==prefix[3]
                np.testing.assert_array_equal(uv,prefix[1]);np.testing.assert_array_equal(clock,prefix[2])
            with np.load(d/'metrics.npz') as z:boxes=z['boxes'];center=z['center'];vis=z['visible']
            assert np.allclose(np.diff(center),1/30) and center[0]>b
            with np.load(d/'observed.npz') as z:
                raws=z['raw'];gt=np.array(z['reference'],dtype='f4')
            total_gain_checks+=raws[:,:,:4].size
            error=np.abs(np.minimum(255,4*raws[:,:,::2].astype('i2'))-raws[:,:,1::2].astype('i2'))
            maxdev=max(maxdev,int(error.max()));assert error.max()<=2
            shade=[]
            for ci in range(2):
                x0,y0,x1,y1=boxes[2,ci];base=lum(gt[0,ci])[y0:y1,x0:x1];zy=lum(gt[2,ci])[y0:y1,x0:x1]
                shade.append(float(np.std(np.log(np.clip(zy/np.maximum(.001,base),.1,15)))))
            features.append(float(np.mean(shade)))
            for l in LIGHTS:
                for m in ('plan','wrong','observed_sensor','photo','best_fixed_loo'):
                    if m=='best_fixed_loo':continue
                    a=counts.setdefault(l+'_'+m,[0]*8)
                    for arm in p[l][m]:a[arm]+=1
        diag[f]=dict(local_shadow_log_illum_std=float(np.mean(features)),local_shadow_information_db=float(data['families'][f]['shadow']['local_bound']))
    a=np.array([[item['local_shadow_log_illum_std'],item['local_shadow_information_db']] for item in diag.values()]);coef,p=spearmanr(a[:,0],a[:,1])
    nstrong=sum(a[:,1]>.2);g=data['summary']['dynamic']['absolute']
    report=dict(families=12,branches=len(specs),prefixes='four common observations bitwise equal in each lighting mode, identical sensor/photo choices within family',gain_same_electrons_max_ADC_error=maxdev,
      gain_checks=int(total_gain_checks),min_packet_margin_ms=1000*float(min(receipts)),local_shadow_family_rho=float(coef),rho_p=float(p),n_local_shadow_gt_020_db=int(nstrong),
      local_shadow_max_db=float(max(a[:,1])),max_full_dynamic_gain=float(max(np.mean([data['families'][f][l]['full_bound'] for l in LIGHTS[1:]]) for f in families)),
      settings_counts=counts,shadow=diag)
    write(H/'dev/audit.json',report)
if __name__=='__main__':main()
