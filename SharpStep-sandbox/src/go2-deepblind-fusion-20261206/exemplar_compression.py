"""Measure which delivered measurements survive the exemplar selector's 12-dimensional projections."""
import csv
import numpy as np
from exemplar_data import ROOT,raw_histories
from choice_train import Samples
from exemplar_model import Gallery
from shutter_visibility import rows
from study_data import HERE,write_rows

GROUPS={'s':{'all_sensors':slice(None),'imu':slice(0,6),'joints':slice(7,31),'contact_force':slice(32,36),
             'foot_position':slice(37,49),'sensor_ages':[6,31,36,49]},
        'c':{'all_commands':slice(None),'body_velocity':slice(0,3),'joint_targets':slice(4,16),
             'plan_yaw':slice(18,19),'plan_delivery_and_timing':[17,19,20],'command_ages':[3,16]}}
SETS=('strong','cmd_response','cmd_near_contact','impact','support_change','joint_gap')


def main():
    g=Gallery(ROOT/'gallery.npz')
    labels={(r['family'],r['route'],r['frame']):r for r in rows(HERE/'groups/maneuvers-development.csv')}
    results=[]
    for split in ('train','validation'):
        d=Samples(split);meta=d.metadata(d.keys);fam=np.array([r['family'] for r in meta])
        keys=[(r['family'],r['route'],str(r['frame'])) for r in meta]
        if not all(int(labels[k]['strong']) for k in keys):raise ValueError('Non-strong frame')
        for prefix,original in zip(('s','c'),raw_histories(d),strict=True):
            z=g.history(original,prefix)
            mean=g.data[prefix+'_mean'];basis=g.data[prefix+'_basis'];scale=g.data[prefix+'_scale']
            approx=mean+(z*scale) @ basis.T
            before=(original-mean).reshape(len(original),10,-1).astype('f8')
            diff=(original-approx).reshape(before.shape).astype('f8')
            for group,col in GROUPS[prefix].items():
                variance=(before[:,:,col]**2).mean((1,2))
                error=(diff[:,:,col]**2).mean((1,2))
                for pop in SETS:
                    chosen=np.array([bool(int(labels[k][pop])) for k in keys])
                    families=sorted(set(fam[chosen]))
                    if not families:continue
                    pair=np.array([[a[(fam==f)&chosen].mean() for a in (variance,error)] for f in families])
                    denom,err=pair.mean(0)
                    gain=lo=hi=''
                    if denom>1.e-12:
                        gain=100*(1-err/denom)
                        if len(families)>1:
                            ix=np.random.default_rng(126206).integers(len(families),size=(20000,len(families)))
                            b,e=pair[ix].mean(1).T
                            valid=b>1.e-12
                            if valid.all():lo,hi=np.quantile(100*(1-e/b),[.025,.975])
                    results.append(dict(split=split,cohort=pop,stream=prefix,field=group,frames=int(chosen.sum()),families=len(families),
                      variance_from_training_mean=denom,reconstruction_mse=err,percent_energy_retained=gain,low=lo,high=hi))
    write_rows(ROOT/'history-compression.csv',results)

if __name__=='__main__':main()
