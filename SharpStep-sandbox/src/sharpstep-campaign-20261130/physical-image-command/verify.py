from analyze import *
def main():
    report={};outcomes={};checks={};timeinfo={}
    modes=['pre50','pre25','delay20','late_imu']
    for tag in SPEC['holdout']:
        with np.load(P/'traces/pre50'/(tag+'.npz')) as file:base=dict(file)
        with np.load(P/'sensors'/(tag+'.npz')) as file:sensors=dict(file)
        with np.load(P/'inputs/pre50'/(tag+'.npz')) as file:av=file['hascmd'];age=file['age']
        query=sensors['cam_t'][101:700]+.1-.05;t=sensors['cam_t'][102:701]
        yy,xx=np.where(base['mask']);row=base['target'][yy,xx,1]
        lead=(t[yy]+(4*row+1.5-640)*.000025-query[yy])*1000
        delta=np.diff(sensors['cam_t'][100:701])*1000;timeinfo[tag]=dict(target_row_actual_lead_ms=quant(lead),frame_interval_ms=quant(delta),no_cmd=int((~av).sum()),available_age_ms=quant(age[av]*1000),all_age_ms=quant(age*1000),earliest_next_exposure_lead_ms=float(np.min(t-.0215-query)*1e3))
        outcomes[tag]={};checks[tag]={}
        for m in ['pre50','late_imu']:
            with np.load(P/'traces'/m/(tag+'.npz')) as file:tt=dict(file)
            v=tt['mask'];n=v.sum(1);actual={}
            for arm in ['old','body','current','late_rgb_current','late_rgb_old','late_rgb_last']:
                err=np.linalg.norm(tt['xy_'+arm]-tt['target'],axis=2);ok=tt['success_'+arm]
                e=(np.where(ok,np.minimum(err,20),20.)*v).sum(1)/n.clip(1);gap=np.max(abs(e-tt['score_'+arm]))
                assert gap<.00002
                checks[tag][m+'_'+arm]=float(gap);actual[arm]=e
            for key,mask in base.items():
                if not key.startswith('group_'):continue
                g=key[6:];valid=mask&tt['group_all']&(n>0)
                outcomes[tag].setdefault(g,{})[m]={arm:float(val[valid].mean()) if valid.any() else None for arm,val in actual.items()}
    for g in ['all','changed','changed_after_last','command_available','no_recent_command']:
        z={}
        for name,(m,can,ref) in dict(PRE=('pre50','current','old'),late_IMU=('late_imu','current','old'),late_RGB=('pre50','late_rgb_current','late_rgb_old'),late_IMU_and_RGB=('late_imu','late_rgb_current','late_rgb_old')).items():
            gains=[outcomes[t][g][m][ref]-outcomes[t][g][m][can] if outcomes[t][g][m][ref] is not None else None for t in SPEC['holdout']]
            z[name]=dict(by_route=gains,CI=ci(gains))
        for alt in ('late_IMU','late_RGB','late_IMU_and_RGB'):
            a=z['PRE']['by_route'];b=z[alt]['by_route'];z['early_minus_'+alt]=ci([x-y if x is not None and y is not None else None for x,y in zip(a,b)])
        report[g]=z
    write(P/'verification.json',dict(mean_gain_same_pre50_groups=report,source_and_target_clock=timeinfo,numeric_max_disagreement=checks))
if __name__=='__main__':main()
