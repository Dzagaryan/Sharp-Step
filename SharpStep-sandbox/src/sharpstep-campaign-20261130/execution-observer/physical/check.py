from study import *
from data import grand
import importlib.util
def main():
    lib=HERE/'portable/predictor.py';sp=importlib.util.spec_from_file_location('external_observer',lib);module=importlib.util.module_from_spec(sp);sp.loader.exec_module(module);scorer=module.Predictor()
    errors=[];samples=0;deep=[]
    for name in DES['grandtour']['holdout']:
        s=grand(name)
        with np.load(HERE/'predictions'/(name+'.npz')) as trace:
            for j in np.unique(np.linspace(0,len(trace['id'])-1,min(3,len(trace['id']))).astype(int)):
                t=float(trace['t'][j]);old=trace['old'][j];new=trace['u'][j]
                for cut in CUTS:
                    allowed=t+(cut-5)*.001
                    slim={k:s[k] for k in ('it','irx','iv','st','srx','v','w','prop','lever','basefromcam','age_imu','age_state')}
                    ia=slim['irx']<=allowed;ib=slim['srx']<=allowed
                    limited={**slim}
                    for key in ('it','irx','iv'):limited[key]=slim[key][ia]
                    for key in ('st','srx','v','w','prop'):limited[key]=slim[key][ib]
                    a=scorer.predict(slim,t,cut,old,new);b=scorer.predict(limited,t,cut,old,new)
                    assert a['eligible'].all() and b['eligible'].all()
                    for method in ('sensor','current','integrated'):
                        np.testing.assert_array_equal(a[method],b[method])
                        errors.append(float(np.max(abs(a[method][0]-trace[f'{cut}_{method}_prediction'][j]))))
                    swap=scorer.predict(limited,t,cut,old,old)
                    np.testing.assert_array_equal(a['sensor'],swap['sensor'])
                    np.testing.assert_allclose(swap['current'][0],trace[f'{cut}_swap_old_prediction'][j],atol=2e-7)
                    samples+=1
        deep.append(name)
    assert max(errors)<2e-7
    write(HERE/'verification.json',dict(utc=time.strftime('%FT%TZ',time.gmtime()),missions=len(deep),event_cutoff_combinations=samples,max_pose_component_difference=max(errors),future_stock_samples_physically_removed='byte-identical predictions',sensor_output_independent_of_new_command='byte identical',no_external_target_channels_in_interface=True,old_packet_counterfactual_verified=True,portable_sha=digest(HERE/'physical-command-predictor.tar.gz'),frozen_sha=digest(HERE/'FROZEN.json')))
if __name__=='__main__':main()
