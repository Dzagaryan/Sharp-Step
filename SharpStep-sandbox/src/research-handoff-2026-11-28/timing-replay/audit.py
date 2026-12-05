"""Read-only retrospective of the registered noisy GS20 images, fixed decoder and predictors."""
import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import t as student

outdir = Path(__file__).resolve().parent
runs = outdir.parents[1]
training = runs / 'trajectory-wiener-cnn-v1'
series = runs / 'north-star-preview-shape-confirm-v1'
sys.path.insert(0, str(training))
from calibrated import apply
from experiment import models, metrics
sys.path.insert(0, str(runs / 'north-star-fast-turn-preview-map-transfer-dev-v1'))
from operator_map import forecast, subposes
from measure import compare_geometry, relative
from servo_motion import ServoMotion

def read(path):
    return json.loads(path.read_text())

def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()

reference = {(r['clip'], r['frame']): r for r in read(training/'noisy-calibrated.json')}
model = models()['rapid']
with (training/'strength.pkl').open('rb') as f:
    calibration = pickle.load(f)['rapid']
with np.load(runs/'north-star-preview-mechanism-v1/head-preview60.npz') as weights:
    response = dict(weights)
output = []
for bankfile in sorted((series/'images').glob('*.npz')):
    clip = bankfile.stem
    folder = series/'physical'/clip
    scores = read(series/'scores'/f'{clip}.json')
    receipt = next(e for e in read(folder/'wire.json')['events'] if e['kind']=='observer')
    assert json.loads(bytes.fromhex(receipt['hex'])) == receipt['packet']
    sensor = ServoMotion()
    with np.load(folder/'physics/trajectory.npz') as z:
        imu, joints, feet = (z[k][0] for k in ['imu','joints','contacts_n'])
        for i, timestamp in enumerate(z['time_s']):
            sensor.telemetry(timestamp, imu[i,:3], imu[i,3:], joints[i,:12], joints[i,12:], feet[i])
        for timestamp, cmd, target in zip(z['joint_target_available_s'], z['body_command_m_s_rad_s'][0], z['joint_target_issued_rad'][0]):
            sensor.issued(timestamp, cmd, target)
    with np.load(bankfile) as images, np.load(folder/'shutter-poses.npz') as truth:
        for idx,row in enumerate(scores['rows']):
            fid,center,early = row['frame'],row['center'],row['lock']
            raw,sharp = images[f'raw_{fid}_20'],images[f'sharp_{fid}']
            archived = reference[clip,fid]['metrics']
            times = truth['times_ms20'][fid] - center
            target = relative(truth,20,fid)
            for moment,cut in [('early',early),('close',center + .010)]:
                heads = {name: forecast(sensor,center,cut,response,plan) for name,plan in [('sensors',None),('sensors_plan',receipt)]}
                heads['sensors_issued'] = sensor.predict(center,cut,'C_joint')
                for mode,pose in heads.items():
                    image = apply(model,calibration,raw,pose,True)
                    psnr,ssim = metrics(image,sharp)
                    offsets = subposes(pose,times)
                    error = compare_geometry(offsets,target)['w2_mse']
                    if moment=='early':
                        tag = {'sensors':'H','sensors_plan':'HP','sensors_issued':'J'}[mode]
                        assert sha(pose) == row['forecast_sha'][tag]
                        assert abs(error-row['exposures']['20']['geometry'][tag]['canonical']['w2_mse']) < 1e-10
                        if mode!='sensors_issued':
                            name = 'cal_sensor' if mode=='sensors' else 'cal_command_sensor'
                            assert abs(psnr-archived[name][0]) < 1e-9
                    output.append(dict(family=scores['family'],clip=clip,frame=fid,position=idx+1,moment=moment,mode=mode,
                                       psnr=psnr,ssim=ssim,w2_mse=error,photon=archived['photon'][0],blind=archived['cal_blind'][0],
                                       cutoff_s=cut,center_s=center,plan_s=receipt['sim_s'],applied_s=receipt['packet']['apply_sim_s']))
assert len(output)==54*6
with (outdir/'frames.csv').open('w') as f:
    w=csv.DictWriter(f,output[0].keys());w.writeheader();w.writerows(output)
def estimate(values):
    v=np.array(values);m=v.mean();h=v.std(ddof=1)/np.sqrt(len(v))*student.ppf(.975,len(v)-1)
    return [round(i,6) for i in (m,m-h,m+h)]
summary={}
for position in ['all',1,2]:
    group=defaultdict(list)
    for row in output:
        if position=='all' or row['position']==position:
            group[row['family'],row['moment'],row['mode']].append(row)
    families=sorted(set(g[0] for g in group))
    assert len(families)==9
    results={}
    for field in ['psnr','ssim','w2']:
        vals={}
        for moment in ['early','close']:
            for mode in ['sensors','sensors_plan','sensors_issued']:
                vals[moment,mode] = np.array([np.mean([r[field] if field!='w2' else r['w2_mse'] for r in group[f,moment,mode]]) for f in families])
                if field=='w2':vals[moment,mode]=np.sqrt(vals[moment,mode])
        results[field]={str(k):round(v.mean(),6) for k,v in vals.items()}
        for moment in ['early','close']:
            results[field][moment+'_plan_minus_sensor']=estimate(vals[moment,'sensors_plan']-vals[moment,'sensors'])
        results[field]['close_sensor_minus_early_plan']=estimate(vals['close','sensors']-vals['early','sensors_plan'])
        results[field]['difference_in_plan_effect_close_minus_early']=estimate(vals['close','sensors_plan']-vals['close','sensors']-vals['early','sensors_plan']+vals['early','sensors'])
    summary[str(position)]=results
(outdir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for key in summary:
    print(key,'PSNR',summary[key]['psnr'],'W2',summary[key]['w2'],flush=True)
