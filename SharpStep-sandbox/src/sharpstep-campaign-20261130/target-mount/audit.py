"""Non-statistical common denominators and pre-action checks."""
import csv,json
from pathlib import Path
import numpy as np
from collections import defaultdict
HERE=Path(__file__).resolve().parent
def readcsv(p):
    with open(p) as f:return list(csv.DictReader(f))
def audit(root,split,stage):
    if stage=='initial':
        rows=readcsv(root/('live-'+split+'-frames.csv'))
        im=readcsv(root/('rgb-'+split+'-frames.csv'));load='';a='mean';b='correct'
        for z in rows+im:z['load']=''
    else:
        rows=readcsv(root/split/'frames.csv');im=readcsv(root/split/'rgb-frames.csv');load='dedicated';a='base';b='plan'
    f={};i={}
    for z in rows:
        if float(z['depth'])==1 and z['load']==load:f[z['family'],z['branch'],int(z['frame']),z['label']]=z
    for z in im:
        if z['area']=='target' and z['load']==load:i[z['family'],z['clip'].split('-')[-1],int(z['frame']),z['label']]=z
    keys=[key[:-1] for key in f if key[-1]==a and key[2]>=0]
    ans=dict(frames=len(keys),families=len(set(k[0] for k in keys)))
    vis=[k for k in keys if int(f[k+(a,)]['visible']) and int(f[k+(b,)]['visible'])]
    ans['visible_both']=len(vis);ans['visible_base']=sum(int(f[k+(a,)]['visible']) for k in keys);ans['visible_plan']=sum(int(f[k+(b,)]['visible']) for k in keys)
    ans['visible_rms_gain']=float(np.mean([float(f[k+(a,)]['rms'])-float(f[k+(b,)]['rms']) for k in vis]))
    roi=[k for k in keys if i[k+(a,)]['expected'] and i[k+(b,)]['expected']];full=[k for k in roi if min(float(i[k+(m,)]['valid']) for m in (a,b))>=1-1e-12]
    ans['any_roi_both']=len(roi);ans['full_roi_both']=len(full)
    for name,ids in [('any_roi',roi),('full_roi',full)]:
        ans[name+'_rgb_gain']=float(np.mean([float(i[k+(b,)]['expected'])-float(i[k+(a,)]['expected']) for k in ids]))
    if stage=='initial':neg=('common_base','common_plan')
    else:neg=('common_base','common_plan')
    before=[k[:-1] for k,v in f.items() if k[-1]==neg[0] and v['close_before']=='True']
    ans['complete_pre_frames']=len(before);ans['pre_common_rms_max']=max(abs(float(f[k+(neg[0],)]['rms'])-float(f[k+(neg[1],)]['rms'])) for k in before)
    return ans
if __name__=='__main__':
    d={'primary36':audit(HERE,'test','initial'),'repair36':audit(HERE/'repair','opened','compiled')}
    if (HERE/'repair/confirm/rgb-frames.csv').exists():d['fresh24']=audit(HERE/'repair','confirm','compiled')
    (HERE/'denominators.json').write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d,indent=2))
