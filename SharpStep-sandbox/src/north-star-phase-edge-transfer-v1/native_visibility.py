"""Sample the true static geometry on the native 200-Hz trajectory for complete shared misses."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from independent_transfer import ROOT,D,p
def main():
    q=json.loads((ROOT/'independent-result.json').read_text())
    out=[]
    for g in q['groups']:
        if 'error' in g or any(g['real'][arm+'/stop']['response'] for arm in ('S0','E6')):continue
        spec=next(s for s in D['clips'] if s['clip_id']==g['route'])
        folder=ROOT/'cases'/f"{g['route']}-{g['branch']}-S0-stop";st=p.v.physical_state(folder)
        world=p.a.LampWorld(spec['scene_seed'],'stop',spec['signal_s'])
        view=world.view;pts=st['cp'];quats=st['cq']; rotations=Rotation.from_quat(quats[:,[1,2,3,0]]).as_matrix();areas=[]
        for i,t in enumerate(st['t']):
            view.paint(pts[i],rotations[i]);areas.append(int(np.count_nonzero(view.ids==3)))
        t=st['t'];a=np.array(areas);seen=np.flatnonzero((a>0)&(t<spec['signal_s']))
        last=seen[-1] if len(seen) else None
        win=(t>=spec['signal_s'])&(t<=g['last_safe_tick']/50+1e-8)
        k0=g['calibration'][0];omit=g['calibration'][-1]; raw=st['root']
        z=dict(route=g['route'],signal_s=spec['signal_s'],last_visible_native_s=float(t[last]) if last is not None else None,last_visible_px=int(a[last]) if last is not None else None,
            postcue_native_through_deadline=int(win.sum()),any_visible_native_through_deadline=int(np.count_nonzero(a[win])),any_visible_after=int(np.count_nonzero(a[t>=spec['signal_s']])),
            native_t=t.tolist(),visible_panel_px=areas,immediate_max_forward_m=k0['advance_m'],omit_max_forward_m=omit['advance_m'],root_path_m=float(np.linalg.norm(np.diff(raw,axis=0),axis=1).sum()))
        out.append(z)
    (ROOT/'independent-native-visibility.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
