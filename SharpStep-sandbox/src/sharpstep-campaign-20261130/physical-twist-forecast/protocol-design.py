from pathlib import Path
import json
H=Path(__file__).resolve().parent
s=json.loads((H.parent.parent/'sharpstep-campaign-20261128/physical-forecast-missions/frozen.json').read_text())
d={'grandtour':{k:s[k] for k in ['train','validation','holdout']},'jeplo':{'train':['EIL_Box'],'validation':['EIL_Mask1'],'holdout':['EIL_Mask2','EIL_Stairs']},'h_ms':[20,55,100,160],'depth_m':[.6,1,3,8],'history_ms':[100,50,20,0],'decision_steps_s':{'grandtour':.1,'jeplo':.02},'guard_ms':[5,20],'stale_ms':250,'ridge':[.001,.01,.1],'seed':349171,'primary_h_ms':100,'primary_metrics':['mm','px1'],'motion_magnitude_groups':['all','x','y','yaw','any','no_change'],'priors':{'published_box_from_base':{'quat_xyzw':[-.9999999991989279,0,0,4.0026794885936924e-5],'t':[-.0764038,-.036122437224394885,.2802761091673168]},'jeplo_camera_in_base':[.15,0,.15]}}
(H/'design.json').write_text(json.dumps(d,indent=2)+'\n')
