from pathlib import Path
import json
import numpy as np
H=Path(__file__).resolve().parent
def v(p):return json.loads(p.read_text())
d=v(H/'smoke-serialized/decision.json')
r=next(r for r in v(H/'authority/roi-results.json') if r['key']=='turn-02-reverse')
for k in ('plan','sensor','late','wrong','simple','feedforward'):
    expected=r['arms'][k][0];actual=d['votes'][k]
    assert actual=={'zero':0,'plus':.3,'minus':-.3}[expected],(k,actual,expected)
    if k not in ('feedforward','late'):
        np.testing.assert_allclose(d['estimates_native_px'][k],r['heads'][k]-r['selected_roi'],atol=1.e-4)
arm=r['arms']['plan'][0]
if arm=='zero':path=H.parents[2]/'runs/north-star-fast-turn-preview-physics-dev-v1/physical/turn-02-reverse'
else:path=H/'authority'/'turn-02-reverse'/arm
with np.load(H/'smoke-serialized/physics/trajectory.npz') as a,np.load(path/'physics/trajectory.npz') as b:
    for k in ['imu','joints','contacts_n','camera_position_m','camera_orientation_wxyz','joint_target_rad','body_command_m_s_rad_s']:
        np.testing.assert_array_equal(a[k],b[k])
(H/'smoke-serialized/verification.json').write_text(json.dumps(dict(actual_mode='plan',dose=d['delta'],exact_native_trajectory=arm,
    roi_before_issue=d['readout']['lock_s']<d['true_receipt_s'],head_agreement=True,render_and_head_ms=d['host_both_heads_and_new_frame_ms']),indent=1)+'\n')
