"""Synthetic contract check of file handling and rejection of a premature frame; no camera/robot I/O."""
import tempfile,json
import numpy as np
from pathlib import Path
from validate import verify
with tempfile.TemporaryDirectory() as name:
 d=Path(name);n,h,w=12,20,30;ts=np.arange(n,dtype='i8')*33333333+50000000
 cfg=dict(camera_serial='unit-test',clock_domain='fixture',cfa='RGGB',crop_xy=[0,0],black_codes_rggb=[128]*4,white_code=3968,line_period_ns=0,row_order='global',K=[[50,0,15],[0,50,10],[0,0,1]],R_camera_from_imu=np.eye(3).tolist(),extrinsic_source='fixture',sync_residual_p95_ns=0,reference_source='fixture',camera_gain_e_per_adu=1)
 (d/'calibration.json').write_text(json.dumps(cfg));np.save(d/'frames.npy',np.ones((n,h,w),dtype='u2')*512)
 packets=np.arange(0,600000000,5000000,dtype='i8')
 values=dict(frame_id=np.arange(n),first_row_open_ns=ts,exposure_ns=np.ones(n,dtype='i8')*20000000,frame_receive_ns=ts+22000000,imu_measure_ns=packets,imu_receive_ns=packets+1000,legs_measure_ns=packets,legs_receive_ns=packets+1000,gyro_rad_s=np.zeros((len(packets),3)),q_rad=np.zeros((len(packets),12)),dq_rad_s=np.zeros((len(packets),12)),foot_load_n=np.ones((len(packets),4)),reference_uv=np.ones((n,8,2))*5,reference_visible=np.ones((n,8),bool),static_point_xyz_m=np.ones((8,3)))
 np.savez(d/'channels.npz',**values);out=verify(d);assert out['visible_static_points_by_disjoint_window']==[8]
 values['frame_receive_ns'][7]=ts[7]+19000000;np.savez(d/'channels.npz',**values)
 try:verify(d)
 except AssertionError: pass
 else:raise AssertionError('premature frame accepted')
 print('valid fixture and incorrect frame availability verified')
