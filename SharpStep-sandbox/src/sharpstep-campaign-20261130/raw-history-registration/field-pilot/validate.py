"""Offline primary-channel preflight. Load only one raw frame at a time through mmap."""
from pathlib import Path
import argparse,json
import numpy as np

def verify(folder):
    folder=Path(folder);cfg=json.loads((folder/'calibration.json').read_text())
    for k in ('camera_serial','clock_domain','cfa','crop_xy','black_codes_rggb','white_code','line_period_ns','row_order','K','R_camera_from_imu','extrinsic_source','sync_residual_p95_ns','reference_source','camera_gain_e_per_adu'):
        if k not in cfg:raise ValueError('missing calibration: '+k)
    assert cfg['cfa'] in ('RGGB','BGGR','GBRG','GRBG') and len(cfg['crop_xy'])==2
    assert len(cfg['black_codes_rggb'])==4 and min(cfg['black_codes_rggb'])>=0 and max(cfg['black_codes_rggb'])<cfg['white_code']<=4095
    k=np.array(cfg['K']);r=np.array(cfg['R_camera_from_imu'])
    assert k.shape==(3,3) and np.all(np.diag(k)>0) and r.shape==(3,3)
    np.testing.assert_allclose(r@r.T,np.eye(3),atol=2e-4);assert abs(np.linalg.det(r)-1)<2e-4
    assert cfg['line_period_ns']>=0 and cfg['row_order'] in ('top-down','bottom-up','global')
    assert (cfg['line_period_ns']==0)==(cfg['row_order']=='global') and cfg['camera_gain_e_per_adu']>0
    a=np.load(folder/'frames.npy',mmap_mode='r',allow_pickle=False)
    assert a.dtype==np.uint16 and a.ndim==3 and len(a)>=12
    n,h,w=a.shape;maxval=max(int(x.max()) for x in a);assert maxval<=4095
    raw_guard=np.array([np.sum(x==0)+np.sum(x==4095) for x in a],dtype=np.float64)
    with np.load(folder/'channels.npz',allow_pickle=False) as z:
        def clock(k):
            arr=z[k];assert np.issubdtype(arr.dtype,np.integer) and arr.ndim==1;return arr.astype('i8')
        ids=clock('frame_id');op=clock('first_row_open_ns');ex=clock('exposure_ns');rx=clock('frame_receive_ns')
        assert len(op)==len(rx)==len(ex)==len(ids)==n and np.all(np.diff(ids)>0) and np.all(np.diff(op)>0) and np.all(np.diff(rx)>0) and np.all(ex>0)
        close=op+ex+round((h-1)*cfg['line_period_ns']);assert np.min(rx-close)>=0
        sensor={}
        for prefix,field,width in [('imu','gyro_rad_s',3),('legs','q_rad',12),('legs','dq_rad_s',12),('legs','foot_load_n',4)]:
            sm=clock(prefix+'_measure_ns');sr=clock(prefix+'_receive_ns');v=z[field]
            assert len(sm)==len(sr) and v.shape==(len(sm),width) and np.isfinite(v).all()
            assert np.all(np.diff(sm)>0) and np.all(np.diff(sr)>=0) and np.all(sr>=sm)
            ii=np.searchsorted(sr,close,side='right')-1;assert np.min(ii)>=0 and sr[-1]>=close[-1]
            sensor[field]=dict(packet_hz=float(1e9/np.median(np.diff(sm))),age_p95_ms=float(np.percentile(close-sm[ii],95)/1e6))
        gt=z['reference_uv'];visible=z['reference_visible'];world=z['static_point_xyz_m']
        assert gt.shape==(n,len(world),2) and len(world)>=8 and world.shape[1]==3
        assert visible.shape==gt.shape[:2] and visible.dtype==bool and np.isfinite(gt[visible]).all() and np.isfinite(world).all()
        in_image=(gt[...,0]>=0)&(gt[...,0]<w)&(gt[...,1]>=0)&(gt[...,1]<h);assert np.all(in_image[visible])
        windows=[int(visible[j:j+12].all(axis=0).sum()) for j in range(0,n-11,12)]
    return dict(frames=n,height=h,width=w,frame_hz=float(1e9/np.median(np.diff(op))),missing_ids=int(np.sum(np.diff(ids)-1)),raw_saturation_fraction=float(raw_guard.sum()/a.size),decoded_delivery_p95_ms=float(np.percentile(rx-close,95)/1e6),sensor=sensor,visible_static_points_by_disjoint_window=windows)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('folder');v=verify(a.parse_args().folder);print(json.dumps(v,indent=2))
