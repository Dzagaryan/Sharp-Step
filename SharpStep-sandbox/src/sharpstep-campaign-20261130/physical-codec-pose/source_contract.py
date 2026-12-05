"""Export the calibrated output contract without redistributing the underlying videos."""
import json,hashlib
from design_codec import HERE,ride_info
from y_plane import YProjector
def main():
    _,_,cal,rig,crop=ride_info('holdout');views=[]
    for i,name in enumerate(('left','right')):
        op=YProjector(cal,crop,i)
        views.append(dict(side=name,input_pixels=[1920,1456],rectified_crop=[*crop,384,216],
             required_native_xyxy_exclusive=[*(op.lo*4).tolist(),*(op.hi*4).tolist()],
             remap_local_int16_xy_sha256=hashlib.sha256(op.abs.tobytes()).hexdigest(),
             remap_uint16_fractions_sha256=hashlib.sha256(op.frac.tobytes()).hexdigest(),
             K=rig['K'][i].tolist(),P=rig['P'][i].tolist(),vectornav_to_rect_camera=cal['axes'][i].tolist()))
    info=dict(width=384,height=216,stride=384,format='Y8, source yuv420p TV-range, no gamma or range remap',
        normalized_left_native_ids='j + nearest integer(k*100/30) for k=0..36',
        right_id_in_confirmed_long_windows='paired left frame ID + 2',right_steps={'raw':[0],'short_stereo':[0,12,24]},
        disparity_sign=float(rig['sign']),reference='Rotation at end expressed in start-camera coordinates',views=views)
    (HERE/'calibration.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':main()
